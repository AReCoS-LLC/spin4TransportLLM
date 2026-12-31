#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""v0.9.2 — Gated-Step Decoupled All-6 Zero-Carrier Exp-Spin(4) vs. Official FLA 0.6.2 PaTH.

Pre-registered in docs/PREREGISTRATION_V092_GATED_EXPSPIN4.md BEFORE any GPU run:
  - Continuous-time Lie-group step-size discretization (`boundary_gate=True`, `bias=-2.0`,
    g_0 = 0.1192 — exact analog of PaTH's beta_t = 2*sigmoid(w_beta^T x - 2.0)) so filler
    tokens collapse to identity R_t = exp(0) = I while structural tokens open to full pi.
  - Decoupled validation LR x biv_lr_scale sweep:
      lr_backbone in {6e-4, 1.0e-3, 1.5e-3, 2.5e-3, 4.0e-3} x biv_lr_scale in {0.06, 0.20, 0.60}
    so the Transformer backbone can train at full 2.5e-3 (matching RoPE & FLA-PaTH) while
    bivector generators stay cleanly conditioned at ~1.5e-4.
  - Exact parameter parity: d_ff=1513 -> 29,936,922 params (-102 vs RoPE; -3,582 vs FLA-PaTH).
  - Exact cached v0.9.0 shards (hard SHA-256 verified) + mandatory pre-training CUDA Triton
    Exp-Spin(4) parity gate + archived 8-seed v0.9.0 & v0.9.1 baselines.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from bench_v090_code_structure_hybrid import (
    PHASE_A_SEEDS,
    _detect_fla_info,
    _eval_probes_on_file,
    evaluate_model_phase_a,
    extract_delimiter_dedent_probes,
    extract_scope_resolution_probes,
    make_gpt2_bpe_tokenizer,
    make_regex_code_tokenizer,
    tokenize_with_char_spans,
)
from bench_v091_all6_zerocarrier_exp_spin4 import (
    V091_DEFAULT_V090_ARCHIVE,
    _verify_dataset_matches_v090,
    build_v091_optimizer,
    evaluate_v091_decision,
    run_triton_exp_parity_gate,
)
from spin4_transport import Spin4TransformerBlock, get_last_dispatch_backend
from stats_ci import paired_seed_test
from sys_metrics import collect_environment_disclosure

V092_LR_GRID: Tuple[float, ...] = (6e-4, 1.0e-3, 1.5e-3, 2.5e-3, 4.0e-3)
V092_BIV_LR_SCALES: Tuple[float, ...] = (0.06, 0.20, 0.60)
V092_DEFAULT_V091_ARCHIVE = ROOT / "benchmarks" / "results" / "v091_all6_zerocarrier_exp_spin4.json"


@dataclass(frozen=True)
class GatedAll6ZeroCarrierConfig:
    variant: str = "all6_gated_exp_spin4_zc"
    vocab_size: int = 50257
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    d_ff: int = 1513  # 29,936,922 params (-102 vs RoPE 29,937,024; -3,582 vs FLA-PaTH 29,940,504)
    n_spin4_heads: int = 6
    bivector_rank: int = 16
    max_bivector_delta: float = math.pi
    rope_base: float = 10000.0
    zero_carrier_structural: bool = True
    boundary_gate: bool = True
    boundary_gate_bias: float = 2.0
    map_type: str = "exp"


class GatedAll6ZeroCarrierLM(nn.Module):
    """Tied-embedding causal LM with 6/6 zero-RoPE gated-step surjective Exp-Spin(4) heads."""

    def __init__(self, cfg: GatedAll6ZeroCarrierConfig) -> None:
        super().__init__()
        if cfg.n_spin4_heads != cfg.n_heads:
            raise ValueError(f"v0.9.2 requires all heads Exp-Spin(4): got {cfg.n_spin4_heads}/{cfg.n_heads}")
        if not cfg.zero_carrier_structural:
            raise ValueError("v0.9.2 requires zero_carrier_structural=True (zero static RoPE)")
        if not cfg.boundary_gate:
            raise ValueError("v0.9.2 requires boundary_gate=True (continuous-time step-size gate)")
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(
            [
                Spin4TransformerBlock(
                    cfg.d_model,
                    cfg.n_heads,
                    cfg.d_ff,
                    causal=True,
                    n_spin4_heads=cfg.n_spin4_heads,
                    spin4_block_fraction=1.0,
                    bivector_rank=cfg.bivector_rank,
                    rope_base=cfg.rope_base,
                    max_bivector_delta=cfg.max_bivector_delta,
                    map_type=cfg.map_type,
                    boundary_gate=cfg.boundary_gate,
                    boundary_gate_bias=cfg.boundary_gate_bias,
                    interaction_picture=True,
                    zero_carrier_structural=True,
                    recompute_backward=True,
                    dynamics_mode="static",
                )
                for _ in range(cfg.n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self._init_gpt2_weights()

    def _init_gpt2_weights(self) -> None:
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        for blk in self.blocks:
            for name, p in blk.named_parameters():
                # Preserve exact Lie-algebra & step-size gate step-0 geometry:
                # biv_down orthogonal, biv_up = 0, gate_proj.weight = 0, gate_proj.bias = -2.0
                if (
                    name.endswith("biv_up.weight")
                    or name.endswith("biv_down.weight")
                    or name.endswith("gate_proj.weight")
                    or name.endswith("gate_proj.bias")
                ):
                    continue
                if p.ndim >= 2:
                    nn.init.normal_(p, mean=0.0, std=0.02)
                elif "ln" not in name and "bias" in name:
                    nn.init.zeros_(p)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(ids)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        return F.linear(x, self.tok_emb.weight)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def train_v092_run(
    cfg: GatedAll6ZeroCarrierConfig,
    *,
    train_tokens: np.ndarray,
    lr_backbone: float,
    biv_lr_scale: float,
    seed: int,
    total_tokens: int = 100_000_000,
    t_train: int = 512,
    micro_batch: int = 32,
    grad_accum: int = 2,
    log_every: int = 50,
    device: torch.device,
) -> Tuple[GatedAll6ZeroCarrierLM, Dict[str, Any]]:
    """Train one v0.9.2 seed with exact locked v0.9.0/v0.9.1 token budget & batch RNG."""
    assert micro_batch * grad_accum == 64, f"Locked effective batch is 64; got {micro_batch}*{grad_accum}"
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = device.type == "cuda"
    use_scaler = bool(use_amp and amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    model = GatedAll6ZeroCarrierLM(cfg).to(device)
    opt = build_v091_optimizer(
        model, lr_backbone=lr_backbone, biv_lr_scale=biv_lr_scale, weight_decay=0.1
    )

    tokens_per_step = micro_batch * grad_accum * t_train
    total_steps = max(1, math.ceil(total_tokens / tokens_per_step))
    warmup_steps = max(1, int(0.05 * total_steps))
    n_tok = len(train_tokens)
    assert n_tok > t_train + 2, "Insufficient training tokens in shard"

    rng = np.random.default_rng(seed * 100003 + 7)
    offsets = np.arange(t_train + 1, dtype=np.int64)[None, :]
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    last_loss = 0.0
    for step in range(1, total_steps + 1):
        if step <= warmup_steps:
            base_lr = lr_backbone * (step / warmup_steps)
        else:
            prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            base_lr = lr_backbone * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = base_lr * float(pg["lr_scale"])

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            starts = rng.integers(0, n_tok - (t_train + 1), size=micro_batch, dtype=np.int64)
            batch_np = train_tokens[starts[:, None] + offsets].astype(np.int64)
            batch = torch.from_numpy(batch_np).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(batch[:, :-1])
                loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), batch[:, 1:].reshape(-1)) / grad_accum
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            step_loss += float(loss.item())

        if use_scaler:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        last_loss = step_loss

        if log_every > 0 and (step == 1 or step % log_every == 0 or step == total_steps):
            elapsed = max(time.perf_counter() - t0, 1e-6)
            tps = (step * tokens_per_step) / elapsed
            eta_min = ((total_steps - step) * tokens_per_step / max(tps, 1.0)) / 60.0
            print(
                f"[{cfg.variant} s={seed} lr={lr_backbone:.1e} biv_s={biv_lr_scale:g}] "
                f"step {step}/{total_steps} | loss={last_loss:.4f} | {tps:,.0f} tok/s | "
                f"elapsed={elapsed/60:.1f}m | ETA={eta_min:.1f}m",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_s = max(time.perf_counter() - t0, 1e-9)
    trained_tokens = total_steps * tokens_per_step
    peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
    # Log final mean learned gate bias as a transparent physical diagnostic
    gate_biases = [round(float(blk.attn.gate_proj.bias.detach().mean().item()), 4) for blk in model.blocks]
    return model, {
        "seed": seed,
        "lr_backbone": lr_backbone,
        "biv_lr_scale": biv_lr_scale,
        "lr_biv": lr_backbone * biv_lr_scale,
        "steps": total_steps,
        "trained_tokens": trained_tokens,
        "final_train_loss": round(last_loss, 5),
        "train_wall_s": round(wall_s, 2),
        "train_tok_per_s": round(trained_tokens / wall_s, 1),
        "train_peak_vram_mib": round(peak_vram, 2),
        "amp_dtype": str(amp_dtype) if use_amp else "float32",
        "dispatch_backend": get_last_dispatch_backend(),
        "final_gate_bias_per_layer": gate_biases,
    }


def run_v092_smoke_test(steps: int = 8, t_train: int = 64) -> Dict[str, Any]:
    """Fast local CPU verification of v0.9.2 param parity, step-0 gate init, and training."""
    t0 = time.perf_counter()
    device = torch.device("cpu")
    torch.manual_seed(42)

    full_cfg = GatedAll6ZeroCarrierConfig()
    full_mdl = GatedAll6ZeroCarrierLM(full_cfg)
    full_params = full_mdl.param_count()
    assert full_params == 29_936_922, f"Expected 29,936,922 params, got {full_params}"
    assert full_params < 29_937_024 and full_params < 29_940_504
    for blk in full_mdl.blocks:
        assert blk.attn.gate_proj is not None
        assert float(blk.attn.gate_proj.weight.detach().abs().max().item()) == 0.0
        assert float((blk.attn.gate_proj.bias.detach() + 2.0).abs().max().item()) < 1e-6
    del full_mdl

    py_files = sorted((ROOT / "python" / "spin4_transport").glob("*.py"))
    raw_texts = [p.read_text(encoding="utf-8", errors="ignore") for p in py_files]
    encode_fn, vocab_size = make_regex_code_tokenizer(raw_texts, max_vocab=512)
    train_chunks: List[List[int]] = []
    eval_docs: List[Tuple[List[int], List[Dict[str, Any]], List[Dict[str, Any]], int]] = []
    for txt in raw_texts:
        ids, spans = tokenize_with_char_spans(txt, encode_fn)
        dp = extract_delimiter_dedent_probes(txt, spans)
        sp = extract_scope_resolution_probes(txt, spans, min_distance_tokens=max(8, t_train // 2))
        w0 = 0
        for p_item in sp:
            if t_train <= p_item["distance_tokens"] < 4 * t_train - 8:
                w0 = max(0, p_item["def_token_idx"] - 4)
                break
        eval_docs.append((ids, dp, sp, w0))
        for off in range(0, max(0, len(ids) - (t_train + 1)), t_train):
            train_chunks.append(ids[off : off + t_train + 1])

    smoke_cfg = GatedAll6ZeroCarrierConfig(
        vocab_size=vocab_size, d_model=48, n_layers=2, n_heads=6, d_ff=72, n_spin4_heads=6, bivector_rank=8
    )
    torch.manual_seed(101)
    model = GatedAll6ZeroCarrierLM(smoke_cfg).to(device)
    opt = build_v091_optimizer(model, lr_backbone=2.5e-3, biv_lr_scale=0.06, weight_decay=0.1)
    losses: List[float] = []
    for st in range(steps):
        base_lr = 2.5e-3 * (0.5 + 0.5 * math.cos(math.pi * st / max(1, steps)))
        for pg in opt.param_groups:
            pg["lr"] = base_lr * float(pg["lr_scale"])
        batch = torch.tensor(
            train_chunks[(st * 4) % (len(train_chunks) - 4) : (st * 4) % (len(train_chunks) - 4) + 4],
            dtype=torch.long,
            device=device,
        )
        opt.zero_grad(set_to_none=True)
        logits = model(batch[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), batch[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.item()))

    gate_w_norm = max(float(blk.attn.gate_proj.weight.norm().item()) for blk in model.blocks)
    biv_up_norm = max(float(blk.attn.biv_up.weight.norm().item()) for blk in model.blocks)
    model.eval()
    d_tot = s_tot = 0
    for ids, dp, sp, w0 in eval_docs:
        r4 = _eval_probes_on_file(model, ids, dp, sp, max_len=4 * t_train, min_pos=t_train, device=device, window_start=w0)
        d_tot += r4["delim_total"]
        s_tot += r4["scope_total"]

    return {
        "mode": "v092_smoke_test_only",
        "full_scale_params": full_params,
        "loss_step0": round(losses[0], 4),
        "loss_final": round(losses[-1], 4),
        "loss_decreased": bool(losses[-1] < losses[0]),
        "gate_w_moved": bool(gate_w_norm > 0.0),
        "biv_up_moved": bool(biv_up_norm > 0.0),
        "probe_4x_delim_d3_n": d_tot,
        "probe_4x_scope_n": s_tot,
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="v0.9.2 Gated-Step Decoupled All-6 Zero-Carrier Exp-Spin(4) harness")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--parity-only", action="store_true")
    ap.add_argument("--stage", type=str, default="", choices=["", "lr-sweep", "train-seed", "aggregate"])
    ap.add_argument("--data-dir", type=str, default="docs_local/v090_data")
    ap.add_argument("--work-dir", type=str, default="docs_local/v092_runs")
    ap.add_argument("--v090-archive", type=str, default=str(V091_DEFAULT_V090_ARCHIVE))
    ap.add_argument("--v091-archive", type=str, default=str(V092_DEFAULT_V091_ARCHIVE))
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--biv-lr-scale", type=float, default=0.06)
    ap.add_argument("--micro-batch", type=int, default=0)
    ap.add_argument("--grad-accum", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--confirm-owner-approval", action="store_true")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    if args.smoke:
        print(json.dumps(run_v092_smoke_test(), indent=2))
        return 0

    if args.parity_only:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(json.dumps(run_triton_exp_parity_gate(dev), indent=2))
        return 0

    if args.stage in ("lr-sweep", "train-seed"):
        if not args.confirm_owner_approval:
            raise SystemExit("Confirmatory GPU execution requires --confirm-owner-approval.")
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        _ = collect_environment_disclosure(repo_root=ROOT, require_clean_git=True)
        parity_report = run_triton_exp_parity_gate(dev)
        print("[v0.9.2] Mandatory Triton Exp-Spin(4) CUDA parity gate PASSED.", flush=True)

        data_dir = Path(args.data_dir)
        work_dir = Path(args.work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        _verify_dataset_matches_v090(data_dir, Path(args.v090_archive))

        if args.micro_batch <= 0 or args.grad_accum <= 0:
            vram_gib = torch.cuda.get_device_properties(dev).total_memory / float(1024 ** 3) if dev.type == "cuda" else 0.0
            mb = 32 if vram_gib >= 20.0 else 16
            ga = 64 // mb
        else:
            mb, ga = args.micro_batch, args.grad_accum
        print(f"[v0.9.2] device={dev} | amp={amp_dtype} | micro_batch={mb} x grad_accum={ga} (eff=64)", flush=True)

        train_tok = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
        val_tok = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
        test_tok = np.memmap(data_dir / "test.bin", dtype=np.uint16, mode="r")
        test_recs = [
            json.loads(l) for l in (data_dir / "test_code_files.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
        ]
        enc_fn, _, _ = make_gpt2_bpe_tokenizer()
        cfg = GatedAll6ZeroCarrierConfig()

        if args.stage == "lr-sweep":
            partial_p = work_dir / "lr_sweep_all6_gated_exp_spin4_zc_partial.json"
            done_map: Dict[Tuple[float, float], Dict[str, Any]] = {}
            if partial_p.exists():
                for prev in json.loads(partial_p.read_text(encoding="utf-8")).get("grid", []):
                    done_map[(float(prev["lr_backbone"]), float(prev["biv_lr_scale"]))] = prev
                print(
                    f"[lr-sweep v0.9.2] Resuming with {len(done_map)}/{len(V092_LR_GRID)*len(V092_BIV_LR_SCALES)} cached",
                    flush=True,
                )

            rows: List[Dict[str, Any]] = []
            for biv_s in V092_BIV_LR_SCALES:
                for lr in V092_LR_GRID:
                    key = (float(lr), float(biv_s))
                    if key in done_map:
                        rows.append(done_map[key])
                        print(f"[lr-sweep v0.9.2] SKIP cached lr={lr:.1e} biv_s={biv_s:g} -> val_ppl={done_map[key]['val_ppl']}", flush=True)
                        continue
                    mdl, tr_meta = train_v092_run(
                        cfg,
                        train_tokens=train_tok,
                        lr_backbone=float(lr),
                        biv_lr_scale=float(biv_s),
                        seed=9999,
                        total_tokens=15_000_000,
                        micro_batch=mb,
                        grad_accum=ga,
                        log_every=args.log_every,
                        device=dev,
                    )
                    ev = evaluate_model_phase_a(
                        mdl, test_tokens=val_tok, test_code_records=[], encode_fn=enc_fn, n_ppl_chunks=500, device=dev, amp_dtype=amp_dtype
                    )
                    del mdl
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                    row = {"val_ce_nats": ev["eval_1x_ce_nats"], "val_ppl": ev["eval_1x_ppl"], **tr_meta}
                    rows.append(row)
                    partial_p.write_text(json.dumps({"variant": cfg.variant, "grid": rows}, indent=2) + "\n", encoding="utf-8")
                    print(
                        f"[lr-sweep v0.9.2] DONE lr={lr:.1e} biv_s={biv_s:g} -> val_ce={row['val_ce_nats']:.4f} "
                        f"(PPL={row['val_ppl']:.2f}) | {row['train_tok_per_s']:,.0f} tok/s",
                        flush=True,
                    )

            best = min(rows, key=lambda r: r["val_ce_nats"])
            res = {
                "stage": "lr_sweep",
                "variant": cfg.variant,
                "config": asdict(cfg),
                "parity_gate": parity_report,
                "fla_status": _detect_fla_info(),
                "environment": collect_environment_disclosure(repo_root=ROOT, require_clean_git=True, config=asdict(cfg)),
                "selected_lr_backbone": best["lr_backbone"],
                "selected_biv_lr_scale": best["biv_lr_scale"],
                "interior_lr_optimum": best["lr_backbone"] not in (V092_LR_GRID[0], V092_LR_GRID[-1]),
                "grid": rows,
            }
            out_p = work_dir / "lr_sweep_all6_gated_exp_spin4_zc.json"
            out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
            print(f"Wrote {out_p} | lr={best['lr_backbone']} | biv_scale={best['biv_lr_scale']} | interior={res['interior_lr_optimum']}", flush=True)
            return 0

        # stage == "train-seed"
        mdl, tr_meta = train_v092_run(
            cfg,
            train_tokens=train_tok,
            lr_backbone=args.lr,
            biv_lr_scale=args.biv_lr_scale,
            seed=args.seed,
            total_tokens=100_000_000,
            micro_batch=mb,
            grad_accum=ga,
            log_every=args.log_every,
            device=dev,
        )
        ev = evaluate_model_phase_a(
            mdl, test_tokens=test_tok, test_code_records=test_recs, encode_fn=enc_fn, n_ppl_chunks=2000, device=dev, amp_dtype=amp_dtype
        )
        res = {
            "stage": "train_seed",
            "variant": cfg.variant,
            "config": asdict(cfg),
            "params": mdl.param_count(),
            "parity_gate_passed": True,
            "fla_status": _detect_fla_info(),
            "environment": collect_environment_disclosure(
                repo_root=ROOT,
                require_clean_git=True,
                config={**asdict(cfg), "seed": args.seed, "lr_backbone": args.lr, "biv_lr_scale": args.biv_lr_scale},
            ),
            "train": tr_meta,
            "eval": ev,
        }
        out_p = work_dir / f"seed_{cfg.variant}_s{args.seed}.json"
        out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(
            f"Wrote {out_p} | 1x_PPL={ev['eval_1x_ppl']} | 4x_d3={ev['primary_struct_4x_d3_acc_pct']}% | "
            f"4x_scope={ev['horizons']['4x']['scope_acc_pct']}% | inf={ev['inference_tok_per_s']:,.0f} tok/s",
            flush=True,
        )
        return 0

    if args.stage == "aggregate":
        work_dir = Path(args.work_dir)
        data_dir = Path(args.data_dir)
        v090_path = Path(args.v090_archive)
        v091_path = Path(args.v091_archive)
        card = _verify_dataset_matches_v090(data_dir, v090_path)
        v090 = json.loads(v090_path.read_text(encoding="utf-8"))
        v091 = json.loads(v091_path.read_text(encoding="utf-8")) if v091_path.exists() else None
        rows = [
            json.loads((work_dir / f"seed_all6_gated_exp_spin4_zc_s{s}.json").read_text(encoding="utf-8"))
            for s in PHASE_A_SEEDS
        ]
        decision = evaluate_v091_decision(
            all6_ce_seeds=[r["eval"]["eval_1x_ce_nats"] for r in rows],
            rope_ce_seeds=[r["eval"]["eval_1x_ce_nats"] for r in v090["models"]["rope_only"]],
            path_ce_seeds=[r["eval"]["eval_1x_ce_nats"] for r in v090["models"]["path_noconv"]],
            all6_struct4x_seeds=[r["eval"]["primary_struct_4x_d3_acc_pct"] for r in rows],
            rope_struct4x_seeds=[r["eval"]["primary_struct_4x_d3_acc_pct"] for r in v090["models"]["rope_only"]],
            hybrid_struct4x_seeds=[r["eval"]["primary_struct_4x_d3_acc_pct"] for r in v090["models"]["hybrid_exp_spin4"]],
            path_struct4x_seeds=[r["eval"]["primary_struct_4x_d3_acc_pct"] for r in v090["models"]["path_noconv"]],
        )
        if v091 is not None:
            v091_rows = v091["models"]["all6_exp_spin4_zc"]
            decision["all6_gated_vs_v091_ungated_4x"] = paired_seed_test(
                [r["eval"]["primary_struct_4x_d3_acc_pct"] for r in rows],
                [r["eval"]["primary_struct_4x_d3_acc_pct"] for r in v091_rows],
            )
            decision["all6_gated_vs_v091_ungated_1x_ce"] = paired_seed_test(
                [r["eval"]["eval_1x_ce_nats"] for r in rows],
                [r["eval"]["eval_1x_ce_nats"] for r in v091_rows],
            )
        out = {
            "benchmark": "v092_gated_decoupled_all6_exp_spin4_real_code",
            "dataset_card": card,
            "v090_baseline_source": str(v090_path.name),
            "v091_baseline_source": str(v091_path.name) if v091 is not None else None,
            "lr_sweep": json.loads((work_dir / "lr_sweep_all6_gated_exp_spin4_zc.json").read_text(encoding="utf-8")),
            "models": {
                "all6_gated_exp_spin4_zc": rows,
                "v091_all6_exp_spin4_zc_ref": v091["models"]["all6_exp_spin4_zc"] if v091 is not None else None,
                "v090_path_noconv_ref": v090["models"]["path_noconv"],
                "v090_hybrid_exp_spin4_ref": v090["models"]["hybrid_exp_spin4"],
                "v090_rope_only_ref": v090["models"]["rope_only"],
            },
            "decision_table": decision,
        }
        out_p = Path(args.out) if args.out else ROOT / "benchmarks" / "results" / "v092_gated_decoupled_exp_spin4.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {out_p} | Decision={decision['decision']}", flush=True)
        return 0

    print("Specify --smoke, --parity-only, or --stage lr-sweep|train-seed|aggregate.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
