#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""v0.9.3 — Item 1 Missing-Baselines Audit on Identical Cached Real-Code Shards.

Pre-registered in docs/PREREGISTRATION_V093_ITEM1_BASELINES.md BEFORE any GPU run:
  Evaluates 4 strictly parameter-matched baselines (29.94M total / 10.64M non-embedding body)
  on the exact SHA-256-verified v0.9.0 codeparrot-clean shards (n=8 seeds 101..108, 100M tok/seed):
    1. nope          : Zero positional encoding (isolates zero-RoPE vs Exp-Spin(4) transport!)
    2. rope_yarn     : RoPE trained at T=512 + exact Peng et al. (ICLR 2024) YaRN at 2x/4x eval
    3. alibi         : Exact Press et al. (ICLR 2022) ALiBi geometric slopes (H=6)
    4. fla_path_conv : Official FLA 0.6.2 PaTHAttention(use_w_shortconv=True, conv_size=3)

Zero silent fallback: `--variant fla_path_conv --path-backend fla` raises RuntimeError if
`flash-linear-attention` is not installed.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from baselines_frontier import PaTHAttentionBlock, StandardCausalAttentionBlock
from bench_v090_code_structure_hybrid import (
    PHASE_A_LR_GRID,
    PHASE_A_SEEDS,
    _detect_fla_info,
    evaluate_model_phase_a,
    make_gpt2_bpe_tokenizer,
    make_regex_code_tokenizer,
)
from bench_v091_all6_zerocarrier_exp_spin4 import (
    V091_DEFAULT_V090_ARCHIVE,
    _verify_dataset_matches_v090,
)
from spin4_transport import build_zero_wd_param_groups
from stats_ci import paired_seed_test, seed_summary_with_ci
from sys_metrics import collect_environment_disclosure

V093_VARIANTS: Tuple[str, ...] = ("nope", "rope_yarn", "alibi", "fla_path_conv", "nope_forget")
V093_LR_GRID: Tuple[float, ...] = tuple(PHASE_A_LR_GRID)  # (3e-4, 6e-4, 1e-3, 1.5e-3, 2.5e-3, 4e-3)
V093_DEFAULT_V092_ARCHIVE = ROOT / "benchmarks" / "results" / "v092_gated_decoupled_exp_spin4.json"


class FLAPaTHConvCodeBlock(nn.Module):
    """Pre-Norm causal PaTH (use_w_shortconv=True) using official FLA 0.6.2 Triton PaTHAttention.

    Zero silent fallback: raises RuntimeError if `flash-linear-attention` is not installed.
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, *, layer_idx: int = 0) -> None:
        super().__init__()
        try:
            from fla.layers.path_attn import PaTHAttention  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                f"path_backend='fla' requires official flash-linear-attention installed; zero silent fallback ({exc})"
            ) from exc
        head_dim = d_model // n_heads
        if head_dim not in (16, 32, 64, 128):
            raise ValueError(f"FLA PaTHAttention requires head_dim in {{16,32,64,128}}, got {head_dim}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = PaTHAttention(
            hidden_size=d_model,
            num_heads=n_heads,
            num_kv_heads=n_heads,
            use_forget_gate=False,
            use_qk_norm=False,
            layer_idx=layer_idx,
            use_low_rank_w=False,
            use_w_shortconv=True,
        )
        nn.init.constant_(self.attn.bt_proj.bias, -2.0)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        out = self.attn(h, attention_mask=None, use_cache=False)
        y = out[0] if isinstance(out, tuple) else out
        x = x + y.to(dtype=x.dtype)
        return x + self.ff(self.ln2(x))


@dataclass(frozen=True)
class Item1BaselineConfig:
    variant: str
    vocab_size: int = 50257
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    d_ff: int = 1536
    train_max_len: int = 512
    path_backend: str = "fla"  # "fla" on GPU (zero silent fallback), "compact_wy" for local CPU smoke only


def item1_locked_configs(path_backend: str = "fla") -> Dict[str, Item1BaselineConfig]:
    """Return locked ~29.94M total (10.64M non-embedding body) Item 1 baseline configs."""
    return {
        "nope": Item1BaselineConfig("nope", d_ff=1536, train_max_len=512),
        "rope_yarn": Item1BaselineConfig("rope_yarn", d_ff=1536, train_max_len=512),
        "alibi": Item1BaselineConfig("alibi", d_ff=1536, train_max_len=512),
        # Pure FoX (NoPE + per-head FP32 scalar forget gate, ZERO Spin(4)):
        # forget_proj adds 6*(384*6+6)=13,860 p; d_ff=1533 subtracts 13,842 p -> 29,937,042 p (+0.00006% vs RoPE!)
        "nope_forget": Item1BaselineConfig("nope_forget", d_ff=1533, train_max_len=512),
        # path_noconv used d_ff=1342 (29,940,504 p); use_w_shortconv=True adds 6*384*3=6,912 p (or 4*6*384=9,216 p)
        # d_ff=1340 subtracts 2*4,614=9,228 p -> 29,938,188..29,940,492 p (<= 0.012% vs RoPE 29,937,024!)
        "fla_path_conv": Item1BaselineConfig(
            "fla_path_conv", d_ff=1340, train_max_len=512, path_backend=path_backend
        ),
    }


class Item1BaselineLM(nn.Module):
    """Tied-embedding causal LM for Item 1 missing baselines (NoPE, RoPE+YaRN, ALiBi, FLA-PaTH+conv)."""

    def __init__(self, cfg: Item1BaselineConfig) -> None:
        super().__init__()
        if cfg.variant not in V093_VARIANTS:
            raise ValueError(f"Unsupported Item 1 variant={cfg.variant!r}; expected one of {V093_VARIANTS}")
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        blocks: List[nn.Module] = []
        for idx in range(cfg.n_layers):
            if cfg.variant == "nope":
                blocks.append(
                    StandardCausalAttentionBlock(
                        cfg.d_model, cfg.n_heads, cfg.d_ff, mode="nope", train_max_len=cfg.train_max_len
                    )
                )
            elif cfg.variant == "rope_yarn":
                blocks.append(
                    StandardCausalAttentionBlock(
                        cfg.d_model, cfg.n_heads, cfg.d_ff, mode="yarn_rope", train_max_len=cfg.train_max_len
                    )
                )
            elif cfg.variant == "alibi":
                blocks.append(
                    StandardCausalAttentionBlock(
                        cfg.d_model, cfg.n_heads, cfg.d_ff, mode="alibi", train_max_len=cfg.train_max_len
                    )
                )
            elif cfg.variant == "nope_forget":
                blocks.append(
                    StandardCausalAttentionBlock(
                        cfg.d_model,
                        cfg.n_heads,
                        cfg.d_ff,
                        mode="nope_forget",
                        train_max_len=cfg.train_max_len,
                        forget_gate_bias=-4.0,
                    )
                )
            elif cfg.variant == "fla_path_conv":
                if cfg.path_backend == "fla":
                    blocks.append(FLAPaTHConvCodeBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, layer_idx=idx))
                elif cfg.path_backend == "compact_wy":
                    blocks.append(
                        PaTHAttentionBlock(
                            cfg.d_model, cfg.n_heads, cfg.d_ff, use_short_conv=True, conv_size=3
                        )
                    )
                else:
                    raise ValueError(f"Unknown path_backend={cfg.path_backend!r}")
        self.blocks = nn.ModuleList(blocks)
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self._init_gpt2_weights()

    def _init_gpt2_weights(self) -> None:
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        for blk in self.blocks:
            for name, p in blk.named_parameters():
                # Preserve PaTH beta_proj/bt_proj near-identity bias=-2.0, FLA short-conv init, and FoX forget_proj init
                if (
                    "beta_proj.bias" in name
                    or "bt_proj.bias" in name
                    or "w_conv1d" in name
                    or "short_conv" in name
                    or "forget_proj.weight" in name
                    or "forget_proj.bias" in name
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

    def non_embedding_param_count(self) -> int:
        return self.param_count() - self.tok_emb.weight.numel()


@torch.no_grad()
def benchmark_prefill_2048(
    model: nn.Module,
    *,
    vocab_size: int,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    batch_size: int = 2,
    seq_len: int = 2048,
    n_warmup: int = 2,
    n_iters: int = 6,
) -> Dict[str, float]:
    """Measure clean batched T=2048 prefill throughput and peak VRAM."""
    model.eval()
    use_amp = bool(device.type == "cuda" and amp_dtype is not None)
    x = torch.randint(0, vocab_size, (batch_size, seq_len), dtype=torch.long, device=device)
    for _ in range(n_warmup):
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    for _ in range(n_iters):
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall = max(time.perf_counter() - t0, 1e-9)
    tot_tok = batch_size * seq_len * n_iters
    peak_mib = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
    return {
        "prefill_2048_tok_per_s": round(tot_tok / wall, 1),
        "prefill_2048_peak_vram_mib": round(peak_mib, 2),
        "prefill_2048_batch_size": float(batch_size),
    }


def train_item1_run(
    cfg: Item1BaselineConfig,
    *,
    train_tokens: np.ndarray,
    lr_max: float,
    seed: int,
    total_tokens: int = 100_000_000,
    t_train: int = 512,
    micro_batch: int = 32,
    grad_accum: int = 2,
    log_every: int = 50,
    device: torch.device,
) -> Tuple[Item1BaselineLM, Dict[str, Any]]:
    """Train one Item 1 baseline seed with exact locked v0.9.0-v0.9.2 budget & RNG."""
    assert micro_batch * grad_accum == 64, f"Locked effective batch is 64; got {micro_batch}*{grad_accum}"
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = device.type == "cuda"
    use_scaler = bool(use_amp and amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    model = Item1BaselineLM(cfg).to(device)
    opt = torch.optim.AdamW(
        build_zero_wd_param_groups(model, lr=lr_max, weight_decay=0.1),
        betas=(0.9, 0.95),
        eps=1e-8,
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
            lr = lr_max * (step / warmup_steps)
        else:
            prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            lr = lr_max * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr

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
                f"[{cfg.variant} s={seed} lr={lr_max:.1e}] step {step}/{total_steps} | "
                f"loss={last_loss:.4f} | {tps:,.0f} tok/s | elapsed={elapsed/60:.1f}m | ETA={eta_min:.1f}m",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_s = max(time.perf_counter() - t0, 1e-9)
    trained_tokens = total_steps * tokens_per_step
    peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
    return model, {
        "seed": seed,
        "lr_max": lr_max,
        "steps": total_steps,
        "trained_tokens": trained_tokens,
        "final_train_loss": round(last_loss, 5),
        "train_wall_s": round(wall_s, 2),
        "train_tok_per_s": round(trained_tokens / wall_s, 1),
        "train_peak_vram_mib": round(peak_vram, 2),
        "amp_dtype": str(amp_dtype) if use_amp else "float32",
    }


def evaluate_item1_gate(
    *,
    v092_seeds: Sequence[Dict[str, Any]],
    nope_seeds: Sequence[Dict[str, Any]],
    yarn_seeds: Optional[Sequence[Dict[str, Any]]] = None,
    alibi_seeds: Optional[Sequence[Dict[str, Any]]] = None,
    path_conv_seeds: Optional[Sequence[Dict[str, Any]]] = None,
    path_noconv_seeds: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Evaluate the pre-registered Item 1 Kill/Pass Gate (zero softened criteria)."""
    def _d3(seeds): return [float(s["eval"]["horizons"]["4x"]["delim_d3_acc_pct"]) for s in seeds]
    def _sc(seeds): return [float(s["eval"]["horizons"]["4x"]["scope_acc_pct"]) for s in seeds]
    def _ce(seeds): return [float(s["eval"]["eval_1x_ce_nats"]) for s in seeds]

    v92_d3, v92_sc, v92_ce = _d3(v092_seeds), _sc(v092_seeds), _ce(v092_seeds)
    np_d3, np_sc, np_ce = _d3(nope_seeds), _sc(nope_seeds), _ce(nope_seeds)

    vs_nope_d3 = paired_seed_test(v92_d3, np_d3)
    vs_nope_sc = paired_seed_test(v92_sc, np_sc)
    vs_nope_ce = paired_seed_test(v92_ce, np_ce)

    d3_mean_gain = float(vs_nope_d3["mean_diff"])
    d3_sig = float(vs_nope_d3["p_paired_perm_exact"]) < 0.05 and d3_mean_gain > 0.0
    sc_sig = float(vs_nope_sc["p_paired_perm_exact"]) < 0.05 and float(vs_nope_sc["mean_diff"]) > 0.0

    if d3_sig and d3_mean_gain >= 5.0 and sc_sig:
        gate_verdict = "PASS_NOPE_GATE"
    elif d3_sig:
        gate_verdict = "MARGINAL_OVER_NOPE"
    else:
        gate_verdict = "FAIL_NOPE_GATE"

    out: Dict[str, Any] = {
        "n_seeds": len(nope_seeds),
        "primary_nope_gate_verdict": gate_verdict,
        "v092_vs_nope": {
            "4x_d3": vs_nope_d3,
            "4x_scope": vs_nope_sc,
            "1x_ce": vs_nope_ce,
        },
        "summaries": {
            "v092_all6_gated": {"4x_d3": seed_summary_with_ci(v92_d3), "4x_scope": seed_summary_with_ci(v92_sc), "1x_ce": seed_summary_with_ci(v92_ce)},
            "nope": {"4x_d3": seed_summary_with_ci(np_d3), "4x_scope": seed_summary_with_ci(np_sc), "1x_ce": seed_summary_with_ci(np_ce)},
        },
    }
    for key, seeds in [
        ("rope_yarn", yarn_seeds),
        ("alibi", alibi_seeds),
        ("fla_path_conv", path_conv_seeds),
    ]:
        if seeds:
            kd3, ksc, kce = _d3(seeds), _sc(seeds), _ce(seeds)
            out["summaries"][key] = {
                "4x_d3": seed_summary_with_ci(kd3),
                "4x_scope": seed_summary_with_ci(ksc),
                "1x_ce": seed_summary_with_ci(kce),
            }
            out[f"v092_vs_{key}"] = {
                "4x_d3": paired_seed_test(v92_d3, kd3),
                "4x_scope": paired_seed_test(v92_sc, ksc),
                "1x_ce": paired_seed_test(v92_ce, kce),
            }
    if path_conv_seeds and path_noconv_seeds:
        out["fla_path_conv_vs_path_noconv"] = {
            "4x_d3": paired_seed_test(_d3(path_conv_seeds), _d3(path_noconv_seeds)),
            "4x_scope": paired_seed_test(_sc(path_conv_seeds), _sc(path_noconv_seeds)),
            "1x_ce": paired_seed_test(_ce(path_conv_seeds), _ce(path_noconv_seeds)),
        }
    return out


def run_smoke_test(steps: int = 6, t_train: int = 32) -> Dict[str, Any]:
    """Fast local CPU smoke test verifying param parity, causality, YaRN/ALiBi/NoPE/PaTH+conv forward+backward."""
    dev = torch.device("cpu")
    # 1. Verify full-scale parameter parity (using compact_wy proxy for PaTH+conv on CPU; exact same conv_size=3 param count!)
    cfgs_full = item1_locked_configs(path_backend="compact_wy")
    full_params: Dict[str, int] = {}
    full_body_params: Dict[str, int] = {}
    for k, c in cfgs_full.items():
        m = Item1BaselineLM(c)
        full_params[k] = m.param_count()
        full_body_params[k] = m.non_embedding_param_count()
    ref_p = full_params["nope"]
    for k, p in full_params.items():
        rel = abs(p - ref_p) / ref_p
        assert rel < 0.0005, f"Full-scale param parity violated for {k}: {p} vs {ref_p} ({rel:.4%})"

    # 2. Tiny smoke training & eval across all 4 variants
    sample_code = (
        "def compute_nested(items):\n"
        "    total = 0\n"
        "    for idx, val in enumerate(items):\n"
        "        if val > 0:\n"
        "            total += ((val + idx) * (val - 1))\n"
        "    return total\n"
    )
    tok_fn, vocab_size = make_regex_code_tokenizer([sample_code], max_vocab=256)
    ids, _ = tok_fn(sample_code)
    shard = np.array((ids * 60)[: max(400, 12 * t_train)], dtype=np.uint16)
    smoke_out: Dict[str, Any] = {
        "full_scale_params": full_params,
        "full_scale_non_embedding_body_params": full_body_params,
        "variants": {},
    }
    for v in V093_VARIANTS:
        c_small = Item1BaselineConfig(
            variant=v, vocab_size=vocab_size, d_model=48, n_layers=2, n_heads=6,
            d_ff=96 if v != "fla_path_conv" else 84, train_max_len=t_train, path_backend="compact_wy"
        )
        m, tr = train_item1_run(
            c_small, train_tokens=shard, lr_max=2e-3, seed=101,
            total_tokens=steps * 64 * t_train, t_train=t_train, micro_batch=16, grad_accum=4,
            log_every=0, device=dev,
        )
        # Check 4x forward cleanly works without shape/mask crash
        x4 = torch.randint(0, vocab_size, (1, 4 * t_train), dtype=torch.long)
        with torch.no_grad():
            y4 = m(x4)
        assert y4.shape == (1, 4 * t_train, vocab_size) and torch.isfinite(y4).all()
        smoke_out["variants"][v] = {"params_small": m.param_count(), "final_loss": tr["final_train_loss"], "ok_4x": True}
    return smoke_out


def run_preflight(path_backend: str = "fla") -> Dict[str, Any]:
    """Verify full-scale parameter parity across all 4 arms (including live FLA 0.6.2 use_w_shortconv=True)."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fla_info = _detect_fla_info()
    cfgs = item1_locked_configs(path_backend=path_backend)
    counts: Dict[str, int] = {}
    body_counts: Dict[str, int] = {}
    for k, c in cfgs.items():
        m = Item1BaselineLM(c)
        counts[k] = m.param_count()
        body_counts[k] = m.non_embedding_param_count()
        del m
    ref_p = counts["nope"]
    for k, p in counts.items():
        rel = abs(p - ref_p) / ref_p
        if rel >= 0.001:
            raise RuntimeError(f"Parameter parity check failed for {k}: {p} vs {ref_p} ({rel:.4%})")
    if dev.type == "cuda" and path_backend == "fla":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        m_chk = Item1BaselineLM(cfgs["fla_path_conv"]).to(dev)
        x = torch.randint(0, 50257, (2, 64), device=dev)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            y = m_chk(x)
            loss = y.float().mean()
        loss.backward()
        del m_chk
        torch.cuda.empty_cache()
    return {
        "device": str(dev),
        "fla_status": fla_info,
        "path_backend": path_backend,
        "full_scale_params": counts,
        "full_scale_non_embedding_body_params": body_counts,
        "all_passed": True,
    }


def run_item1_stage(
    *,
    stage: str,
    variant: str,
    path_backend: str,
    data_dir: Path,
    work_dir: Path,
    v090_archive_path: Path,
    v092_archive_path: Path,
    seed: int = 101,
    lr: float = 2.5e-3,
    micro_batch: int = 0,
    grad_accum: int = 0,
    log_every: int = 100,
    out_path_override: Optional[Path] = None,
    require_clean_git: bool = True,
    sweep_tokens: int = 15_000_000,
    seed_tokens: int = 100_000_000,
    t_train: int = 512,
    n_val_chunks: int = 500,
    n_test_chunks: int = 2000,
    lr_grid: Sequence[float] = V093_LR_GRID,
    cfg_override: Optional[Item1BaselineConfig] = None,
    encode_fn_override=None,
) -> Dict[str, Any]:
    """Execute one resumable Item 1 stage (`lr-sweep`, `train-seed`, or `aggregate`)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    v090_archive = json.loads(v090_archive_path.read_text(encoding="utf-8"))
    v092_archive = json.loads(v092_archive_path.read_text(encoding="utf-8"))

    if stage in ("lr-sweep", "train-seed"):
        # Fail fast on dirty git or SHA-256 dataset mismatch BEFORE any training starts!
        _ = collect_environment_disclosure(repo_root=ROOT, require_clean_git=require_clean_git)
        _verify_dataset_matches_v090(data_dir, v090_archive_path)

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if variant == "fla_path_conv" and path_backend == "fla" and dev.type != "cuda":
            raise RuntimeError("fla_path_conv with path_backend='fla' requires CUDA GPU.")
        fla_info = _detect_fla_info()
        amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        if micro_batch > 0 and grad_accum > 0:
            mb, ga = micro_batch, grad_accum
        else:
            vram_gib = (torch.cuda.get_device_properties(dev).total_memory / float(1024 ** 3)) if dev.type == "cuda" else 0.0
            mb = 32 if vram_gib >= 20.0 else 16
            ga = 64 // mb

        cfg = cfg_override if cfg_override is not None else item1_locked_configs(path_backend=path_backend)[variant]
        train_tokens = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
        val_tokens = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
        test_tokens = np.memmap(data_dir / "test.bin", dtype=np.uint16, mode="r")
        test_files = [
            json.loads(line)
            for line in (data_dir / "test_code_files.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if encode_fn_override is not None:
            encode_fn = encode_fn_override
        else:
            encode_fn, _, _ = make_gpt2_bpe_tokenizer()

        if stage == "lr-sweep":
            out_path = work_dir / f"lr_sweep_{variant}.json"
            partial_path = work_dir / f"lr_sweep_{variant}_partial.json"
            results: List[Dict[str, Any]] = []
            if partial_path.exists():
                results = json.loads(partial_path.read_text(encoding="utf-8")).get("grid", [])
            done_lrs = {round(float(r["lr_max"]), 10) for r in results}

            for lr_val in lr_grid:
                if round(float(lr_val), 10) in done_lrs:
                    print(f"[v0.9.3] SKIP already-completed sweep {variant} lr={lr_val:.1e}", flush=True)
                    continue
                model, tr = train_item1_run(
                    cfg, train_tokens=train_tokens, lr_max=float(lr_val), seed=9999,
                    total_tokens=sweep_tokens, t_train=t_train, micro_batch=mb, grad_accum=ga,
                    log_every=log_every, device=dev,
                )
                ev = evaluate_model_phase_a(
                    model, test_tokens=val_tokens, test_code_records=[], encode_fn=encode_fn,
                    t_train=t_train, n_ppl_chunks=n_val_chunks, device=dev,
                    amp_dtype=(amp_dtype if dev.type == "cuda" else None),
                )
                row = {"val_ce_nats": ev["eval_1x_ce_nats"], "val_ppl": ev["eval_1x_ppl"], **tr}
                results.append(row)
                partial_path.write_text(json.dumps({"variant": variant, "grid": results}, indent=2) + "\n", encoding="utf-8")
                print(
                    f"[v0.9.3 SWEEP {variant}] lr={lr_val:.1e} -> val_ppl={row['val_ppl']:.4f} "
                    f"({tr['train_tok_per_s']:,.0f} tok/s)",
                    flush=True,
                )
                del model
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

            results.sort(key=lambda r: float(r["lr_max"]))
            best = min(results, key=lambda r: float(r["val_ce_nats"]))
            lrs_sorted = [float(r["lr_max"]) for r in results]
            best_lr = float(best["lr_max"])
            payload = {
                "stage": "lr_sweep",
                "variant": variant,
                "config": asdict(cfg),
                "fla_status": fla_info,
                "environment": collect_environment_disclosure(
                    repo_root=ROOT,
                    require_clean_git=require_clean_git,
                    config={"variant": variant, "stage": "lr_sweep"},
                ),
                "selected_lr_max": best_lr,
                "interior_lr_optimum": bool(best_lr != min(lrs_sorted) and best_lr != max(lrs_sorted)),
                "grid": results,
            }
            out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            print(f"[v0.9.3] Wrote {out_path} | winner lr={best_lr:.1e} (interior={payload['interior_lr_optimum']})", flush=True)
            return payload

        # train-seed
        model, tr = train_item1_run(
            cfg, train_tokens=train_tokens, lr_max=lr, seed=seed,
            total_tokens=seed_tokens, t_train=t_train, micro_batch=mb, grad_accum=ga,
            log_every=log_every, device=dev,
        )
        ev = evaluate_model_phase_a(
            model, test_tokens=test_tokens, test_code_records=test_files, encode_fn=encode_fn,
            t_train=t_train, n_ppl_chunks=n_test_chunks, device=dev,
            amp_dtype=(amp_dtype if dev.type == "cuda" else None),
        )
        pf2048 = benchmark_prefill_2048(
            model, vocab_size=cfg.vocab_size, device=dev,
            amp_dtype=(amp_dtype if dev.type == "cuda" else None),
            seq_len=4 * t_train,
        )
        ev.update(pf2048)
        payload = {
            "stage": "train_seed",
            "variant": variant,
            "config": asdict(cfg),
            "params": model.param_count(),
            "non_embedding_body_params": model.non_embedding_param_count(),
            "fla_status": fla_info,
            "environment": collect_environment_disclosure(
                repo_root=ROOT,
                require_clean_git=require_clean_git,
                config={"variant": variant, "seed": seed, "lr": lr},
            ),
            "train": tr,
            "eval": ev,
        }
        out_path = work_dir / f"seed_{variant}_s{seed}.json"
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(
            f"[v0.9.3 DONE {variant} s={seed}] 1x_PPL={ev['eval_1x_ppl']} | "
            f"4x_d3={ev['horizons']['4x']['delim_d3_acc_pct']}% | 4x_scope={ev['horizons']['4x']['scope_acc_pct']}% | "
            f"inf512={ev['inference_tok_per_s']:,.0f} | prefill2048={ev['prefill_2048_tok_per_s']:,.0f} tok/s",
            flush=True,
        )
        return payload

    if stage == "aggregate":
        models_out: Dict[str, List[Dict[str, Any]]] = {}
        sweeps_out: Dict[str, Any] = {}
        for v in V093_VARIANTS:
            sw_p = work_dir / f"lr_sweep_{v}.json"
            if sw_p.exists():
                sweeps_out[v] = json.loads(sw_p.read_text(encoding="utf-8"))
            v_seeds: List[Dict[str, Any]] = []
            for s in PHASE_A_SEEDS:
                sp = work_dir / f"seed_{v}_s{s}.json"
                if sp.exists():
                    v_seeds.append(json.loads(sp.read_text(encoding="utf-8")))
            if len(v_seeds) == len(PHASE_A_SEEDS):
                models_out[v] = v_seeds

        if "nope" not in models_out:
            raise SystemExit("Cannot aggregate Item 1 gate without all 8 completed `nope` seeds.")

        gate = evaluate_item1_gate(
            v092_seeds=v092_archive["models"]["all6_gated_exp_spin4_zc"],
            nope_seeds=models_out["nope"],
            yarn_seeds=models_out.get("rope_yarn"),
            alibi_seeds=models_out.get("alibi"),
            path_conv_seeds=models_out.get("fla_path_conv"),
            path_noconv_seeds=v090_archive["models"]["path_noconv"],
        )
        final = {
            "benchmark": "v0.9.3 Item 1 Missing-Baselines Audit (NoPE, RoPE+YaRN, ALiBi, FLA-PaTH+conv)",
            "dataset_card": v090_archive["dataset_card"],
            "lr_sweeps": sweeps_out,
            "models": models_out,
            "gate_evaluation": gate,
        }
        out_path = out_path_override if out_path_override is not None else (work_dir / "v093_item1_missing_baselines.json")
        out_path.write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {out_path} | Primary NoPE Gate={gate['primary_nope_gate_verdict']}", flush=True)
        return final

    raise ValueError(f"Unsupported stage: {stage!r}")


def main() -> int:
    ap = argparse.ArgumentParser(description="v0.9.3 Item 1 Missing-Baselines Audit")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-steps", type=int, default=4)
    ap.add_argument("--preflight", action="store_true", help="Verify full-scale param parity & FLA conv kernel")
    ap.add_argument("--stage", type=str, default="", choices=["", "lr-sweep", "train-seed", "aggregate"])
    ap.add_argument("--variant", type=str, default="nope", choices=list(V093_VARIANTS))
    ap.add_argument("--path-backend", type=str, default="fla", choices=["fla", "compact_wy"])
    ap.add_argument("--data-dir", type=str, default="docs_local/v090_data")
    ap.add_argument("--work-dir", type=str, default="docs_local/v093_runs")
    ap.add_argument("--v090-archive", type=str, default=str(V091_DEFAULT_V090_ARCHIVE))
    ap.add_argument("--v092-archive", type=str, default=str(V093_DEFAULT_V092_ARCHIVE))
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--micro-batch", type=int, default=0)
    ap.add_argument("--grad-accum", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--confirm-owner-approval", action="store_true")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    if args.smoke:
        out = run_smoke_test(steps=args.smoke_steps)
        print(json.dumps(out, indent=2))
        return 0

    if args.preflight:
        out = run_preflight(path_backend=args.path_backend)
        print(json.dumps(out, indent=2))
        return 0

    if args.stage:
        if args.stage in ("lr-sweep", "train-seed") and not args.confirm_owner_approval:
            raise SystemExit("Confirmatory GPU execution requires --confirm-owner-approval.")
        run_item1_stage(
            stage=args.stage,
            variant=args.variant,
            path_backend=args.path_backend,
            data_dir=Path(args.data_dir),
            work_dir=Path(args.work_dir),
            v090_archive_path=Path(args.v090_archive),
            v092_archive_path=Path(args.v092_archive),
            seed=args.seed,
            lr=args.lr,
            micro_batch=args.micro_batch,
            grad_accum=args.grad_accum,
            log_every=args.log_every,
            out_path_override=(Path(args.out) if args.out else None),
            require_clean_git=True,
        )
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
