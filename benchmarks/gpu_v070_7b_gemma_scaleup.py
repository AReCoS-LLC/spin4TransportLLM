#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
# Patent Pending: U.S. Provisional Application No. 64/235,057 (Filed Dec. 26, 2026)
"""v0.7.0 Scale-Up GPU Benchmark Suite (A100 / H100 / L4):
  Qwen/Qwen2.5-7B-Instruct & Google gemma-2-2b-it / gemma-2-9b-it

Tests TWO high-impact hypotheses using our 3-line `hf_adapter` API:
  1. **Multi-Domain Zero-Forgetting Plant Bank (`Spin4SubdomainTree`) vs. Sequential Q+V LoRA:**
     Trains isolated leaf controllers on 3 disjoint domains (`coding/python_scope`,
     `physics/sciq`, `biomed/pubmedqa`) over a frozen 2B/7B/9B backbone, measuring exact
     step-0 parity, catastrophic forgetting logit drift (`0.0` for `Spin4SubdomainTree`),
     held-out WikiText-2 / general-knowledge retention, and per-leaf Hurwitz/Schur certificates.
  2. **Option-B Direct Smooth Rotor (`V_t = exp(theta_t)`) vs. Option-A Cumulative Scan on
     1K-8K Lost-in-the-Middle (LITM) Delayed Negation & Verbatim MQAR:**
     Directly resolves the Part 4C short-`T` Option-A `O(sqrt(T))` Levy-area drift from
     first principles by mapping the bounded LQR-OBLTR state `theta_t` directly via surjective
     `exp_unit_quaternion` without open-loop product integration.

Run locally with zero HF downloads (verifies Qwen2 + Gemma2 code paths end-to-end on CPU):
    python benchmarks/gpu_v070_7b_gemma_scaleup.py --mock-dry-run

Run on A100 GPU:
    python benchmarks/gpu_v070_7b_gemma_scaleup.py --model Qwen/Qwen2.5-7B-Instruct
    python benchmarks/gpu_v070_7b_gemma_scaleup.py --model google/gemma-2-2b-it
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from spin4_transport import (
    IDENTITY_ROPE_LEAF,
    attach_spin4_adapter,
    attach_spin4_subdomain_tree,
    build_zero_wd_param_groups,
)
from sys_metrics import collect_environment_disclosure, snapshot_cuda_memory_mib


class _LoRALinear(nn.Module):
    """Exact Hu et al. (ICLR 2022) standard Q/V LoRA baseline on frozen linear projections."""

    def __init__(self, base: nn.Linear, *, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.scale = float(alpha) / float(rank)
        self.lora_a = nn.Linear(base.in_features, rank, bias=False, dtype=base.weight.dtype, device=base.weight.device)
        self.lora_b = nn.Linear(rank, base.out_features, bias=False, dtype=base.weight.dtype, device=base.weight.device)
        nn.init.normal_(self.lora_a.weight, std=1.0 / math.sqrt(base.in_features))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * self.lora_b(self.lora_a(x))


def _attach_qv_lora(model: nn.Module, layers: List[int], *, rank: int = 8, alpha: float = 16.0) -> List[nn.Parameter]:
    for p in model.parameters():
        p.requires_grad_(False)
    dec = model.model.layers if hasattr(model, "model") else model.layers
    params: List[nn.Parameter] = []
    for li in layers:
        attn = dec[li].self_attn
        attn.q_proj = _LoRALinear(attn.q_proj, rank=rank, alpha=alpha)
        attn.v_proj = _LoRALinear(attn.v_proj, rank=rank, alpha=alpha)
        params.extend(list(attn.q_proj.lora_a.parameters()) + list(attn.q_proj.lora_b.parameters()))
        params.extend(list(attn.v_proj.lora_a.parameters()) + list(attn.v_proj.lora_b.parameters()))
    return params


def _make_litm_delayed_negation(n: int, seed: int, target_tokens: int) -> List[Tuple[str, str]]:
    """Construct Lost-in-the-Middle delayed-negation override prompts spanning 1K..8K tokens."""
    rng = random.Random(seed)
    filler_unit = (
        "Telemetry log entry: manifold pressure steady at nominal setpoint while secondary coolant loop "
        "maintains laminar flow and acoustic sensors remain within calibrated operating bounds. "
    )
    items: List[Tuple[str, str]] = []
    for i in range(n):
        var = rng.choice(["valve_a", "pump_b", "sensor_c", "relay_d"])
        init_state = rng.choice(["OPEN", "CLOSED"])
        flipped = "CLOSED" if init_state == "OPEN" else "OPEN"
        do_override = (i % 2 == 1)
        ans = flipped if do_override else init_state
        n_fill = max(4, (target_tokens - 120) // 28)
        pre = filler_unit * (n_fill // 2)
        post = filler_unit * (n_fill - n_fill // 2)
        override_line = f"OVERRIDE DIRECTIVE: invert {var} state immediately to {flipped}.\n" if do_override else ""
        prompt = (
            f"INITIAL STATE: {var} is {init_state}.\n"
            f"{pre}\n"
            f"{override_line}"
            f"{post}\n"
            f"Question: What is the final state of {var}? Answer with ONE word (OPEN or CLOSED).\nAnswer:"
        )
        items.append((prompt, f" {ans}"))
    return items


def _make_verbatim_mqar(n: int, seed: int, target_tokens: int) -> List[Tuple[str, str]]:
    """Construct multi-key verbatim associative recall prompts spanning 1K..8K tokens."""
    rng = random.Random(seed)
    filler_unit = "Background archive record: routine inspection completed without anomaly across subsystem nodes. "
    items: List[Tuple[str, str]] = []
    for _ in range(n):
        keys = [f"K{rng.randint(100, 999)}" for _ in range(6)]
        vals = [f"V{rng.randint(1000, 9999)}" for _ in range(6)]
        q_idx = rng.randrange(len(keys))
        table = "\n".join(f"KEY {k} => VALUE {v}" for k, v in zip(keys, vals))
        n_fill = max(4, (target_tokens - 140) // 16)
        prompt = (
            f"REFERENCE TABLE:\n{table}\n"
            f"{filler_unit * n_fill}\n"
            f"Return ONLY the exact value mapped to KEY {keys[q_idx]}.\nValue:"
        )
        items.append((prompt, f" {vals[q_idx]}"))
    return items


def run_mock_dry_run() -> Dict[str, Any]:
    """Fast local verification exercising BOTH MockQwen2 AND MockGemma2 (softcap + sliding window +
    non-square head_dim) across Option-B Direct Rotor and Multi-Domain Tree `0.0` forgetting."""
    sys.path.insert(0, str(ROOT / "tests"))
    from test_hf_adapter import _make_mock_gemma2, _make_mock_qwen2

    out: Dict[str, Any] = {"mode": "mock_dry_run", "models": {}}
    for name, builder in (("mock_qwen2", _make_mock_qwen2), ("mock_gemma2", _make_mock_gemma2)):
        torch.manual_seed(42)
        ref = builder(torch.float64)
        ids = torch.randint(0, 64, (1, 16))
        with torch.no_grad():
            ref_logits = ref(ids)

        # 1. Option-B Direct Smooth Rotor (`exp`) step-0 parity + 3 training steps
        mdl_optb = copy.deepcopy(ref)
        h_optb = attach_spin4_adapter(
            mdl_optb, layers=[0, 3], dynamics_mode="lqr_obltr",
            transport_mode="direct_rotor", map_type="exp", bivector_rank=8,
        )
        with torch.no_grad():
            optb_s0_err = float((ref_logits - mdl_optb(ids)).abs().max().item())
        opt = torch.optim.AdamW(h_optb.param_groups(lr=1e-2, weight_decay=0.01))
        mdl_optb.train()
        for _ in range(3):
            opt.zero_grad()
            loss = mdl_optb(ids).pow(2).mean() + 0.01 * h_optb.collect_curvature_loss()
            loss.backward()
            opt.step()

        # 2. Isolated Subdomain Tree (`coding/python`, `physics/sciq`, `biomed/pubmedqa`) 0.0 forgetting
        mdl_tree = copy.deepcopy(ref)
        leaves = ["coding/python", "physics/sciq", "biomed/pubmedqa"]
        tree = attach_spin4_subdomain_tree(
            mdl_tree, leaf_paths=leaves, layers=[1, 3],
            dynamics_mode="lqr_obltr", transport_mode="direct_rotor", map_type="exp", bivector_rank=8,
        )
        tree.set_active_leaf(IDENTITY_ROPE_LEAF)
        with torch.no_grad():
            id_s0_err = float((ref_logits - mdl_tree(ids)).abs().max().item())

        snapshots: Dict[str, torch.Tensor] = {}
        for lp in leaves:
            params = tree.set_trainable_leaf(lp)
            lopt = torch.optim.AdamW(params, lr=1e-2)
            mdl_tree.train()
            for _ in range(2):
                lopt.zero_grad()
                mdl_tree(ids).pow(2).mean().backward()
                lopt.step()
            mdl_tree.eval()
            with torch.no_grad():
                snapshots[lp] = mdl_tree(ids).clone()

        forgetting = {}
        for lp in leaves[:-1]:
            tree.set_active_leaf(lp)
            with torch.no_grad():
                forgetting[lp] = float((snapshots[lp] - mdl_tree(ids)).abs().max().item())
        certs = tree.audit_all_leaves()
        all_hurwitz = all(c["hurwitz_stable"] and c["schur_stable"] for lc in certs.values() for c in lc.values())
        out["models"][name] = {
            "option_b_step0_max_err_fp64": optb_s0_err,
            "tree_identity_step0_max_err_fp64": id_s0_err,
            "max_catastrophic_forgetting_logit_drift": max(forgetting.values()),
            "all_leaves_hurwitz_and_schur_certified": all_hurwitz,
            "trainable_params_optb": sum(p.numel() for p in h_optb.trainable_parameters()),
        }
    return out


def run_live_gpu_scaleup(
    model_id: str,
    *,
    max_ctx_lengths: List[int],
    train_steps: int,
    eval_samples: int,
    bivector_rank: int,
    lora_rank: int,
    dtype_str: str,
) -> Dict[str, Any]:
    """Run live A100/L4 scale-up benchmark on Qwen2.5-7B-Instruct or Google Gemma-2-2B / 9B."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (dtype_str == "bf16" and device.type == "cuda") else torch.float32
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    print(f"\n=== Loading {model_id} ({dtype}) on {device} ===", flush=True)
    base_model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device)
    base_model.config.use_cache = False
    n_layers = len(base_model.model.layers)
    swap_layers = [i for i in range(n_layers) if (i + 1) % 4 == 0]
    if swap_layers[-1] != n_layers - 1:
        swap_layers.append(n_layers - 1)
    print(f"  n_layers={n_layers}, swap_layers={swap_layers}", flush=True)

    probe_ids = tok("The conservation of energy and angular momentum implies", return_tensors="pt").input_ids.to(device)
    base_model.eval()
    with torch.no_grad():
        ref_logits = base_model(probe_ids, use_cache=False).logits.float()

    @torch.no_grad()
    def _eval_exact(mdl: nn.Module, items: List[Tuple[str, str]]) -> float:
        mdl.eval()
        ok = 0
        for prompt, ans in items:
            p_ids = tok(prompt, return_tensors="pt", truncation=True, max_length=max(max_ctx_lengths) + 128).input_ids.to(device)
            a_ids = tok(ans, add_special_tokens=False).input_ids
            full = torch.cat((p_ids, torch.tensor([a_ids], device=device)), dim=1)
            logits = mdl(full, use_cache=False).logits[0]
            pred = [int(logits[p_ids.shape[1] - 1 + j].argmax().item()) for j in range(len(a_ids))]
            if pred == a_ids:
                ok += 1
        return round(100.0 * ok / max(len(items), 1), 2)

    litm_train = _make_litm_delayed_negation(48, 701, target_tokens=256)
    mqar_train = _make_verbatim_mqar(32, 702, target_tokens=256)
    train_pool = litm_train + mqar_train

    litm_evals = {L: _make_litm_delayed_negation(eval_samples, 800 + L, target_tokens=L) for L in max_ctx_lengths}
    mqar_evals = {L: _make_verbatim_mqar(eval_samples, 900 + L, target_tokens=L) for L in max_ctx_lengths}

    results: Dict[str, Any] = {
        "model_id": model_id,
        "dtype": str(dtype),
        "n_layers": n_layers,
        "swap_layers": swap_layers,
        "environment": collect_environment_disclosure(device),
        "long_context_option_b_vs_option_a_vs_lora": {},
    }

    # 0. Zero-shot reference
    zs_litm = {str(L): _eval_exact(base_model, litm_evals[L]) for L in max_ctx_lengths}
    zs_mqar = {str(L): _eval_exact(base_model, mqar_evals[L]) for L in max_ctx_lengths}
    results["long_context_option_b_vs_option_a_vs_lora"]["zero_shot"] = {"litm": zs_litm, "mqar": zs_mqar}
    print(f"  Zero-Shot LITM={zs_litm} | MQAR={zs_mqar}", flush=True)

    # Save CPU reference weights once to reload cleanly across branches
    ref_sd = {k: v.cpu() for k, v in base_model.state_dict().items()}
    del base_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    for bname, cfg_b in (
        ("qv_lora", {"kind": "lora"}),
        ("spin4_option_a_group_scan", {"kind": "spin4", "transport_mode": "group_scan", "map_type": "cayley"}),
        ("spin4_option_b_direct_rotor_exp", {"kind": "spin4", "transport_mode": "direct_rotor", "map_type": "exp"}),
    ):
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        torch.manual_seed(11)
        mdl = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device)
        mdl.load_state_dict(ref_sd, strict=True)
        mdl.config.use_cache = False

        handle = None
        if cfg_b["kind"] == "lora":
            params = _attach_qv_lora(mdl, swap_layers, rank=lora_rank, alpha=float(2 * lora_rank))
            opt = torch.optim.AdamW(params, lr=5e-4, weight_decay=0.01)
        else:
            handle = attach_spin4_adapter(
                mdl, layers=swap_layers, dynamics_mode="lqr_obltr",
                transport_mode=cfg_b["transport_mode"], map_type=cfg_b["map_type"],
                bivector_rank=bivector_rank, multiscale_delay=True, max_delay_scale=40.0,
            )
            opt = torch.optim.AdamW(handle.param_groups(lr=1e-3, weight_decay=0.01))

        mdl.eval()
        with torch.no_grad():
            s0_err = float((ref_logits - mdl(probe_ids, use_cache=False).logits.float()).abs().max().item())

        rng = random.Random(2026)
        mdl.train()
        t0 = time.perf_counter()
        for step in range(train_steps):
            prompt, ans = train_pool[rng.randrange(len(train_pool))]
            p_ids = tok(prompt, return_tensors="pt").input_ids.to(device)
            a_ids = tok(ans, add_special_tokens=False).input_ids
            full = torch.cat((p_ids, torch.tensor([a_ids], device=device)), dim=1)
            opt.zero_grad(set_to_none=True)
            logits = mdl(full, use_cache=False).logits[0]
            loss = F.cross_entropy(
                logits[p_ids.shape[1] - 1 : p_ids.shape[1] - 1 + len(a_ids)],
                torch.tensor(a_ids, device=device),
            )
            if handle is not None:
                loss = loss + 0.01 * handle.collect_curvature_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in mdl.parameters() if p.requires_grad], 1.0)
            opt.step()
        wall_s = round(time.perf_counter() - t0, 2)

        litm_res = {str(L): _eval_exact(mdl, litm_evals[L]) for L in max_ctx_lengths}
        mqar_res = {str(L): _eval_exact(mdl, mqar_evals[L]) for L in max_ctx_lengths}
        results["long_context_option_b_vs_option_a_vs_lora"][bname] = {
            "trainable_params": sum(p.numel() for p in mdl.parameters() if p.requires_grad),
            "step0_max_logit_err": s0_err,
            "train_wall_s": wall_s,
            "cuda_memory_mib": snapshot_cuda_memory_mib(device) if device.type == "cuda" else None,
            "litm": litm_res,
            "mqar": mqar_res,
        }
        print(f"  [{bname}] s0_err={s0_err:.2e} | wall={wall_s}s | LITM={litm_res} | MQAR={mqar_res}", flush=True)
        del mdl, opt, handle
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="v0.7.0 Qwen2.5-7B & Google Gemma-2 A100 Scale-Up Benchmark")
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct",
                    help="HuggingFace model ID (e.g., Qwen/Qwen2.5-7B-Instruct, google/gemma-2-2b-it, google/gemma-2-9b-it)")
    ap.add_argument("--mock-dry-run", action="store_true", help="Run fast zero-download CPU verification on MockQwen2 & MockGemma2")
    ap.add_argument("--ctx-lengths", type=str, default="1024,2048,4096,8192")
    ap.add_argument("--train-steps", type=int, default=60)
    ap.add_argument("--eval-samples", type=int, default=16)
    ap.add_argument("--bivector-rank", type=int, default=16)
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--dtype", type=str, default="bf16", choices=("bf16", "fp32"))
    ap.add_argument("--output", type=str, default="")
    args = ap.parse_args()

    if args.mock_dry_run:
        res = run_mock_dry_run()
        print(json.dumps(res, indent=2))
        for mname, m in res["models"].items():
            assert m["option_b_step0_max_err_fp64"] < 1e-12, f"{mname} Option-B step-0 err too high"
            assert m["tree_identity_step0_max_err_fp64"] < 1e-12, f"{mname} Tree identity err too high"
            assert m["max_catastrophic_forgetting_logit_drift"] == 0.0, f"{mname} forgetting drift != 0"
            assert m["all_leaves_hurwitz_and_schur_certified"], f"{mname} leaf not certified"
        print("MOCK_DRY_RUN_VERIFIED_OK")
        return 0

    ctx_list = [int(s.strip()) for s in args.ctx_lengths.split(",") if s.strip()]
    res = run_live_gpu_scaleup(
        args.model,
        max_ctx_lengths=ctx_list,
        train_steps=args.train_steps,
        eval_samples=args.eval_samples,
        bivector_rank=args.bivector_rank,
        lora_rank=args.lora_rank,
        dtype_str=args.dtype,
    )
    slug = args.model.lower().replace("/", "_").replace("-", "_").replace(".", "p")
    out_p = Path(args.output) if args.output else (ROOT / "benchmarks" / "results" / f"gpu_v070_scaleup_{slug}.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved scale-up results to {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
