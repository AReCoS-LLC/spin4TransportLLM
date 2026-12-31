#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Module B (`Run B1`) — Conformal Orthogonal-Residual Router & Isolated Adapter Bank Benchmark.

Pre-registered in docs/PREREGISTRATION_MODULE_B_RUN_B1.md BEFORE any GPU run:
  Evaluates 5 arms across n=5 seeds (101..105) on Qwen/Qwen2.5-0.5B-Instruct:
    1. stock                  : Zero-shot frozen base model
    2. seq_lora               : Sequential shared Q+V LoRA (r=6) across 3 domains
    3. pooled_lora            : Joint pooled Q+V LoRA (r=18, 3x rank parity)
    4. isolated_lora_bank     : Isolated per-leaf Q+V LoRA (r=6) + ConformalOrthogonalResidualCertificate
    5. isolated_expspin4_bank : Isolated per-leaf gated Exp-Spin(4) (static, NO LQR-OBLTR) + same router

  Evaluates BOTH Standard Part 4B OOD (`WikiText-2` + `TruthfulQA-30`) AND
  Hard Stripped-Header OOD (identical `"Question: "` prefix across SciQ, PubMedQA, and TruthfulQA-30)
  with ZERO OOD calibration data!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from spin4_transport import (
    IDENTITY_ROPE_LEAF,
    ConformalOrthogonalResidualCertificate,
    attach_spin4_subdomain_tree,
    build_zero_wd_param_groups,
    leaf_key_from_path,
    leaf_path_str,
)
from stats_ci import paired_seed_test, seed_summary_with_ci
from sys_metrics import collect_environment_disclosure

RUN_B1_SEEDS: Tuple[int, ...] = (101, 102, 103, 104, 105)
RUN_B1_LEAVES: Tuple[str, ...] = (
    "coding/python_scope",
    "physics/sciq",
    "biomed/pubmedqa",
)


def strip_domain_header(prompt: str) -> str:
    """Strip explicit domain header labels so QA prompts share an identical 'Question: ' prefix.

    Used ONLY in the Hard Stripped-Header OOD diagnostic to test pure semantic separation
    without header cues.
    """
    s = prompt.strip()
    s = re.sub(
        r"^(?:Science|Physics|Biomedical|Biology|Medicine|Clinical|General Knowledge|Trivia|Common Sense)\s*(?:Question|Abstract|QA|Q)\s*:\s*",
        "Question: ",
        s,
        flags=re.IGNORECASE,
    )
    if not s.lower().startswith("question:") and "Question:" in s:
        s = s[s.index("Question:") :]
    return s


class IsolatedLoRALinear(nn.Module):
    """Drop-in Q/V linear wrapper hosting strictly isolated per-leaf LoRA (A_k, B_k) banks.

    - When `active_leaf == IDENTITY_ROPE_LEAF`: returns exact base linear output (`0.0000` drift).
    - When training leaf `k`: base weight and all leaves `j != k` are frozen (`0.00%` forgetting).
    - Initialized with `B_k = 0` so every newly added leaf starts at exact base-model identity.
    """

    def __init__(self, base_linear: nn.Linear, *, rank: int = 6, alpha: float = 12.0) -> None:
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.scale = float(alpha) / float(max(rank, 1))
        self.in_features = int(base_linear.in_features)
        self.out_features = int(base_linear.out_features)
        self.lora_a = nn.ModuleDict()
        self.lora_b = nn.ModuleDict()
        self.active_leaf: str = IDENTITY_ROPE_LEAF

    def register_leaf(self, leaf_path: str) -> None:
        key = leaf_key_from_path(leaf_path)
        if key in self.lora_a:
            return
        dtype = self.base.weight.dtype
        device = self.base.weight.device
        a = nn.Linear(self.in_features, self.rank, bias=False, dtype=dtype, device=device)
        b = nn.Linear(self.rank, self.out_features, bias=False, dtype=dtype, device=device)
        nn.init.kaiming_uniform_(a.weight, a=math.sqrt(5))
        nn.init.zeros_(b.weight)
        self.lora_a[key] = a
        self.lora_b[key] = b

    def set_active_leaf(self, leaf_path: Optional[str]) -> None:
        if leaf_path is None or leaf_path == IDENTITY_ROPE_LEAF:
            self.active_leaf = IDENTITY_ROPE_LEAF
            return
        lp = leaf_path_str(leaf_path)
        key = leaf_key_from_path(lp)
        if key not in self.lora_a:
            raise KeyError(f"Unknown LoRA leaf {lp!r}")
        self.active_leaf = lp

    def set_trainable_leaf(self, leaf_path: str) -> List[nn.Parameter]:
        lp = leaf_path_str(leaf_path)
        target_key = leaf_key_from_path(lp)
        self.active_leaf = lp
        params: List[nn.Parameter] = []
        for k in self.lora_a.keys():
            is_t = k == target_key
            for mod in (self.lora_a[k], self.lora_b[k]):
                for p in mod.parameters():
                    p.requires_grad_(is_t)
                    if is_t:
                        params.append(p)
        return params

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.active_leaf == IDENTITY_ROPE_LEAF:
            return out
        key = leaf_key_from_path(self.active_leaf)
        delta = self.lora_b[key](self.lora_a[key](x)) * self.scale
        return out + delta.to(dtype=out.dtype)


class IsolatedLoRABankHandle:
    """Controller handle managing IsolatedLoRALinear wrappers across selected decoder layers."""

    def __init__(self, model: nn.Module, wrappers: List[IsolatedLoRALinear], layer_indices: List[int]) -> None:
        self.model = model
        self.wrappers = wrappers
        self.layer_indices = layer_indices

    def register_leaf(self, leaf_path: str) -> None:
        for w in self.wrappers:
            w.register_leaf(leaf_path)

    def set_active_leaf(self, leaf_path: Optional[str]) -> None:
        for w in self.wrappers:
            w.set_active_leaf(leaf_path)

    def set_trainable_leaf(self, leaf_path: str) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        for w in self.wrappers:
            params.extend(w.set_trainable_leaf(leaf_path))
        return params


def attach_isolated_qv_lora_bank(
    model: nn.Module,
    *,
    layer_indices: Sequence[int],
    leaf_paths: Sequence[str],
    rank: int = 6,
    alpha: float = 12.0,
) -> IsolatedLoRABankHandle:
    """Wrap `q_proj` and `v_proj` in selected HF decoder layers with IsolatedLoRALinear."""
    for p in model.parameters():
        p.requires_grad_(False)
    layers = model.model.layers if hasattr(model, "model") and hasattr(model.model, "layers") else model.layers
    wrappers: List[IsolatedLoRALinear] = []
    for li in layer_indices:
        attn = layers[li].self_attn
        q_w = IsolatedLoRALinear(attn.q_proj, rank=rank, alpha=alpha)
        v_w = IsolatedLoRALinear(attn.v_proj, rank=rank, alpha=alpha)
        for lp in leaf_paths:
            q_w.register_leaf(lp)
            v_w.register_leaf(lp)
        attn.q_proj = q_w
        attn.v_proj = v_w
        wrappers.extend([q_w, v_w])
    return IsolatedLoRABankHandle(model=model, wrappers=wrappers, layer_indices=list(layer_indices))


def evaluate_router_suite(
    router: ConformalOrthogonalResidualCertificate,
    *,
    domain_eval_prefixes: Dict[str, List[torch.Tensor]],
    ood_eval_prefixes: Dict[str, List[torch.Tensor]],
) -> Dict[str, Any]:
    """Evaluate zero-OOD-peeking router accuracy and per-OOD-dataset identity fallback rates."""
    dom_ok, dom_tot = 0, 0
    per_leaf_acc: Dict[str, float] = {}
    per_leaf_median_eta: Dict[str, float] = {}
    for lp, prefs in domain_eval_prefixes.items():
        ok_l = 0
        etas_l: List[float] = []
        for h in prefs:
            dec = router.route_single(h)
            if dec.leaf_path == lp:
                ok_l += 1
            etas_l.append(float(dec.level_scores[0][lp]))
        dom_ok += ok_l
        dom_tot += len(prefs)
        per_leaf_acc[lp] = round(100.0 * ok_l / max(len(prefs), 1), 2)
        etas_l.sort()
        per_leaf_median_eta[lp] = round(etas_l[len(etas_l) // 2], 6) if etas_l else 1.0

    ood_stats: Dict[str, Dict[str, Any]] = {}
    for ood_name, prefs in ood_eval_prefixes.items():
        fb_ok = 0
        min_etas: List[float] = []
        for h in prefs:
            dec = router.route_single(h)
            if dec.used_identity_fallback:
                fb_ok += 1
            min_etas.append(min(float(v) for v in dec.level_scores[0].values()))
        min_etas.sort()
        ood_stats[ood_name] = {
            "n": len(prefs),
            "identity_fallback_pct": round(100.0 * fb_ok / max(len(prefs), 1), 2),
            "median_min_eta": round(min_etas[len(min_etas) // 2], 6) if min_etas else 1.0,
        }

    return {
        "domain_top1_acc_pct": round(100.0 * dom_ok / max(dom_tot, 1), 2),
        "per_leaf_acc_pct": per_leaf_acc,
        "per_leaf_median_eta": per_leaf_median_eta,
        "ood_fallback": ood_stats,
    }


def run_cpu_smoke() -> Dict[str, Any]:
    """Deterministic CPU smoke test verifying ConformalOrthogonalResidualCertificate,
    IsolatedLoRALinear exact 0.00% forgetting, and stripped-header helper without HF downloads.
    """
    torch.manual_seed(101)
    d = 128
    n_tr, n_ev = 48, 12

    # Construct shared LLM cone + shared QA template across leaves 1 & 2 (absent from leaf 0!)
    # + unique leaf subspaces + unseen QA OOD sharing the EXACT SAME QA template!
    Q_orth, _ = torch.linalg.qr(torch.randn(d, 40, dtype=torch.float64))
    u_cone = Q_orth[:, 0:4]        # global anisotropy cone (shared by all 3 leaves)
    u_qa_hdr = Q_orth[:, 4:8]      # shared QA header (shared by SciQ + PubMedQA + unseen TruthfulQA!)
    u_leaf = {
        RUN_B1_LEAVES[0]: Q_orth[:, 8:14],
        RUN_B1_LEAVES[1]: Q_orth[:, 14:20],
        RUN_B1_LEAVES[2]: Q_orth[:, 20:26],
    }
    u_wt2 = Q_orth[:, 26:32]
    u_tqa = Q_orth[:, 32:38]

    def _sample(n: int, basis: torch.Tensor, *, include_qa_hdr: bool, seed: int) -> List[torch.Tensor]:
        g = torch.Generator().manual_seed(seed)
        out = []
        for _ in range(n):
            scale = 0.5 + 3.0 * float(torch.rand(1, generator=g).item())  # varying norms!
            v = (
                2.5 * (u_cone @ (torch.ones(4, dtype=torch.float64) + 0.15 * torch.randn(4, generator=g, dtype=torch.float64)))
                + (1.8 * (u_qa_hdr @ (torch.ones(4, dtype=torch.float64) + 0.15 * torch.randn(4, generator=g, dtype=torch.float64))) if include_qa_hdr else 0.0)
                + 1.2 * (basis @ torch.randn(basis.shape[1], generator=g, dtype=torch.float64))
                + 0.03 * torch.randn(d, generator=g, dtype=torch.float64)
            )
            # Represent as (T_p=6, d) prefix sequence
            seq = (scale * v).unsqueeze(0).repeat(6, 1) + 0.02 * torch.randn(6, d, generator=g, dtype=torch.float64)
            out.append(seq)
        return out

    tr_prefs = {
        RUN_B1_LEAVES[0]: _sample(n_tr, u_leaf[RUN_B1_LEAVES[0]], include_qa_hdr=False, seed=1),
        RUN_B1_LEAVES[1]: _sample(n_tr, u_leaf[RUN_B1_LEAVES[1]], include_qa_hdr=True, seed=2),
        RUN_B1_LEAVES[2]: _sample(n_tr, u_leaf[RUN_B1_LEAVES[2]], include_qa_hdr=True, seed=3),
    }
    ev_prefs = {
        RUN_B1_LEAVES[0]: _sample(n_ev, u_leaf[RUN_B1_LEAVES[0]], include_qa_hdr=False, seed=11),
        RUN_B1_LEAVES[1]: _sample(n_ev, u_leaf[RUN_B1_LEAVES[1]], include_qa_hdr=True, seed=12),
        RUN_B1_LEAVES[2]: _sample(n_ev, u_leaf[RUN_B1_LEAVES[2]], include_qa_hdr=True, seed=13),
    }
    ood_prefs = {
        "wikitext2": _sample(16, u_wt2, include_qa_hdr=False, seed=21),
        "truthfulqa_same_qa_header": _sample(16, u_tqa, include_qa_hdr=True, seed=22),
    }

    # Note: N=48 >= ceil(1/alpha) at alpha=0.05 gives strictly non-trivial conformal quantile k=47 < 48;
    # shared_rank=12 (<= d/10 at d=128) captures all 8 shared cone+QA modes without random-subspace overlap.
    cert = ConformalOrthogonalResidualCertificate(alpha=0.05, shared_rank=12, leaf_rank=6, prompt_tokens=6)
    fit_info = cert.fit_from_prefix_lists(tr_prefs)
    eval_info = evaluate_router_suite(cert, domain_eval_prefixes=ev_prefs, ood_eval_prefixes=ood_prefs)

    # Verify IsolatedLoRALinear exact 0.0000 identity & 0.00% forgetting
    base_lin = nn.Linear(16, 16, bias=False).double()
    x_probe = torch.randn(2, 8, 16, dtype=torch.float64)
    with torch.no_grad():
        y_stock = base_lin(x_probe).clone()
    iso = IsolatedLoRALinear(base_lin, rank=4, alpha=8.0)
    for lp in RUN_B1_LEAVES:
        iso.register_leaf(lp)
    iso.set_active_leaf(IDENTITY_ROPE_LEAF)
    with torch.no_grad():
        id_drift = float((iso(x_probe) - y_stock).abs().max().item())
    # Train leaf 0, snapshot output, then train leaf 1 and verify 0.0000 drift on leaf 0!
    p0 = iso.set_trainable_leaf(RUN_B1_LEAVES[0])
    opt0 = torch.optim.AdamW(p0, lr=1e-2)
    for _ in range(3):
        opt0.zero_grad()
        iso(x_probe).pow(2).mean().backward()
        opt0.step()
    with torch.no_grad():
        y_l0_before = iso(x_probe).clone()
    p1 = iso.set_trainable_leaf(RUN_B1_LEAVES[1])
    opt1 = torch.optim.AdamW(p1, lr=1e-2)
    for _ in range(3):
        opt1.zero_grad()
        iso(x_probe).pow(2).mean().backward()
        opt1.step()
    iso.set_active_leaf(RUN_B1_LEAVES[0])
    with torch.no_grad():
        l0_forgetting_drift = float((iso(x_probe) - y_l0_before).abs().max().item())

    return {
        "mode": "cpu_smoke",
        "fit_info": fit_info,
        "router_eval": eval_info,
        "lora_identity_drift": id_drift,
        "lora_forgetting_drift": l0_forgetting_drift,
        "stripped_header_example": strip_domain_header("Science Question: Why is the sky blue?\nAnswer:"),
        "all_passed": bool(
            eval_info["domain_top1_acc_pct"] >= 91.0
            and eval_info["ood_fallback"]["wikitext2"]["identity_fallback_pct"] >= 93.75
            and eval_info["ood_fallback"]["truthfulqa_same_qa_header"]["identity_fallback_pct"] >= 93.75
            and id_drift == 0.0
            and l0_forgetting_drift == 0.0
        ),
    }


def run_qwen_seed(
    *,
    model_id: str,
    seed: int,
    work_dir: Path,
    n_steps: int = 36,
    grad_accum: int = 4,
    lora_rank: int = 6,
    prompt_prefix_len: int = 16,
    alpha: float = 0.05,
    shared_rank: int = 16,
    leaf_rank: int = 8,
    n_cal_prefixes: int = 60,
    require_clean_git: bool = True,
) -> Dict[str, Any]:
    """Execute one confirmatory seed of Module B Run B1 on real Qwen2.5-0.5B-Instruct (GPU)."""
    env_info = collect_environment_disclosure(
        repo_root=ROOT,
        require_clean_git=require_clean_git,
        config={"model_id": model_id, "seed": seed, "n_steps": n_steps, "alpha": alpha},
    )
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
    except Exception as exc:
        raise RuntimeError(f"Module B Run B1 requires `transformers` installed ({exc})") from exc

    from gpu_v070_qwen_and_control_suite import _load_part4b_multidomain_datasets

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    torch.manual_seed(seed)
    random.seed(seed)

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    ds = _load_part4b_multidomain_datasets()

    model_ref = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=(amp_dtype if use_amp else torch.float32)
    ).to(dev)
    model_ref.eval()
    n_layers = len(model_ref.model.layers)
    sparse_layers = [i for i in range(n_layers) if (i + 1) % 4 == 0]
    if sparse_layers[-1] != n_layers - 1:
        sparse_layers.append(n_layers - 1)

    @torch.no_grad()
    def _extract_prefix_h(mdl: nn.Module, text: str) -> torch.Tensor:
        ids = tok(text, return_tensors="pt", truncation=True, max_length=prompt_prefix_len).input_ids.to(dev)
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
            out = mdl.model(ids, use_cache=False)
        return out.last_hidden_state[0].float().cpu()

    @torch.no_grad()
    def _eval_qa(mdl: nn.Module, items: List[Tuple[str, str]], route_fn=None) -> Tuple[float, torch.Tensor]:
        mdl.eval()
        ok = 0
        probes: List[torch.Tensor] = []
        for idx, (prompt, ans) in enumerate(items):
            if route_fn is not None:
                route_fn(prompt)
            p_ids = tok(prompt, return_tensors="pt", truncation=True, max_length=256).input_ids.to(dev)
            a_ids = tok(ans, add_special_tokens=False).input_ids
            full_ids = torch.cat((p_ids, torch.tensor([a_ids], device=dev)), dim=1)
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                logits = mdl(full_ids, use_cache=False).logits[0]
            pred_ids = [int(logits[p_ids.shape[1] - 1 + j].argmax().item()) for j in range(len(a_ids))]
            if pred_ids == a_ids:
                ok += 1
            if idx < 4:
                probes.append(logits[p_ids.shape[1] - 1].float().cpu())
        return round(100.0 * ok / max(len(items), 1), 2), torch.stack(probes, dim=0)

    @torch.no_grad()
    def _eval_wt2(mdl: nn.Module, texts: List[str], route_fn=None) -> float:
        mdl.eval()
        tot_nll, tot_tok = 0.0, 0
        for txt in texts:
            if route_fn is not None:
                route_fn(txt)
            ids = tok(txt, return_tensors="pt", truncation=True, max_length=128).input_ids.to(dev)
            if ids.shape[1] < 4:
                continue
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                logits = mdl(ids, use_cache=False).logits[:, :-1, :]
                loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="sum")
            tot_nll += float(loss.item())
            tot_tok += int(ids.shape[1] - 1)
        return round(math.exp(min(tot_nll / max(tot_tok, 1), 20.0)), 3)

    # 1. Stock baseline evaluation
    stock_scores = {lp: _eval_qa(model_ref, ds[lp]["eval"])[0] for lp in RUN_B1_LEAVES}
    stock_wt2 = _eval_wt2(model_ref, ds["neutral_wikitext2"]["eval"])
    stock_tqa, _ = _eval_qa(model_ref, ds["general_truthfulqa30"]["eval"])

    # 2. Fit ConformalOrthogonalResidualCertificate strictly on training prefixes ONLY (ZERO OOD!)
    tr_prefs_std = {lp: [_extract_prefix_h(model_ref, p) for p, _ in ds[lp]["train"][:n_cal_prefixes]] for lp in RUN_B1_LEAVES}
    ev_prefs_std = {lp: [_extract_prefix_h(model_ref, p) for p, _ in ds[lp]["eval"]] for lp in RUN_B1_LEAVES}
    ood_prefs_std = {
        "wikitext2": [_extract_prefix_h(model_ref, txt) for txt in ds["neutral_wikitext2"]["eval"]],
        "truthfulqa30": [_extract_prefix_h(model_ref, p) for p, _ in ds["general_truthfulqa30"]["eval"]],
    }
    cert_std = ConformalOrthogonalResidualCertificate(
        alpha=alpha, shared_rank=shared_rank, leaf_rank=leaf_rank, prompt_tokens=prompt_prefix_len
    )
    fit_std = cert_std.fit_from_prefix_lists(tr_prefs_std)
    router_eval_std = evaluate_router_suite(cert_std, domain_eval_prefixes=ev_prefs_std, ood_eval_prefixes=ood_prefs_std)

    # Hard Stripped-Header OOD diagnostic (identical "Question: " prefix on SciQ, PubMedQA, TruthfulQA!)
    tr_prefs_strip = {
        lp: [_extract_prefix_h(model_ref, strip_domain_header(p)) for p, _ in ds[lp]["train"][:n_cal_prefixes]]
        for lp in RUN_B1_LEAVES
    }
    ev_prefs_strip = {
        lp: [_extract_prefix_h(model_ref, strip_domain_header(p)) for p, _ in ds[lp]["eval"]]
        for lp in RUN_B1_LEAVES
    }
    ood_prefs_strip = {
        "wikitext2": ood_prefs_std["wikitext2"],
        "truthfulqa30_stripped": [
            _extract_prefix_h(model_ref, strip_domain_header(p)) for p, _ in ds["general_truthfulqa30"]["eval"]
        ],
    }
    cert_strip = ConformalOrthogonalResidualCertificate(
        alpha=alpha, shared_rank=shared_rank, leaf_rank=leaf_rank, prompt_tokens=prompt_prefix_len
    )
    fit_strip = cert_strip.fit_from_prefix_lists(tr_prefs_strip)
    router_eval_strip = evaluate_router_suite(
        cert_strip, domain_eval_prefixes=ev_prefs_strip, ood_eval_prefixes=ood_prefs_strip
    )

    # Cache frozen prefix tensors by prompt text for exact causal zero-oracle routing during eval
    ev_cache_std: Dict[str, torch.Tensor] = {}
    for lp in RUN_B1_LEAVES:
        for (p, _), h in zip(ds[lp]["eval"], ev_prefs_std[lp]):
            ev_cache_std[p] = h
    for txt, h in zip(ds["neutral_wikitext2"]["eval"], ood_prefs_std["wikitext2"]):
        ev_cache_std[txt] = h
    for (p, _), h in zip(ds["general_truthfulqa30"]["eval"], ood_prefs_std["truthfulqa30"]):
        ev_cache_std[p] = h

    ref_sd = {k: v.cpu() for k, v in model_ref.state_dict().items()}
    del model_ref
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    def _fresh_base() -> nn.Module:
        m = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=(amp_dtype if use_amp else torch.float32)
        )
        m.load_state_dict(ref_sd)
        return m.to(dev)

    def _train_items(
        mdl: nn.Module,
        items: List[Tuple[str, str]],
        *,
        lr: float,
        train_seed: int,
        steps: Optional[int] = None,
        adapters=None,
    ) -> None:
        opt = torch.optim.AdamW(build_zero_wd_param_groups(mdl, lr=lr, weight_decay=0.01))
        scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
        rng = random.Random(train_seed)
        eff_steps = n_steps if steps is None else int(steps)
        mdl.train()
        for _ in range(eff_steps):
            opt.zero_grad(set_to_none=True)
            for _g in range(grad_accum):
                prompt, ans = items[rng.randrange(len(items))]
                p_ids = tok(prompt, return_tensors="pt", truncation=True, max_length=256).input_ids.to(dev)
                a_ids = tok(ans, add_special_tokens=False).input_ids
                full_ids = torch.cat((p_ids, torch.tensor([a_ids], device=dev)), dim=1)
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                    logits = mdl(full_ids, use_cache=False).logits
                    s0 = p_ids.shape[1] - 1
                    loss = F.cross_entropy(
                        logits[0, s0 : s0 + len(a_ids), :].float(),
                        torch.tensor(a_ids, dtype=torch.long, device=dev),
                    )
                    if adapters:
                        curvs = [a.last_curv for a in adapters if a.last_curv is not None]
                        if curvs:
                            loss = loss + 0.01 * (sum(curvs) / float(len(curvs)))
                    loss = loss / float(grad_accum)
                scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in mdl.parameters() if p.requires_grad], 1.0)
            scaler.step(opt)
            scaler.update()

    # 3. Arm: Sequential Shared Q+V LoRA (r=6)
    m_seq = _fresh_base()
    h_seq = attach_isolated_qv_lora_bank(m_seq, layer_indices=sparse_layers, leaf_paths=["shared"], rank=lora_rank, alpha=2 * lora_rank)
    h_seq.set_trainable_leaf("shared")
    seq_pre_forget: Dict[str, float] = {}
    for li_idx, lp in enumerate(RUN_B1_LEAVES):
        _train_items(m_seq, ds[lp]["train"], lr=2e-4, train_seed=seed * 10 + li_idx)
        seq_pre_forget[lp] = _eval_qa(m_seq, ds[lp]["eval"])[0]
    seq_final = {lp: _eval_qa(m_seq, ds[lp]["eval"])[0] for lp in RUN_B1_LEAVES}
    seq_wt2 = _eval_wt2(m_seq, ds["neutral_wikitext2"]["eval"])
    seq_tqa, _ = _eval_qa(m_seq, ds["general_truthfulqa30"]["eval"])
    del m_seq
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 4. Arm: Pooled Shared Q+V LoRA (r=3*lora_rank, equal total steps = 3 * n_steps for fair compute parity!)
    m_pool = _fresh_base()
    h_pool = attach_isolated_qv_lora_bank(
        m_pool, layer_indices=sparse_layers, leaf_paths=["shared"], rank=3 * lora_rank, alpha=6 * lora_rank
    )
    h_pool.set_trainable_leaf("shared")
    pooled_tr = [it for lp in RUN_B1_LEAVES for it in ds[lp]["train"]]
    _train_items(m_pool, pooled_tr, lr=2e-4, train_seed=seed * 10 + 99, steps=len(RUN_B1_LEAVES) * n_steps)
    pool_final = {lp: _eval_qa(m_pool, ds[lp]["eval"])[0] for lp in RUN_B1_LEAVES}
    pool_wt2 = _eval_wt2(m_pool, ds["neutral_wikitext2"]["eval"])
    pool_tqa, _ = _eval_qa(m_pool, ds["general_truthfulqa30"]["eval"])
    del m_pool
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 5. Arm: Isolated Q+V LoRA Bank + ConformalOrthogonalResidualCertificate
    m_iso_lora = _fresh_base()
    h_iso_lora = attach_isolated_qv_lora_bank(
        m_iso_lora, layer_indices=sparse_layers, leaf_paths=RUN_B1_LEAVES, rank=lora_rank, alpha=2 * lora_rank
    )
    lora_probes_before: Dict[str, torch.Tensor] = {}
    for li_idx, lp in enumerate(RUN_B1_LEAVES):
        h_iso_lora.set_trainable_leaf(lp)
        _train_items(m_iso_lora, ds[lp]["train"], lr=2e-4, train_seed=seed * 10 + li_idx)
        _, lora_probes_before[lp] = _eval_qa(m_iso_lora, ds[lp]["eval"])
    lora_max_forget_drift = 0.0
    for lp in RUN_B1_LEAVES[:-1]:
        h_iso_lora.set_active_leaf(lp)
        _, probe_after = _eval_qa(m_iso_lora, ds[lp]["eval"])
        lora_max_forget_drift = max(lora_max_forget_drift, float((probe_after - lora_probes_before[lp]).abs().max().item()))

    def _route_iso_lora(text: str) -> None:
        dec = cert_std.route_single(ev_cache_std[text])
        h_iso_lora.set_active_leaf(dec.leaf_path)

    iso_lora_final = {lp: _eval_qa(m_iso_lora, ds[lp]["eval"], route_fn=_route_iso_lora)[0] for lp in RUN_B1_LEAVES}
    iso_lora_wt2 = _eval_wt2(m_iso_lora, ds["neutral_wikitext2"]["eval"], route_fn=_route_iso_lora)
    iso_lora_tqa, _ = _eval_qa(m_iso_lora, ds["general_truthfulqa30"]["eval"], route_fn=_route_iso_lora)
    del m_iso_lora
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 6. Arm: Isolated Gated Exp-Spin(4) Leaf Bank (static, NO LQR-OBLTR!) + same router
    m_s4 = _fresh_base()
    h_s4 = attach_spin4_subdomain_tree(
        m_s4,
        leaf_paths=(),
        layers=sparse_layers,
        dynamics_mode="static",
        transport_mode="group_scan",
        map_type="exp",
        bivector_rank=16,
        spin4_block_fraction=0.5,
        recompute_backward=True,
    )
    for lp in RUN_B1_LEAVES:
        h_s4.register_leaf(lp, dynamics_mode="static", boundary_gate=True, boundary_gate_bias=2.0)
    s4_probes_before: Dict[str, torch.Tensor] = {}
    for li_idx, lp in enumerate(RUN_B1_LEAVES):
        h_s4.set_trainable_leaf(lp)
        _train_items(m_s4, ds[lp]["train"], lr=1.5e-3, train_seed=seed * 10 + li_idx, adapters=h_s4.adapters)
        _, s4_probes_before[lp] = _eval_qa(m_s4, ds[lp]["eval"])
    s4_max_forget_drift = 0.0
    for lp in RUN_B1_LEAVES[:-1]:
        h_s4.set_active_leaf(lp)
        _, probe_after = _eval_qa(m_s4, ds[lp]["eval"])
        s4_max_forget_drift = max(s4_max_forget_drift, float((probe_after - s4_probes_before[lp]).abs().max().item()))

    def _route_s4(text: str) -> None:
        dec = cert_std.route_single(ev_cache_std[text])
        h_s4.set_active_leaf(dec.leaf_path)

    s4_final = {lp: _eval_qa(m_s4, ds[lp]["eval"], route_fn=_route_s4)[0] for lp in RUN_B1_LEAVES}
    s4_wt2 = _eval_wt2(m_s4, ds["neutral_wikitext2"]["eval"], route_fn=_route_s4)
    s4_tqa, _ = _eval_qa(m_s4, ds["general_truthfulqa30"]["eval"], route_fn=_route_s4)
    del m_s4
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    payload = {
        "benchmark": "Module B Run B1 — Conformal Orthogonal-Residual OOD Router & Isolated Adapter Bank",
        "model_id": model_id,
        "seed": seed,
        "environment": env_info,
        "router_standard": {"fit": fit_std, "eval": router_eval_std},
        "router_stripped_header": {"fit": fit_strip, "eval": router_eval_strip},
        "arms": {
            "stock": {"domains": stock_scores, "wt2_ppl": stock_wt2, "truthfulqa30_acc": stock_tqa},
            "seq_lora": {
                "domains_pre_forget": seq_pre_forget,
                "domains_final": seq_final,
                "forgetting_pp": {lp: round(seq_final[lp] - seq_pre_forget[lp], 2) for lp in RUN_B1_LEAVES[:-1]},
                "wt2_ppl": seq_wt2,
                "truthfulqa30_acc": seq_tqa,
            },
            "pooled_lora": {"domains_final": pool_final, "wt2_ppl": pool_wt2, "truthfulqa30_acc": pool_tqa},
            "isolated_lora_bank": {
                "domains_final": iso_lora_final,
                "max_forgetting_logit_drift": lora_max_forget_drift,
                "wt2_ppl": iso_lora_wt2,
                "truthfulqa30_acc": iso_lora_tqa,
            },
            "isolated_expspin4_bank": {
                "domains_final": s4_final,
                "max_forgetting_logit_drift": s4_max_forget_drift,
                "wt2_ppl": s4_wt2,
                "truthfulqa30_acc": s4_tqa,
            },
        },
    }
    work_dir.mkdir(parents=True, exist_ok=True)
    out_p = work_dir / f"run_b1_seed_s{seed}.json"
    out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Run B1 s={seed}] StdRouter Top1={router_eval_std['domain_top1_acc_pct']}% | "
        f"WT2_FB={router_eval_std['ood_fallback']['wikitext2']['identity_fallback_pct']}% | "
        f"TQA_FB={router_eval_std['ood_fallback']['truthfulqa30']['identity_fallback_pct']}% | "
        f"Stripped TQA_FB={router_eval_strip['ood_fallback']['truthfulqa30_stripped']['identity_fallback_pct']}%",
        flush=True,
    )
    return payload


def aggregate_run_b1(work_dir: Path, out_path: Path) -> Dict[str, Any]:
    """Aggregate all completed Run B1 seed JSONs with exact 95% CIs and paired seed tests."""
    seeds_data = []
    for s in RUN_B1_SEEDS:
        p = work_dir / f"run_b1_seed_s{s}.json"
        if p.exists():
            seeds_data.append(json.loads(p.read_text(encoding="utf-8")))
    if not seeds_data:
        raise SystemExit(f"No Run B1 seed JSONs found in {work_dir}")

    std_tqa_fb = [d["router_standard"]["eval"]["ood_fallback"]["truthfulqa30"]["identity_fallback_pct"] for d in seeds_data]
    std_wt2_fb = [d["router_standard"]["eval"]["ood_fallback"]["wikitext2"]["identity_fallback_pct"] for d in seeds_data]
    strip_tqa_fb = [d["router_stripped_header"]["eval"]["ood_fallback"]["truthfulqa30_stripped"]["identity_fallback_pct"] for d in seeds_data]
    std_dom_acc = [d["router_standard"]["eval"]["domain_top1_acc_pct"] for d in seeds_data]

    arm_summaries: Dict[str, Any] = {}
    for arm in ("stock", "seq_lora", "pooled_lora", "isolated_lora_bank", "isolated_expspin4_bank"):
        dom_key = "domains" if arm == "stock" else "domains_final"
        arm_summaries[arm] = {
            "domains": {
                lp: seed_summary_with_ci([d["arms"][arm][dom_key][lp] for d in seeds_data])
                for lp in RUN_B1_LEAVES
            },
            "wt2_ppl": seed_summary_with_ci([d["arms"][arm]["wt2_ppl"] for d in seeds_data]),
            "truthfulqa30_acc": seed_summary_with_ci([d["arms"][arm]["truthfulqa30_acc"] for d in seeds_data]),
        }

    paired_s4_vs_lora = {
        lp: paired_seed_test(
            [d["arms"]["isolated_expspin4_bank"]["domains_final"][lp] for d in seeds_data],
            [d["arms"]["isolated_lora_bank"]["domains_final"][lp] for d in seeds_data],
        )
        for lp in RUN_B1_LEAVES
    }

    summary = {
        "benchmark": "Module B Run B1 Aggregated Summary",
        "n_seeds": len(seeds_data),
        "router_standard_summary": {
            "domain_top1_acc_pct": seed_summary_with_ci(std_dom_acc),
            "wikitext2_fallback_pct": seed_summary_with_ci(std_wt2_fb),
            "truthfulqa30_fallback_pct": seed_summary_with_ci(std_tqa_fb),
        },
        "router_stripped_header_summary": {
            "truthfulqa30_stripped_fallback_pct": seed_summary_with_ci(strip_tqa_fb),
        },
        "arms": arm_summaries,
        "paired_expspin4_vs_isolated_lora": paired_s4_vs_lora,
        "gate_g2_standard_ood_pass": bool(
            (sum(std_wt2_fb) / len(std_wt2_fb)) >= 90.0
            and (sum(std_tqa_fb) / len(std_tqa_fb)) >= 90.0
            and (sum(std_dom_acc) / len(std_dom_acc)) >= 95.0
        ),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Module B Run B1 Conformal OOD Router & Adapter Bank")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stage", type=str, default="", choices=["", "run-seed", "aggregate"])
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--work-dir", type=str, default="docs_local/run_b1_runs")
    ap.add_argument("--out", type=str, default="docs_local/module_b_run_b1_summary.json")
    ap.add_argument("--confirm-owner-approval", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        res = run_cpu_smoke()
        print(json.dumps(res, indent=2))
        return 0 if res["all_passed"] else 1

    if args.stage == "run-seed":
        if not args.confirm_owner_approval:
            raise SystemExit("Confirmatory GPU execution requires --confirm-owner-approval.")
        run_qwen_seed(model_id=args.model_id, seed=args.seed, work_dir=Path(args.work_dir))
        return 0

    if args.stage == "aggregate":
        res = aggregate_run_b1(Path(args.work_dir), Path(args.out))
        print(json.dumps(res, indent=2))
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
