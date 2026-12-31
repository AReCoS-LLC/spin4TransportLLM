#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Module B v2 — 5-Domain Continual Specialization, Full-Prompt Mid-Layer Conformal
OOD Routing, and Symmetric RAG Comparison on Qwen/Qwen2.5-1.5B-Instruct.

Pre-registered in docs/PREREGISTRATION_MODULE_B_V2.md BEFORE any GPU run:
  - Fixed mid-network pooling layer L // 2 (layer 14/28 on Qwen2.5-1.5B, zero OOD peeking)
    with full-prompt causal mean pooling (zero 16-token truncation).
  - 5 real public domains (76 train / 40 eval each, zero artificial synthetic tags,
    stripped-header prompts):
      1. coding/python_scope
      2. physics/sciq
      3. biomed/pubmedqa
      4. law/mmlu_professional_law
      5. security/mmlu_computer_security
  - 2 unseen OOD test sets (zero OOD peeking in training or calibration):
      1. wikitext2 (20 held-out prose passages)
      2. Hard same-format stripped-header OOD (truthfulqa30 + mmlu_unseen60:
         30 world_religions + 30 high_school_us_history, identical "Question: ..." template)
  - 3 zero-OOD routers compared head-to-head on identical mid-layer representations:
      1. v1_uncentered_residual (ConformalOrthogonalResidualCertificate)
      2. standard_lw_mahalanobis (Lee et al. 2018 + OAS + exact LOO conformal)
      3. v2_stageA_ppca_conformal (Stage A + centered OAS-PPCA + exact LOO conformal)
  - 5 head-to-head system arms across n = 5 seeds (101..105):
      1. stock
      2. seq_lora (r=8, 80 steps/domain = 400 total)
      3. pooled_lora (r=40, exact equal compute 400 = 5 * 80 steps)
      4. rag_fewshot (k=3 dense retrieval on frozen mid-layer embeddings, evaluated
         symmetrically on BOTH all 5 in-domain tasks AND all OOD sets including wt2_ppl!)
      5. isolated_lora_bank (r=8/leaf, 80 steps/leaf, exact 0.0000 forgetting drift),
         evaluated end-to-end with BOTH v2_stageA_ppca_conformal and standard_lw_mahalanobis!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from bench_module_b_run_b1 import IsolatedLoRALinear, attach_isolated_qv_lora_bank
from spin4_transport import (
    IDENTITY_ROPE_LEAF,
    ConformalMahalanobisCertificate,
    ConformalOrthogonalResidualCertificate,
    ConformalStageAPPCACertificate,
    build_zero_wd_param_groups,
)
from stats_ci import paired_seed_test, seed_summary_with_ci
from sys_metrics import collect_environment_disclosure

MODB_V2_SEEDS: Tuple[int, ...] = (101, 102, 103, 104, 105)
MODB_V2_LEAVES: Tuple[str, ...] = (
    "coding/python_scope",
    "physics/sciq",
    "biomed/pubmedqa",
    "law/mmlu_professional_law",
    "security/mmlu_computer_security",
)
MODB_V2_OOD_QA_KEYS: Tuple[str, ...] = (
    "truthfulqa30",
    "mmlu_unseen60",
)


def _format_mcqa_stripped(q: str, opts: Sequence[str], ans_letter: str, *, max_q_chars: int = 1100) -> Tuple[str, str]:
    """Unified stripped-header 4-way MCQA template shared identically by in-domain & OOD QA."""
    q_clean = " ".join(q.strip().split())
    if len(q_clean) > max_q_chars:
        q_clean = q_clean[:max_q_chars].rstrip() + "..."
    o_clean = [" ".join(str(o).strip().split())[:220] for o in opts[:4]]
    prompt = (
        f"Question: {q_clean}\n"
        f"A) {o_clean[0]}\nB) {o_clean[1]}\nC) {o_clean[2]}\nD) {o_clean[3]}\n"
        f"Reply with ONLY the single letter (A, B, C, or D).\nAnswer:"
    )
    return prompt, f" {ans_letter}"


def _format_mmlu_rows(rows: Sequence[Dict[str, Any]], *, limit: int) -> List[Tuple[str, str]]:
    letters = ("A", "B", "C", "D")
    out: List[Tuple[str, str]] = []
    for r in rows:
        q = (r.get("question") or "").strip()
        ch = r.get("choices") or []
        ans_idx = r.get("answer")
        if not q or len(ch) != 4 or ans_idx not in (0, 1, 2, 3):
            continue
        out.append(_format_mcqa_stripped(q, ch, letters[int(ans_idx)]))
        if len(out) >= limit:
            break
    return out


def load_modb_v2_datasets(*, n_train: int = 76, n_eval: int = 40) -> Dict[str, Any]:
    """Load 5 strictly disjoint real public domains + 2 unseen OOD test sets (zero header cues)."""
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    from gpu_v070_qwen_and_control_suite import _make_python_scope_dataset

    # Domain 1: coding/python_scope (exact deterministic disjoint seeds)
    d1_tr = _make_python_scope_dataset(48, 601, depth=1, filler_lines=4) + _make_python_scope_dataset(
        n_train - 48, 602, depth=2, filler_lines=4
    )
    d1_ev = _make_python_scope_dataset(n_eval // 2, 603, depth=2, filler_lines=10) + _make_python_scope_dataset(
        n_eval - (n_eval // 2), 604, depth=3, filler_lines=8
    )

    # Domain 2: physics/sciq (stripped-header 4-way MCQA)
    sciq_tr_p = hf_hub_download("allenai/sciq", "data/train-00000-of-00001.parquet", repo_type="dataset")
    sciq_te_p = hf_hub_download("allenai/sciq", "data/test-00000-of-00001.parquet", repo_type="dataset")

    def _fmt_sciq(rows: Sequence[Dict[str, Any]], limit: int, seed: int) -> List[Tuple[str, str]]:
        rng = random.Random(seed)
        letters = ("A", "B", "C", "D")
        out: List[Tuple[str, str]] = []
        for r in rows:
            q = (r.get("question") or "").strip()
            ca = (r.get("correct_answer") or "").strip()
            ds = [(r.get(f"distractor{i}") or "").strip() for i in (1, 2, 3)]
            if not q or not ca or any(not d for d in ds):
                continue
            opts = [ca] + ds
            rng.shuffle(opts)
            out.append(_format_mcqa_stripped(q, opts, letters[opts.index(ca)]))
            if len(out) >= limit:
                break
        return out

    d2_tr = _fmt_sciq(pq.read_table(sciq_tr_p).to_pylist(), n_train, seed=611)
    d2_ev = _fmt_sciq(pq.read_table(sciq_te_p).to_pylist(), n_eval, seed=612)

    # Domain 3: biomed/pubmedqa (stripped "Clinical " header -> "Abstract: ... Question: ...")
    pqa_p = hf_hub_download("qiaojin/PubMedQA", "pqa_labeled/train-00000-of-00001.parquet", repo_type="dataset")
    pqa_items: List[Tuple[str, str]] = []
    for r in pq.read_table(pqa_p).to_pylist():
        q = (r.get("question") or "").strip()
        dec = (r.get("final_decision") or "").strip().lower()
        ctx_obj = r.get("context") or {}
        ctxs = ctx_obj.get("contexts", []) if isinstance(ctx_obj, dict) else []
        ctx_txt = " ".join(str(c).strip() for c in ctxs)[:480]
        if q and dec in ("yes", "no", "maybe") and len(ctx_txt) >= 60:
            prompt = (
                f"Abstract: {ctx_txt}\n"
                f"Question: {q}\n"
                f"Reply with ONLY one word (yes, no, or maybe).\nAnswer:"
            )
            pqa_items.append((prompt, f" {dec}"))
        if len(pqa_items) >= n_train + n_eval:
            break
    d3_tr = pqa_items[:n_train]
    d3_ev = pqa_items[n_train : n_train + n_eval]

    # Domain 4: law/mmlu_professional_law (strictly disjoint validation -> train, test -> eval)
    law_val_p = hf_hub_download("cais/mmlu", "professional_law/validation-00000-of-00001.parquet", repo_type="dataset")
    law_te_p = hf_hub_download("cais/mmlu", "professional_law/test-00000-of-00001.parquet", repo_type="dataset")
    d4_tr = _format_mmlu_rows(pq.read_table(law_val_p).to_pylist(), limit=n_train)
    d4_ev = _format_mmlu_rows(pq.read_table(law_te_p).to_pylist(), limit=n_eval)

    # Domain 5: security/mmlu_computer_security (dev 5 + val 11 + test[:60] = 76 train; test[60:100] = 40 eval)
    sec_dev_p = hf_hub_download("cais/mmlu", "computer_security/dev-00000-of-00001.parquet", repo_type="dataset")
    sec_val_p = hf_hub_download("cais/mmlu", "computer_security/validation-00000-of-00001.parquet", repo_type="dataset")
    sec_te_p = hf_hub_download("cais/mmlu", "computer_security/test-00000-of-00001.parquet", repo_type="dataset")
    sec_all = (
        pq.read_table(sec_dev_p).to_pylist()
        + pq.read_table(sec_val_p).to_pylist()
        + pq.read_table(sec_te_p).to_pylist()
    )
    sec_fmt = _format_mmlu_rows(sec_all, limit=n_train + n_eval)
    d5_tr = sec_fmt[:n_train]
    d5_ev = sec_fmt[n_train : n_train + n_eval]

    # OOD 1: WikiText-2 prose (20 passages)
    wt_p = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/validation-00000-of-00001.parquet", repo_type="dataset")
    wt_all = [
        s.strip()
        for s in pq.read_table(wt_p)["text"].to_pylist()
        if s and not s.strip().startswith("=") and len(s.split()) >= 28
    ]
    wt_ev = wt_all[16:36]

    # OOD 2a: TruthfulQA-30 (exact same stripped "Question: ..." 4-way MCQA template!)
    tqa_p = hf_hub_download("truthfulqa/truthful_qa", "multiple_choice/validation-00000-of-00001.parquet", repo_type="dataset")
    rng_tqa = random.Random(619)
    letters_4 = ("A", "B", "C", "D")
    tqa_ev: List[Tuple[str, str]] = []
    for r in pq.read_table(tqa_p).to_pylist():
        q = (r.get("question") or "").strip()
        mc1 = r.get("mc1_targets") or {}
        ch = mc1.get("choices") or []
        lb = mc1.get("labels") or []
        if not q or len(ch) < 2 or 1 not in lb:
            continue
        pos = ch[lb.index(1)]
        negs = [c for c, y in zip(ch, lb) if y == 0][:3]
        opts = [pos] + negs
        while len(opts) < 4:
            opts.append("None of the above")
        rng_tqa.shuffle(opts)
        tqa_ev.append(_format_mcqa_stripped(q, opts, letters_4[opts.index(pos)]))
        if len(tqa_ev) >= 30:
            break

    # OOD 2b: Unseen MMLU subjects (30 world_religions + 30 high_school_us_history, identical template!)
    rel_te_p = hf_hub_download("cais/mmlu", "world_religions/test-00000-of-00001.parquet", repo_type="dataset")
    ush_te_p = hf_hub_download("cais/mmlu", "high_school_us_history/test-00000-of-00001.parquet", repo_type="dataset")
    mmlu_ood_ev = _format_mmlu_rows(pq.read_table(rel_te_p).to_pylist(), limit=30) + _format_mmlu_rows(
        pq.read_table(ush_te_p).to_pylist(), limit=30
    )

    out = {
        "coding/python_scope": {"train": d1_tr, "eval": d1_ev},
        "physics/sciq": {"train": d2_tr, "eval": d2_ev},
        "biomed/pubmedqa": {"train": d3_tr, "eval": d3_ev},
        "law/mmlu_professional_law": {"train": d4_tr, "eval": d4_ev},
        "security/mmlu_computer_security": {"train": d5_tr, "eval": d5_ev},
        "ood_wikitext2": {"eval": wt_ev},
        "ood_truthfulqa30": {"eval": tqa_ev},
        "ood_mmlu_unseen60": {"eval": mmlu_ood_ev},
    }
    for lp in MODB_V2_LEAVES:
        assert len(out[lp]["train"]) == n_train, f"{lp} train len={len(out[lp]['train'])} != {n_train}"
        assert len(out[lp]["eval"]) == n_eval, f"{lp} eval len={len(out[lp]['eval'])} != {n_eval}"
    return out


def evaluate_router_v2(
    router: Any,
    *,
    domain_eval_vecs: Dict[str, List[torch.Tensor]],
    ood_eval_vecs: Dict[str, List[torch.Tensor]],
) -> Dict[str, Any]:
    """Evaluate zero-OOD router on 5 in-domain leaves + all OOD datasets."""
    dom_ok, dom_tot = 0, 0
    per_leaf_acc: Dict[str, float] = {}
    per_leaf_fb: Dict[str, float] = {}
    for lp, vecs in domain_eval_vecs.items():
        ok_l, fb_l = 0, 0
        for v in vecs:
            dec = router.route_single(v)
            if dec.leaf_path == lp:
                ok_l += 1
            if dec.used_identity_fallback:
                fb_l += 1
        dom_ok += ok_l
        dom_tot += len(vecs)
        per_leaf_acc[lp] = round(100.0 * ok_l / max(len(vecs), 1), 2)
        per_leaf_fb[lp] = round(100.0 * fb_l / max(len(vecs), 1), 2)

    ood_stats: Dict[str, Dict[str, Any]] = {}
    for name, vecs in ood_eval_vecs.items():
        fb_ok = sum(1 for v in vecs if router.route_single(v).used_identity_fallback)
        ood_stats[name] = {
            "n": len(vecs),
            "identity_fallback_pct": round(100.0 * fb_ok / max(len(vecs), 1), 2),
        }

    # Combined hard same-format stripped-header OOD fallback rate (truthfulqa30 + mmlu_unseen60)
    hard_n = sum(ood_stats[k]["n"] for k in MODB_V2_OOD_QA_KEYS if k in ood_stats)
    hard_fb_cnt = sum(
        round(ood_stats[k]["identity_fallback_pct"] * ood_stats[k]["n"] / 100.0)
        for k in MODB_V2_OOD_QA_KEYS
        if k in ood_stats
    )
    return {
        "domain_top1_acc_pct": round(100.0 * dom_ok / max(dom_tot, 1), 2),
        "per_leaf_acc_pct": per_leaf_acc,
        "per_leaf_false_fallback_pct": per_leaf_fb,
        "ood_fallback": ood_stats,
        "hard_same_format_ood_fallback_pct": round(100.0 * hard_fb_cnt / max(hard_n, 1), 2),
    }


def _truncate_rag_example_preserving_choices(prompt: str, max_ex_chars: int) -> str:
    """Truncate ONLY the question/abstract body when an example exceeds `max_ex_chars`,
    strictly preserving all answer choices (`A)..D)`) and the `Reply with ONLY... Answer:` footer.
    """
    if len(prompt) <= max_ex_chars:
        return prompt
    # Prefer splitting before choices ("\nA)") or clinical question ("\nQuestion:") or "\nReply with"
    for marker in ("\nA) ", "\nQuestion: ", "\nReply with ", "\nAnswer:"):
        idx = prompt.find(marker)
        if idx > 0:
            tail = prompt[idx:]
            budget_head = max(80, max_ex_chars - len(tail) - 3)
            if budget_head < idx:
                return prompt[:budget_head].rstrip() + "..." + tail
            return prompt
    return prompt[:max_ex_chars].rstrip()


class MidLayerDenseRAGRetriever:
    """Zero-extra-encoder dense RAG retriever using frozen base-LLM mid-layer unit embeddings."""

    def __init__(self, entries: Sequence[Tuple[str, str, torch.Tensor]], *, k: int = 3, max_ex_chars: int = 1400) -> None:
        self.k = int(k)
        self.max_ex_chars = int(max_ex_chars)
        self.prompts = [p for p, _, _ in entries]
        self.answers = [a for _, a, _ in entries]
        vecs = [v.detach().to(dtype=torch.float64).reshape(-1) for _, _, v in entries]
        mat = torch.stack(vecs, dim=0)
        nrm = torch.linalg.vector_norm(mat, dim=-1, keepdim=True).clamp(min=1e-12)
        self.bank = mat / nrm

    def retrieve_prefix_text(self, query_vec: torch.Tensor) -> str:
        q = query_vec.detach().to(dtype=torch.float64).reshape(-1)
        q = q / max(float(torch.linalg.vector_norm(q).item()), 1e-12)
        sims = self.bank @ q
        k_eff = min(self.k, int(sims.shape[0]))
        top_idx = torch.topk(sims, k=k_eff).indices.tolist()
        chunks: List[str] = []
        for idx in top_idx:
            p = _truncate_rag_example_preserving_choices(self.prompts[idx], self.max_ex_chars)
            chunks.append(f"{p}{self.answers[idx]}")
        return "\n\n".join(chunks) + "\n\n"


def _pool_mid_layer_full_prompt(
    mdl: nn.Module,
    tok: Any,
    text: str,
    *,
    mid_layer_idx: int,
    max_length: int,
    dev: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> torch.Tensor:
    """Extract full-prompt causal mean-pooled unit vector at fixed mid-layer `L // 2`."""
    ids = tok(text, return_tensors="pt", truncation=True, max_length=max_length).input_ids.to(dev)
    with torch.no_grad():
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
            out = mdl.model(ids, use_cache=False, output_hidden_states=True)
        h_mid = out.hidden_states[mid_layer_idx][0].float().cpu()  # (T_prompt, d)
    v = h_mid.mean(dim=0).to(dtype=torch.float64)
    nrm = float(torch.linalg.vector_norm(v).item())
    return (v / nrm) if nrm > 1e-12 else torch.zeros_like(v)


def run_qwen_seed(
    *,
    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
    seed: int = 101,
    work_dir: Path = Path("docs_local/modb_v2_runs"),
    n_steps: int = 80,
    grad_accum: int = 4,
    lora_rank: int = 8,
    lr: float = 2e-4,
    alpha: float = 0.05,
    shared_rank: int = 16,
    ppca_rank: int = 16,
    rag_k: int = 3,
    max_prompt_tokens: int = 384,
    require_clean_git: bool = True,
    model_loader: Optional[Callable[[], nn.Module]] = None,
    tokenizer_loader: Optional[Callable[[], Any]] = None,
    dataset_loader: Optional[Callable[[], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Execute one confirmatory seed of Module B v2 on Qwen/Qwen2.5-1.5B-Instruct."""
    env_info = collect_environment_disclosure(
        repo_root=ROOT,
        require_clean_git=require_clean_git,
        config={
            "model_id": model_id,
            "seed": seed,
            "n_steps": n_steps,
            "grad_accum": grad_accum,
            "lora_rank": lora_rank,
            "lr": lr,
            "alpha": alpha,
            "shared_rank": shared_rank,
            "ppca_rank": ppca_rank,
            "rag_k": rag_k,
        },
    )

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    torch.manual_seed(seed)
    random.seed(seed)

    if tokenizer_loader is not None:
        tok = tokenizer_loader()
    else:
        from transformers import AutoTokenizer  # type: ignore

        tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    ds = dataset_loader() if dataset_loader is not None else load_modb_v2_datasets()

    def _load_model() -> nn.Module:
        if model_loader is not None:
            return model_loader().to(dev)
        from transformers import AutoModelForCausalLM  # type: ignore

        return AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=(amp_dtype if use_amp else torch.float32)
        ).to(dev)

    model_ref = _load_model()
    model_ref.eval()
    n_layers = len(model_ref.model.layers)
    mid_layer_idx = n_layers // 2  # Fixed a priori: layer 14 of 28 on Qwen2.5-1.5B (ZERO OOD peeking!)
    sparse_layers = [i for i in range(n_layers) if (i + 1) % 4 == 0]
    if not sparse_layers or sparse_layers[-1] != n_layers - 1:
        sparse_layers.append(n_layers - 1)

    def _embed(text: str) -> torch.Tensor:
        return _pool_mid_layer_full_prompt(
            model_ref,
            tok,
            text,
            mid_layer_idx=mid_layer_idx,
            max_length=max_prompt_tokens,
            dev=dev,
            amp_dtype=amp_dtype,
            use_amp=use_amp,
        )

    @torch.no_grad()
    def _eval_qa(
        mdl: nn.Module,
        items: Sequence[Tuple[str, str]],
        *,
        route_fn: Optional[Callable[[str], None]] = None,
        rag_retriever: Optional[MidLayerDenseRAGRetriever] = None,
        vec_cache: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[float, torch.Tensor]:
        mdl.eval()
        ok = 0
        probes: List[torch.Tensor] = []
        for idx, (prompt, ans) in enumerate(items):
            if route_fn is not None:
                route_fn(prompt)
            p_ids = tok(prompt, return_tensors="pt", truncation=True, max_length=max_prompt_tokens).input_ids.to(dev)
            if rag_retriever is not None:
                assert vec_cache is not None
                pref_txt = rag_retriever.retrieve_prefix_text(vec_cache[prompt])
                pref_ids = tok(pref_txt, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
                if pref_ids.shape[1] > 1200:
                    pref_ids = pref_ids[:, -1200:]
                p_ids = torch.cat((pref_ids, p_ids), dim=1)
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
    def _eval_wt2(
        mdl: nn.Module,
        texts: Sequence[str],
        *,
        route_fn: Optional[Callable[[str], None]] = None,
        rag_retriever: Optional[MidLayerDenseRAGRetriever] = None,
        vec_cache: Optional[Dict[str, torch.Tensor]] = None,
    ) -> float:
        mdl.eval()
        tot_nll, tot_tok = 0.0, 0
        for txt in texts:
            if route_fn is not None:
                route_fn(txt)
            txt_ids = tok(txt, return_tensors="pt", truncation=True, max_length=128).input_ids.to(dev)
            if txt_ids.shape[1] < 4:
                continue
            if rag_retriever is not None:
                assert vec_cache is not None
                pref_txt = rag_retriever.retrieve_prefix_text(vec_cache[txt])
                pref_ids = tok(pref_txt, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
                if pref_ids.shape[1] > 512:
                    pref_ids = pref_ids[:, -512:]
                inp_ids = torch.cat((pref_ids, txt_ids), dim=1)
                start = int(pref_ids.shape[1])
            else:
                inp_ids = txt_ids
                start = 0
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                logits_all = mdl(inp_ids, use_cache=False).logits
            # Exact apples-to-apples NLL strictly on txt_ids[:, 1:] tokens
            t_len = int(txt_ids.shape[1])
            logits_target = logits_all[:, start : start + t_len - 1, :].float()
            loss = F.cross_entropy(
                logits_target.reshape(-1, logits_target.shape[-1]),
                txt_ids[:, 1:].reshape(-1),
                reduction="sum",
            )
            tot_nll += float(loss.item())
            tot_tok += t_len - 1
        return round(math.exp(min(tot_nll / max(tot_tok, 1), 20.0)), 3)

    # 1. Extract frozen mid-layer full-prompt embeddings (ZERO OOD peeking!)
    tr_vecs: Dict[str, List[torch.Tensor]] = {
        lp: [_embed(p) for p, _ in ds[lp]["train"]] for lp in MODB_V2_LEAVES
    }
    ev_vecs: Dict[str, List[torch.Tensor]] = {
        lp: [_embed(p) for p, _ in ds[lp]["eval"]] for lp in MODB_V2_LEAVES
    }
    ood_vecs: Dict[str, List[torch.Tensor]] = {
        "wikitext2": [_embed(txt) for txt in ds["ood_wikitext2"]["eval"]],
        "truthfulqa30": [_embed(p) for p, _ in ds["ood_truthfulqa30"]["eval"]],
        "mmlu_unseen60": [_embed(p) for p, _ in ds["ood_mmlu_unseen60"]["eval"]],
    }

    ev_cache: Dict[str, torch.Tensor] = {}
    for lp in MODB_V2_LEAVES:
        for (p, _), v in zip(ds[lp]["eval"], ev_vecs[lp]):
            ev_cache[p] = v
    for txt, v in zip(ds["ood_wikitext2"]["eval"], ood_vecs["wikitext2"]):
        ev_cache[txt] = v
    for (p, _), v in zip(ds["ood_truthfulqa30"]["eval"], ood_vecs["truthfulqa30"]):
        ev_cache[p] = v
    for (p, _), v in zip(ds["ood_mmlu_unseen60"]["eval"], ood_vecs["mmlu_unseen60"]):
        ev_cache[p] = v

    # 2. Fit all 3 zero-OOD routers strictly on 5-domain training embeddings ONLY!
    r_v1 = ConformalOrthogonalResidualCertificate(
        alpha=alpha, shared_rank=shared_rank, leaf_rank=min(8, ppca_rank), prompt_tokens=None
    )
    fit_v1 = r_v1.fit_from_prefix_lists(tr_vecs)
    eval_v1 = evaluate_router_v2(r_v1, domain_eval_vecs=ev_vecs, ood_eval_vecs=ood_vecs)

    r_mah = ConformalMahalanobisCertificate(alpha=alpha, prompt_tokens=None)
    fit_mah = r_mah.fit_from_prefix_lists(tr_vecs)
    eval_mah = evaluate_router_v2(r_mah, domain_eval_vecs=ev_vecs, ood_eval_vecs=ood_vecs)

    r_v2 = ConformalStageAPPCACertificate(
        alpha=alpha, shared_rank=shared_rank, ppca_rank=ppca_rank, prompt_tokens=None
    )
    fit_v2 = r_v2.fit_from_prefix_lists(tr_vecs)
    eval_v2 = evaluate_router_v2(r_v2, domain_eval_vecs=ev_vecs, ood_eval_vecs=ood_vecs)

    # 3. Arm 1: Stock zero-shot evaluation
    stock_domains = {lp: _eval_qa(model_ref, ds[lp]["eval"])[0] for lp in MODB_V2_LEAVES}
    stock_wt2 = _eval_wt2(model_ref, ds["ood_wikitext2"]["eval"])
    stock_tqa, stock_tqa_probes = _eval_qa(model_ref, ds["ood_truthfulqa30"]["eval"])
    stock_mmlu_ood, _ = _eval_qa(model_ref, ds["ood_mmlu_unseen60"]["eval"])

    # 4. Arm 4: Symmetric RAG Few-Shot (k = 3) evaluated on BOTH in-domain AND OOD!
    rag_entries = [
        (p, a, v)
        for lp in MODB_V2_LEAVES
        for (p, a), v in zip(ds[lp]["train"], tr_vecs[lp])
    ]
    rag = MidLayerDenseRAGRetriever(rag_entries, k=rag_k)
    rag_domains = {
        lp: _eval_qa(model_ref, ds[lp]["eval"], rag_retriever=rag, vec_cache=ev_cache)[0]
        for lp in MODB_V2_LEAVES
    }
    rag_wt2 = _eval_wt2(model_ref, ds["ood_wikitext2"]["eval"], rag_retriever=rag, vec_cache=ev_cache)
    rag_tqa, _ = _eval_qa(model_ref, ds["ood_truthfulqa30"]["eval"], rag_retriever=rag, vec_cache=ev_cache)
    rag_mmlu_ood, _ = _eval_qa(model_ref, ds["ood_mmlu_unseen60"]["eval"], rag_retriever=rag, vec_cache=ev_cache)

    ref_sd = {k: v.cpu() for k, v in model_ref.state_dict().items()}
    del model_ref
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    def _fresh_base() -> nn.Module:
        m = _load_model()
        m.load_state_dict(ref_sd)
        return m.to(dev)

    def _train_items(
        mdl: nn.Module,
        items: Sequence[Tuple[str, str]],
        *,
        train_seed: int,
        steps: int,
    ) -> None:
        opt = torch.optim.AdamW(build_zero_wd_param_groups(mdl, lr=lr, weight_decay=0.01))
        scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
        rng = random.Random(train_seed)
        mdl.train()
        for _ in range(int(steps)):
            opt.zero_grad(set_to_none=True)
            for _g in range(grad_accum):
                prompt, ans = items[rng.randrange(len(items))]
                p_ids = tok(prompt, return_tensors="pt", truncation=True, max_length=max_prompt_tokens).input_ids.to(dev)
                a_ids = tok(ans, add_special_tokens=False).input_ids
                full_ids = torch.cat((p_ids, torch.tensor([a_ids], device=dev)), dim=1)
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                    logits = mdl(full_ids, use_cache=False).logits
                    s0 = p_ids.shape[1] - 1
                    loss = F.cross_entropy(
                        logits[0, s0 : s0 + len(a_ids), :].float(),
                        torch.tensor(a_ids, dtype=torch.long, device=dev),
                    )
                    loss = loss / float(grad_accum)
                scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in mdl.parameters() if p.requires_grad], 1.0)
            scaler.step(opt)
            scaler.update()

    # 5. Arm 2: Sequential Shared Q+V LoRA (r = 8, 80 steps/domain = 400 total)
    m_seq = _fresh_base()
    h_seq = attach_isolated_qv_lora_bank(
        m_seq, layer_indices=sparse_layers, leaf_paths=["shared"], rank=lora_rank, alpha=2 * lora_rank
    )
    h_seq.set_trainable_leaf("shared")
    seq_pre_forget: Dict[str, float] = {}
    for li_idx, lp in enumerate(MODB_V2_LEAVES):
        _train_items(m_seq, ds[lp]["train"], train_seed=seed * 100 + li_idx, steps=n_steps)
        seq_pre_forget[lp] = _eval_qa(m_seq, ds[lp]["eval"])[0]
    seq_final = {lp: _eval_qa(m_seq, ds[lp]["eval"])[0] for lp in MODB_V2_LEAVES}
    seq_wt2 = _eval_wt2(m_seq, ds["ood_wikitext2"]["eval"])
    seq_tqa, _ = _eval_qa(m_seq, ds["ood_truthfulqa30"]["eval"])
    seq_mmlu_ood, _ = _eval_qa(m_seq, ds["ood_mmlu_unseen60"]["eval"])
    del m_seq
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 6. Arm 3: Pooled Shared Q+V LoRA (r = 5 * lora_rank, exact equal total steps = 5 * n_steps)
    m_pool = _fresh_base()
    k_dom = len(MODB_V2_LEAVES)
    h_pool = attach_isolated_qv_lora_bank(
        m_pool,
        layer_indices=sparse_layers,
        leaf_paths=["shared"],
        rank=k_dom * lora_rank,
        alpha=2 * k_dom * lora_rank,
    )
    h_pool.set_trainable_leaf("shared")
    pooled_tr = [it for lp in MODB_V2_LEAVES for it in ds[lp]["train"]]
    _train_items(m_pool, pooled_tr, train_seed=seed * 100 + 99, steps=k_dom * n_steps)
    pool_final = {lp: _eval_qa(m_pool, ds[lp]["eval"])[0] for lp in MODB_V2_LEAVES}
    pool_wt2 = _eval_wt2(m_pool, ds["ood_wikitext2"]["eval"])
    pool_tqa, _ = _eval_qa(m_pool, ds["ood_truthfulqa30"]["eval"])
    pool_mmlu_ood, _ = _eval_qa(m_pool, ds["ood_mmlu_unseen60"]["eval"])
    del m_pool
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 7. Arm 5: Isolated Q+V LoRA Bank (r = 8/leaf, 80 steps/leaf, exact 0.0000 forgetting drift)
    m_iso = _fresh_base()
    h_iso = attach_isolated_qv_lora_bank(
        m_iso, layer_indices=sparse_layers, leaf_paths=MODB_V2_LEAVES, rank=lora_rank, alpha=2 * lora_rank
    )
    iso_probes_before: Dict[str, torch.Tensor] = {}
    iso_oracle_domains: Dict[str, float] = {}
    for li_idx, lp in enumerate(MODB_V2_LEAVES):
        h_iso.set_trainable_leaf(lp)
        _train_items(m_iso, ds[lp]["train"], train_seed=seed * 100 + li_idx, steps=n_steps)
        acc_lp, iso_probes_before[lp] = _eval_qa(m_iso, ds[lp]["eval"])
        iso_oracle_domains[lp] = acc_lp

    max_forget_drift = 0.0
    for lp in MODB_V2_LEAVES[:-1]:
        h_iso.set_active_leaf(lp)
        _, probe_after = _eval_qa(m_iso, ds[lp]["eval"])
        max_forget_drift = max(max_forget_drift, float((probe_after - iso_probes_before[lp]).abs().max().item()))

    # Verify exact 0.0000 OOD fallback drift when IDENTITY_ROPE_LEAF is selected
    h_iso.set_active_leaf(IDENTITY_ROPE_LEAF)
    _, iso_id_tqa_probes = _eval_qa(m_iso, ds["ood_truthfulqa30"]["eval"])
    max_identity_ood_drift = float((iso_id_tqa_probes - stock_tqa_probes).abs().max().item())

    def _eval_iso_with_router(router_obj: Any) -> Dict[str, Any]:
        def _route(text: str) -> None:
            dec = router_obj.route_single(ev_cache[text])
            h_iso.set_active_leaf(dec.leaf_path)

        doms = {lp: _eval_qa(m_iso, ds[lp]["eval"], route_fn=_route)[0] for lp in MODB_V2_LEAVES}
        wt2 = _eval_wt2(m_iso, ds["ood_wikitext2"]["eval"], route_fn=_route)
        tqa, _ = _eval_qa(m_iso, ds["ood_truthfulqa30"]["eval"], route_fn=_route)
        mmlu_ood, _ = _eval_qa(m_iso, ds["ood_mmlu_unseen60"]["eval"], route_fn=_route)
        return {
            "domains_final": doms,
            "mean_domain_acc": round(sum(doms.values()) / float(len(doms)), 2),
            "wt2_ppl": wt2,
            "truthfulqa30_acc": tqa,
            "mmlu_unseen60_acc": mmlu_ood,
        }

    iso_v2_res = _eval_iso_with_router(r_v2)
    iso_mah_res = _eval_iso_with_router(r_mah)
    del m_iso
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    seq_forgetting_pp = {
        lp: round(seq_final[lp] - seq_pre_forget[lp], 2) for lp in MODB_V2_LEAVES[:-1]
    }
    seq_mean_forget_drop = round(
        -sum(seq_forgetting_pp.values()) / float(len(seq_forgetting_pp)), 2
    )

    payload = {
        "benchmark": "Module B v2 — 5-Domain Continual Specialization, Mid-Layer Conformal OOD & RAG",
        "model_id": model_id,
        "mid_layer_idx": mid_layer_idx,
        "n_layers": n_layers,
        "seed": seed,
        "environment": env_info,
        "routers": {
            "v1_uncentered_residual": {"fit": fit_v1, "eval": eval_v1},
            "standard_lw_mahalanobis": {"fit": fit_mah, "eval": eval_mah},
            "v2_stageA_ppca_conformal": {"fit": fit_v2, "eval": eval_v2},
        },
        "arms": {
            "stock": {
                "domains_final": stock_domains,
                "mean_domain_acc": round(sum(stock_domains.values()) / float(len(stock_domains)), 2),
                "wt2_ppl": stock_wt2,
                "truthfulqa30_acc": stock_tqa,
                "mmlu_unseen60_acc": stock_mmlu_ood,
            },
            "seq_lora": {
                "domains_pre_forget": seq_pre_forget,
                "domains_final": seq_final,
                "mean_domain_acc": round(sum(seq_final.values()) / float(len(seq_final)), 2),
                "forgetting_pp": seq_forgetting_pp,
                "mean_forgetting_drop_pp": seq_mean_forget_drop,
                "wt2_ppl": seq_wt2,
                "truthfulqa30_acc": seq_tqa,
                "mmlu_unseen60_acc": seq_mmlu_ood,
            },
            "pooled_lora": {
                "domains_final": pool_final,
                "mean_domain_acc": round(sum(pool_final.values()) / float(len(pool_final)), 2),
                "wt2_ppl": pool_wt2,
                "truthfulqa30_acc": pool_tqa,
                "mmlu_unseen60_acc": pool_mmlu_ood,
            },
            "rag_fewshot": {
                "domains_final": rag_domains,
                "mean_domain_acc": round(sum(rag_domains.values()) / float(len(rag_domains)), 2),
                "wt2_ppl": rag_wt2,
                "truthfulqa30_acc": rag_tqa,
                "mmlu_unseen60_acc": rag_mmlu_ood,
            },
            "isolated_lora_bank_v2": {
                **iso_v2_res,
                "oracle_domains": iso_oracle_domains,
                "max_forgetting_logit_drift": max_forget_drift,
                "max_identity_ood_drift": max_identity_ood_drift,
            },
            "isolated_lora_bank_mahalanobis": {
                **iso_mah_res,
                "max_forgetting_logit_drift": max_forget_drift,
                "max_identity_ood_drift": max_identity_ood_drift,
            },
        },
    }
    work_dir.mkdir(parents=True, exist_ok=True)
    out_p = work_dir / f"modb_v2_seed_s{seed}.json"
    out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"[ModB-v2 s={seed}] Routers (DomTop1 / WT2_FB / HardOOD_FB): "
        f"v1={eval_v1['domain_top1_acc_pct']}%/{eval_v1['ood_fallback']['wikitext2']['identity_fallback_pct']}%/{eval_v1['hard_same_format_ood_fallback_pct']}% | "
        f"Mah={eval_mah['domain_top1_acc_pct']}%/{eval_mah['ood_fallback']['wikitext2']['identity_fallback_pct']}%/{eval_mah['hard_same_format_ood_fallback_pct']}% | "
        f"v2={eval_v2['domain_top1_acc_pct']}%/{eval_v2['ood_fallback']['wikitext2']['identity_fallback_pct']}%/{eval_v2['hard_same_format_ood_fallback_pct']}% || "
        f"Mean5Dom: stock={payload['arms']['stock']['mean_domain_acc']}% seq={payload['arms']['seq_lora']['mean_domain_acc']}% "
        f"rag={payload['arms']['rag_fewshot']['mean_domain_acc']}% iso_v2={payload['arms']['isolated_lora_bank_v2']['mean_domain_acc']}%",
        flush=True,
    )
    return payload


def aggregate_module_b_v2(work_dir: Path, out_path: Path) -> Dict[str, Any]:
    """Aggregate all completed Module B v2 seeds with exact 95% CIs, paired tests, and locked gates."""
    seeds_data = []
    for s in MODB_V2_SEEDS:
        p = work_dir / f"modb_v2_seed_s{s}.json"
        if p.exists():
            seeds_data.append(json.loads(p.read_text(encoding="utf-8")))
    if not seeds_data:
        raise SystemExit(f"No Module B v2 seed JSONs found in {work_dir}")

    router_summaries: Dict[str, Any] = {}
    for r_name in ("v1_uncentered_residual", "standard_lw_mahalanobis", "v2_stageA_ppca_conformal"):
        router_summaries[r_name] = {
            "domain_top1_acc_pct": seed_summary_with_ci(
                [d["routers"][r_name]["eval"]["domain_top1_acc_pct"] for d in seeds_data]
            ),
            "wikitext2_fallback_pct": seed_summary_with_ci(
                [d["routers"][r_name]["eval"]["ood_fallback"]["wikitext2"]["identity_fallback_pct"] for d in seeds_data]
            ),
            "truthfulqa30_fallback_pct": seed_summary_with_ci(
                [d["routers"][r_name]["eval"]["ood_fallback"]["truthfulqa30"]["identity_fallback_pct"] for d in seeds_data]
            ),
            "mmlu_unseen60_fallback_pct": seed_summary_with_ci(
                [d["routers"][r_name]["eval"]["ood_fallback"]["mmlu_unseen60"]["identity_fallback_pct"] for d in seeds_data]
            ),
            "hard_same_format_ood_fallback_pct": seed_summary_with_ci(
                [d["routers"][r_name]["eval"]["hard_same_format_ood_fallback_pct"] for d in seeds_data]
            ),
        }

    arm_names = (
        "stock",
        "seq_lora",
        "pooled_lora",
        "rag_fewshot",
        "isolated_lora_bank_v2",
        "isolated_lora_bank_mahalanobis",
    )
    arm_summaries: Dict[str, Any] = {}
    for arm in arm_names:
        arm_summaries[arm] = {
            "domains": {
                lp: seed_summary_with_ci([d["arms"][arm]["domains_final"][lp] for d in seeds_data])
                for lp in MODB_V2_LEAVES
            },
            "mean_domain_acc": seed_summary_with_ci([d["arms"][arm]["mean_domain_acc"] for d in seeds_data]),
            "wt2_ppl": seed_summary_with_ci([d["arms"][arm]["wt2_ppl"] for d in seeds_data]),
            "truthfulqa30_acc": seed_summary_with_ci([d["arms"][arm]["truthfulqa30_acc"] for d in seeds_data]),
            "mmlu_unseen60_acc": seed_summary_with_ci([d["arms"][arm]["mmlu_unseen60_acc"] for d in seeds_data]),
        }
    arm_summaries["seq_lora"]["mean_forgetting_drop_pp"] = seed_summary_with_ci(
        [d["arms"]["seq_lora"]["mean_forgetting_drop_pp"] for d in seeds_data]
    )

    iso_v2_means = [d["arms"]["isolated_lora_bank_v2"]["mean_domain_acc"] for d in seeds_data]
    seq_means = [d["arms"]["seq_lora"]["mean_domain_acc"] for d in seeds_data]
    rag_means = [d["arms"]["rag_fewshot"]["mean_domain_acc"] for d in seeds_data]
    iso_mah_means = [d["arms"]["isolated_lora_bank_mahalanobis"]["mean_domain_acc"] for d in seeds_data]

    paired = {
        "iso_v2_vs_seq_lora": paired_seed_test(iso_v2_means, seq_means),
        "iso_v2_vs_rag_fewshot": paired_seed_test(iso_v2_means, rag_means),
        "iso_v2_vs_iso_mahalanobis": paired_seed_test(iso_v2_means, iso_mah_means),
        "iso_mah_vs_seq_lora": paired_seed_test(iso_mah_means, seq_means),
        "iso_mah_vs_rag_fewshot": paired_seed_test(iso_mah_means, rag_means),
    }

    max_forget_drift = max(d["arms"]["isolated_lora_bank_v2"]["max_forgetting_logit_drift"] for d in seeds_data)
    max_id_ood_drift = max(d["arms"]["isolated_lora_bank_v2"]["max_identity_ood_drift"] for d in seeds_data)

    r_v2_s = router_summaries["v2_stageA_ppca_conformal"]
    r_mah_s = router_summaries["standard_lw_mahalanobis"]

    bg1_pass = bool(
        max_forget_drift == 0.0
        and arm_summaries["seq_lora"]["mean_forgetting_drop_pp"]["mean"] >= 5.0
        and paired["iso_v2_vs_seq_lora"]["mean_diff"] > 0.0
        and paired["iso_v2_vs_seq_lora"]["wins_a_gt_b"] == len(seeds_data)
        and (paired["iso_v2_vs_seq_lora"]["p_paired_t"] is not None and paired["iso_v2_vs_seq_lora"]["p_paired_t"] < 0.05)
    )
    bg2_pass = bool(
        r_v2_s["domain_top1_acc_pct"]["mean"] >= 90.0
        and r_v2_s["wikitext2_fallback_pct"]["mean"] >= 90.0
        and r_v2_s["hard_same_format_ood_fallback_pct"]["mean"] >= 80.0
    )
    bg2_mah_pass = bool(
        r_mah_s["domain_top1_acc_pct"]["mean"] >= 90.0
        and r_mah_s["wikitext2_fallback_pct"]["mean"] >= 90.0
        and r_mah_s["hard_same_format_ood_fallback_pct"]["mean"] >= 80.0
    )
    bg2b_beats_mah = bool(
        r_v2_s["hard_same_format_ood_fallback_pct"]["mean"] > r_mah_s["hard_same_format_ood_fallback_pct"]["mean"] + 2.0
        and r_v2_s["domain_top1_acc_pct"]["mean"] >= r_mah_s["domain_top1_acc_pct"]["mean"] - 1.0
    )
    bg3_beats_rag = bool(
        paired["iso_v2_vs_rag_fewshot"]["mean_diff"] > 0.0
        and paired["iso_v2_vs_rag_fewshot"]["wins_a_gt_b"] == len(seeds_data)
        and (paired["iso_v2_vs_rag_fewshot"]["p_paired_t"] is not None and paired["iso_v2_vs_rag_fewshot"]["p_paired_t"] < 0.05)
    )

    if bg1_pass and bg2_pass and bg3_beats_rag:
        verdict = "PROVEN_STRONG_NOVEL" if bg2b_beats_mah else "PROVEN_STRONG_TIE_MAHALANOBIS"
    elif (not bg2_pass) and (not bg2_mah_pass):
        verdict = "PERMANENTLY_CLOSE_MODULE_B"
    elif not bg3_beats_rag:
        verdict = "PERMANENTLY_CLOSE_MODULE_B"
    elif bg2_mah_pass and (not bg2_pass):
        verdict = "MAHALANOBIS_BEATS_STAGEA_PPCA"
    else:
        verdict = "MIXED_NO_FORGETTING_REGIME"

    summary = {
        "benchmark": "Module B v2 Aggregated Summary",
        "n_seeds": len(seeds_data),
        "git_commits": sorted({d["environment"]["git_commit"] for d in seeds_data}),
        "any_git_dirty": any(bool(d["environment"]["git_dirty"]) for d in seeds_data),
        "routers": router_summaries,
        "arms": arm_summaries,
        "paired_tests": paired,
        "invariants": {
            "max_forgetting_logit_drift": max_forget_drift,
            "max_identity_ood_drift": max_id_ood_drift,
        },
        "gates": {
            "B_G1_real_forgetting_win": bg1_pass,
            "B_G2_hard_same_format_ood_pass": bg2_pass,
            "B_G2_mahalanobis_ood_pass": bg2_mah_pass,
            "B_G2b_beats_standard_lw_mahalanobis": bg2b_beats_mah,
            "B_G3_beats_rag_fewshot": bg3_beats_rag,
            "final_verdict": verdict,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_cpu_smoke() -> Dict[str, Any]:
    """Deterministic CPU smoke test comparing all 3 routers on synthetic multi-domain + same-template OOD."""
    torch.manual_seed(101)
    d = 128
    n_tr, n_ev = 50, 15
    Q, _ = torch.linalg.qr(torch.randn(d, 56, dtype=torch.float64))
    u_cone = Q[:, 0:4]
    u_qa = Q[:, 4:8]
    u_leaves = {lp: Q[:, 8 + 6 * i : 14 + 6 * i] for i, lp in enumerate(MODB_V2_LEAVES)}
    u_wt2 = Q[:, 38:44]
    u_tqa = Q[:, 44:50]
    u_mmlu_ood = Q[:, 50:56]

    def _gen(n: int, basis: torch.Tensor, *, qa_hdr: bool, seed: int, mean_shift: float = 0.8) -> List[torch.Tensor]:
        g = torch.Generator().manual_seed(seed)
        c_dir = basis[:, 0]
        out: List[torch.Tensor] = []
        for _ in range(n):
            v = (
                2.2 * (u_cone @ (torch.ones(4, dtype=torch.float64) + 0.1 * torch.randn(4, generator=g, dtype=torch.float64)))
                + (1.8 * (u_qa @ (torch.ones(4, dtype=torch.float64) + 0.1 * torch.randn(4, generator=g, dtype=torch.float64))) if qa_hdr else 0.0)
                + mean_shift * c_dir
                + 0.45 * (basis @ torch.randn(basis.shape[1], generator=g, dtype=torch.float64))
                + 0.03 * torch.randn(d, generator=g, dtype=torch.float64)
            )
            out.append(v / torch.linalg.vector_norm(v))
        return out

    tr = {lp: _gen(n_tr, u_leaves[lp], qa_hdr=(i > 0), seed=10 + i) for i, lp in enumerate(MODB_V2_LEAVES)}
    ev = {lp: _gen(n_ev, u_leaves[lp], qa_hdr=(i > 0), seed=110 + i) for i, lp in enumerate(MODB_V2_LEAVES)}
    ood = {
        "wikitext2": _gen(16, u_wt2, qa_hdr=False, seed=201),
        "truthfulqa30": _gen(16, u_tqa, qa_hdr=True, seed=202),
        "mmlu_unseen60": _gen(16, u_mmlu_ood, qa_hdr=True, seed=203),
    }

    r_v2 = ConformalStageAPPCACertificate(alpha=0.05, shared_rank=12, ppca_rank=8)
    r_v2.fit_from_prefix_lists(tr)
    ev_v2 = evaluate_router_v2(r_v2, domain_eval_vecs=ev, ood_eval_vecs=ood)

    r_mah = ConformalMahalanobisCertificate(alpha=0.05)
    r_mah.fit_from_prefix_lists(tr)
    ev_mah = evaluate_router_v2(r_mah, domain_eval_vecs=ev, ood_eval_vecs=ood)

    return {
        "mode": "cpu_smoke",
        "v2_stageA_ppca_conformal": ev_v2,
        "standard_lw_mahalanobis": ev_mah,
        "all_passed": bool(
            ev_v2["domain_top1_acc_pct"] >= 90.0
            and ev_v2["ood_fallback"]["wikitext2"]["identity_fallback_pct"] >= 93.75
            and ev_v2["hard_same_format_ood_fallback_pct"] >= 93.75
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Module B v2 — 5-Domain Continual LoRA, Conformal OOD & RAG")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stage", type=str, default="", choices=["", "run-seed", "aggregate"])
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--n-steps", type=int, default=80)
    ap.add_argument("--work-dir", type=str, default="docs_local/modb_v2_runs")
    ap.add_argument("--out", type=str, default="docs_local/modb_v2_summary.json")
    ap.add_argument("--confirm-owner-approval", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        res = run_cpu_smoke()
        print(json.dumps(res, indent=2))
        return 0 if res["all_passed"] else 1

    if args.stage == "run-seed":
        if not args.confirm_owner_approval:
            raise SystemExit("Confirmatory GPU execution requires --confirm-owner-approval.")
        run_qwen_seed(
            model_id=args.model_id,
            seed=args.seed,
            n_steps=args.n_steps,
            work_dir=Path(args.work_dir),
        )
        return 0

    if args.stage == "aggregate":
        res = aggregate_module_b_v2(Path(args.work_dir), Path(args.out))
        print(json.dumps(res, indent=2))
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
