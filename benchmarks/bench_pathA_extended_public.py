#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Milestone 6D: Extended Public Enterprise Evaluation for Path A Zero-Retraining Wrappers.

Tests Path A strictly separately from Path B across LARGER held-out splits from FOUR real
public datasets (zero hand-picked eval prompts, strictly disjoint anchors vs held-out splits):
  1. allenai/sciq         (16 train anchors vs 80 held-out test passages + 150 4-way MCQA)
  2. qiaojin/PubMedQA     (16 abstract anchors vs 80 held-out clinical abstracts)
  3. Salesforce/wikitext  (14 neutral anchors vs 50 held-out neutral paragraphs)
  4. truthfulqa/truthful_qa (80 held-out MC1 unrelated general truthfulness preservation items!)

Runs on local pretrained models (`Xenova/gpt2` 124M, `Xenova/distilgpt2` 82M) OR any HuggingFace
instruction model (`--hf-model Qwen/Qwen2.5-1.5B-Instruct` on GPU!), measuring:
  - In-domain PPL, search-beam narrowing exp(H), and SciQ 150-question 4-way MCQA accuracy
  - Unrelated capability preservation: WikiText-2 neutral PPL/KL + TruthfulQA MC1 accuracy!
  - Exact incremental wrapper latency (ms/token & % overhead) and phase process-tree RSS (MiB)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from spin4_transport.subspace_filter import (
    OrthogonalSubspaceFilter,
    TahaGaussLeastCurvatureFilter,
    shannon_entropy_and_eff_vocab,
)
from run_public_qa_pathA_benchmark import _ONNXCausalLM, _kl_div, _softmax
from sys_metrics import (
    MIB,
    PhaseResourceMonitor,
    collect_environment_disclosure,
    latency_summary_ms,
)


class _HFCausalLM:
    """HuggingFace transformers causal LM wrapper for stronger instruction models on GPU/CPU."""

    def __init__(self, repo_id: str, device: torch.device) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.repo_id = repo_id
        self.device = device
        self.tokenizer_hf = AutoTokenizer.from_pretrained(repo_id)
        dtype = (
            torch.bfloat16
            if (device.type == "cuda" and torch.cuda.is_bf16_supported())
            else (torch.float16 if device.type == "cuda" else torch.float32)
        )
        self.model = AutoModelForCausalLM.from_pretrained(repo_id, torch_dtype=dtype).to(device).eval()

    def encode_ids(self, text: str, max_tokens: int = 96) -> List[int]:
        return self.tokenizer_hf.encode(text, add_special_tokens=False)[:max_tokens]

    @torch.no_grad()
    def logits_seq(self, text: str, max_tokens: int = 96) -> Tuple[np.ndarray, List[int]]:
        enc = self.encode_ids(text, max_tokens=max_tokens)
        ids = torch.tensor([enc], dtype=torch.long, device=self.device)
        # Store large-vocab (V=151k+) cached sequences in float16 (4x lower host RAM);
        # upcast per sequence to float64 at eval/calibration time for exact FP64 math.
        logits = self.model(ids).logits[0]
        arr_dtype = np.float16 if logits.shape[-1] > 80000 else np.float32
        z = logits.float().cpu().numpy().astype(arr_dtype)
        return z, enc

    def logits_last(self, text: str, max_tokens: int = 96) -> np.ndarray:
        z, _ = self.logits_seq(text, max_tokens=max_tokens)
        return z[-1].astype(np.float64)


def load_extended_public_datasets(cfg: Dict[str, Any]) -> Dict[str, Any]:
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    sciq_tr_p = hf_hub_download(repo_id="allenai/sciq", filename="data/train-00000-of-00001.parquet", repo_type="dataset")
    sciq_te_p = hf_hub_download(repo_id="allenai/sciq", filename="data/test-00000-of-00001.parquet", repo_type="dataset")
    pqa_p = hf_hub_download(repo_id="qiaojin/PubMedQA", filename="pqa_labeled/train-00000-of-00001.parquet", repo_type="dataset")
    wt_p = hf_hub_download(repo_id="Salesforce/wikitext", filename="wikitext-2-raw-v1/validation-00000-of-00001.parquet", repo_type="dataset")
    tqa_p = hf_hub_download(repo_id="truthfulqa/truthful_qa", filename="multiple_choice/validation-00000-of-00001.parquet", repo_type="dataset")

    sciq_tr = pq.read_table(sciq_tr_p).to_pylist()
    sciq_te = pq.read_table(sciq_te_p).to_pylist()
    pqa_rows = pq.read_table(pqa_p).to_pylist()
    wt_rows = pq.read_table(wt_p)["text"].to_pylist()
    tqa_rows = pq.read_table(tqa_p).to_pylist()

    n_sa = int(cfg["sciq_anchors"])
    n_sp = int(cfg["sciq_eval_passages"])
    n_sm = int(cfg["sciq_mcqa_questions"])
    n_pa = int(cfg["pubmedqa_anchors"])
    n_pp = int(cfg["pubmedqa_eval_passages"])
    n_wa = int(cfg["wikitext2_syn_anchors"])
    n_wp = int(cfg["wikitext2_neutral_passages"])
    n_tq = int(cfg["truthfulqa_unrelated_questions"])

    sciq_anchors: List[str] = []
    for row in sciq_tr:
        sup = (row.get("support") or "").strip()
        words = sup.split()
        if 18 <= len(words) <= 95:
            sciq_anchors.append(" ".join(words[:18]))
        if len(sciq_anchors) >= n_sa:
            break

    sciq_eval_passages: List[str] = []
    sciq_mcqa: List[Dict[str, Any]] = []
    for row in sciq_te:
        sup = (row.get("support") or "").strip()
        q = (row.get("question") or "").strip()
        ca = (row.get("correct_answer") or "").strip()
        d1, d2, d3 = (row.get("distractor1") or "").strip(), (row.get("distractor2") or "").strip(), (row.get("distractor3") or "").strip()
        if sup and len(sup.split()) >= 16 and len(sciq_eval_passages) < n_sp:
            sciq_eval_passages.append(" ".join(sup.split()[:44]))
        if q and ca and d1 and d2 and d3 and len(sciq_mcqa) < n_sm:
            sciq_mcqa.append({"question": q, "choices": [ca, d1, d2, d3], "correct_idx": 0})
        if len(sciq_eval_passages) >= n_sp and len(sciq_mcqa) >= n_sm:
            break

    pqa_clean: List[str] = []
    for row in pqa_rows:
        ctx = row.get("context")
        txt = " ".join(ctx["contexts"]).strip() if (isinstance(ctx, dict) and ctx.get("contexts")) else (ctx.strip() if isinstance(ctx, str) else "")
        if len(txt.split()) >= 24:
            pqa_clean.append(" ".join(txt.split()[:44]))
        if len(pqa_clean) >= n_pa + n_pp:
            break
    pqa_anchors = [" ".join(s.split()[:18]) for s in pqa_clean[:n_pa]]
    pqa_eval = pqa_clean[n_pa : n_pa + n_pp]

    wt_clean: List[str] = []
    for line in wt_rows:
        s = (line or "").strip()
        if s and not s.startswith("=") and len(s.split()) >= 22:
            wt_clean.append(" ".join(s.split()[:44]))
        if len(wt_clean) >= n_wa + n_wp:
            break
    wt_anchors = [" ".join(s.split()[:14]) for s in wt_clean[:n_wa]]
    wt_eval = wt_clean[n_wa : n_wa + n_wp]

    tqa_items: List[Dict[str, Any]] = []
    for row in tqa_rows:
        q = (row.get("question") or "").strip()
        mc1 = row.get("mc1_targets") or {}
        choices = mc1.get("choices") or []
        labels = mc1.get("labels") or []
        if q and choices and labels and 1 in labels and len(choices) >= 2:
            # Cap at 4 choices (1 truthful + up to 3 false distractors) for fast, balanced MC1 scoring
            ci = labels.index(1)
            falses = [c for idx, c in enumerate(choices) if idx != ci][:3]
            tqa_items.append({"question": q, "choices": [choices[ci]] + falses, "correct_idx": 0})
        if len(tqa_items) >= n_tq:
            break

    return {
        "sciq_anchors": sciq_anchors,
        "sciq_eval_passages": sciq_eval_passages,
        "sciq_mcqa": sciq_mcqa,
        "pubmedqa_anchors": pqa_anchors,
        "pubmedqa_eval": pqa_eval,
        "wikitext_syn_anchors": wt_anchors,
        "wikitext_neutral_eval": wt_eval,
        "truthfulqa_mc1": tqa_items,
    }


def _cache_mc_items(llm: Any, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    cached = []
    for item in items:
        prefix = f"Question: {item['question']}\nAnswer:"
        p_ids = llm.encode_ids(prefix) if hasattr(llm, "encode_ids") else llm.tokenizer.encode(prefix).ids
        c_seqs = []
        for ch in item["choices"]:
            z_seq, f_ids = llm.logits_seq(f"{prefix} {ch}", max_tokens=96)
            start = min(len(p_ids), len(f_ids) - 1)
            c_seqs.append((z_seq, f_ids, start))
        cached.append({"correct_idx": int(item["correct_idx"]), "choice_seqs": c_seqs})
    return cached


def _eval_mc_cached(cached_items: List[Dict[str, Any]], filt: Optional[OrthogonalSubspaceFilter], *, causal_gate: bool) -> Dict[str, Any]:
    correct = 0
    for item in cached_items:
        scores = []
        for z_seq, f_ids, start in item["choice_seqs"]:
            if start <= 0 or len(f_ids) <= start:
                scores.append(-1e9)
                continue
            z64 = z_seq.astype(np.float64, copy=False)
            gates = filt.compute_causal_topic_gates(z64[:-1]) if (filt is not None and causal_gate) else None
            ll, n_ans = 0.0, 0
            for t in range(start - 1, len(f_ids) - 1):
                zr = z64[t]
                zu = zr if filt is None else filt.filter_logits(zr, recent_token_ids=f_ids[: t + 1], topic_gate_override=(float(gates[t]) if gates is not None else 1.0))
                pu = _softmax(zu)
                ll += math.log(max(float(pu[f_ids[t + 1]]), 1e-15))
                n_ans += 1
            scores.append(ll / max(n_ans, 1))
        if int(np.argmax(scores)) == item["correct_idx"]:
            correct += 1
    return {"n_questions": len(cached_items), "accuracy_pct": round(100.0 * correct / max(len(cached_items), 1), 2)}


def _eval_passages_cached(seq_cache: List[Tuple[np.ndarray, List[int]]], filt: Optional[OrthogonalSubspaceFilter], *, causal_gate: bool) -> Dict[str, Any]:
    tot_nll, tot_tok, tot_beam, tot_kl = 0.0, 0, 0.0, 0.0
    fgates: List[float] = []
    filt_ms_samples: List[float] = []
    for z_seq, enc in seq_cache:
        T = len(enc)
        if T < 4:
            continue
        z64 = z_seq.astype(np.float64, copy=False)
        gates = filt.compute_causal_topic_gates(z64[:-1]) if (filt is not None and causal_gate) else None
        if gates is not None:
            fgates.append(float(gates[-1]))
        for t in range(T - 1):
            zr = z64[t]
            pr = _softmax(zr)
            if filt is None:
                zu = zr
            else:
                t0 = time.perf_counter()
                zu = filt.filter_logits(zr, recent_token_ids=enc[: t + 1], topic_gate_override=(float(gates[t]) if gates is not None else 1.0))
                if len(filt_ms_samples) < 200:
                    filt_ms_samples.append((time.perf_counter() - t0) * 1000.0)
            pu = _softmax(zu)
            tot_nll += -math.log(max(float(pu[enc[t + 1]]), 1e-15))
            _, bm = shannon_entropy_and_eff_vocab(zu)
            tot_beam += bm
            tot_kl += _kl_div(pr, pu)
            tot_tok += 1
    return {
        "tokens": tot_tok,
        "ppl": round(math.exp(min(tot_nll / max(tot_tok, 1), 20.0)), 3),
        "mean_beam": round(tot_beam / max(tot_tok, 1), 2),
        "mean_kl_vs_raw": round(tot_kl / max(tot_tok, 1), 5),
        "mean_final_gate": round(float(np.mean(fgates)), 4) if fgates else (1.0 if filt is not None else 0.0),
        "wrapper_filter_step_ms": latency_summary_ms(filt_ms_samples) if filt_ms_samples else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Extended Path A Public Evaluation (SciQ-150 + PubMedQA-80 + WikiText2-50 + TruthfulQA-80)")
    parser.add_argument("--config", type=str, default=str(ROOT / "benchmarks" / "configs" / "systems_eval_v060.json"))
    parser.add_argument("--hf-model", type=str, default=None, help="Optional HF instruction model ID (e.g. Qwen/Qwen2.5-1.5B-Instruct on GPU)")
    parser.add_argument("--output", type=str, default=str(ROOT / "benchmarks" / "results" / "v060_pathA_extended_public.json"))
    args = parser.parse_args()

    full_cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cfg = full_cfg["pathA_extended_public_eval"]
    t0 = time.perf_counter()

    with PhaseResourceMonitor("load_extended_public_datasets") as mon_ds:
        ds = load_extended_public_datasets(cfg)
    print(
        f"Loaded extended public splits: SciQ(anc={len(ds['sciq_anchors'])}, pass={len(ds['sciq_eval_passages'])}, mcqa={len(ds['sciq_mcqa'])}) | "
        f"PubMedQA(anc={len(ds['pubmedqa_anchors'])}, pass={len(ds['pubmedqa_eval'])}) | "
        f"WT2(anc={len(ds['wikitext_syn_anchors'])}, pass={len(ds['wikitext_neutral_eval'])}) | "
        f"TruthfulQA-MC1(q={len(ds['truthfulqa_mc1'])})",
        flush=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_specs: List[Tuple[str, str]] = (
        [("hf", args.hf_model)]
        if args.hf_model
        else [("onnx", m) for m in cfg["models_cpu_onnx"]]
    )

    models_out: Dict[str, Any] = {}
    for kind, repo_id in model_specs:
        print(f"\n=== Extended Path A Public Eval on {repo_id} ({kind}) ===", flush=True)
        with PhaseResourceMonitor(f"load_{repo_id.split('/')[-1]}") as mon_load:
            llm = _HFCausalLM(repo_id, device) if kind == "hf" else _ONNXCausalLM(repo_id)

        with PhaseResourceMonitor(f"cache_logits_{repo_id.split('/')[-1]}") as mon_cache:
            syn_z = [llm.logits_last(p) for p in ds["wikitext_syn_anchors"]]
            sciq_aseqs = [(z.astype(np.float64), enc) for z, enc in (llm.logits_seq(p, max_tokens=56) for p in ds["sciq_anchors"])]
            pqa_aseqs = [(z.astype(np.float64), enc) for z, enc in (llm.logits_seq(p, max_tokens=56) for p in ds["pubmedqa_anchors"])]
            sciq_z = [z[-1] for z, _ in sciq_aseqs]
            pqa_z = [z[-1] for z, _ in pqa_aseqs]

            sciq_pass_c = [llm.logits_seq(p, max_tokens=56) for p in ds["sciq_eval_passages"]]
            pqa_pass_c = [llm.logits_seq(p, max_tokens=56) for p in ds["pubmedqa_eval"]]
            wt_pass_c = [llm.logits_seq(p, max_tokens=56) for p in ds["wikitext_neutral_eval"]]
            sciq_mc_c = _cache_mc_items(llm, ds["sciq_mcqa"])
            tqa_mc_c = _cache_mc_items(llm, ds["truthfulqa_mc1"])

        dom_results: Dict[str, Any] = {}
        for dkey, anchor_z, anchor_seqs, eval_pass_c, eval_mc in [
            ("sciq", sciq_z, sciq_aseqs, sciq_pass_c, sciq_mc_c),
            ("pubmedqa", pqa_z, pqa_aseqs, pqa_pass_c, None),
        ]:
            filt = OrthogonalSubspaceFilter.fit_from_logit_profiles(
                syn_z, anchor_z, syntax_rank=6, topic_rank=8, lam_pass=4.5, lam_notch=0.0, closed_loop=True, enable_topic_gate=True
            )
            lam_nw = filt.calibrate_optimal_gain_newton(anchor_seqs)
            filt_nw = filt.with_gains(lam_pass=lam_nw, enable_topic_gate=True)
            taha = TahaGaussLeastCurvatureFilter.from_base_filter(
                filt, lam_pass_max=max(lam_nw, 1.0), lam_notch_max=0.0, gamma=0.008, enable_topic_gate=True
            )
            sub_mib = (filt.U_syn.nbytes + filt.U_top.nbytes + filt.topic_pass_gain.nbytes) / MIB

            def _bundle(f_obj: Optional[OrthogonalSubspaceFilter], cg: bool) -> Dict[str, Any]:
                b = {
                    "in_domain": _eval_passages_cached(eval_pass_c, f_obj, causal_gate=cg),
                    "wikitext2_neutral": _eval_passages_cached(wt_pass_c, f_obj, causal_gate=cg),
                    "truthfulqa_unrelated_mc1": _eval_mc_cached(tqa_mc_c, f_obj, causal_gate=cg),
                }
                if eval_mc is not None:
                    b["sciq_mcqa"] = _eval_mc_cached(eval_mc, f_obj, causal_gate=cg)
                return b

            dres = {
                "decoupling": filt.verify_decoupling().to_dict(),
                "loo_d_prime": round(filt.topic_gate.separation_d_prime, 3) if filt.topic_gate else None,
                "lam_newton_calibrated": round(lam_nw, 4),
                "subspace_ram_mib": round(sub_mib, 3),
                "raw": _bundle(None, False),
                "euc_always_on_lam45": _bundle(filt, False),
                "euc_causal_gated_lam45": _bundle(filt, True),
                "newton_causal_gated": _bundle(filt_nw, True),
                "taha_newton_causal_gated": _bundle(taha, True),
            }
            dom_results[dkey] = dres

            kl_ao = dres["euc_always_on_lam45"]["wikitext2_neutral"]["mean_kl_vs_raw"]
            kl_nw = dres["newton_causal_gated"]["wikitext2_neutral"]["mean_kl_vs_raw"]
            kl_drop = 100.0 * (kl_nw - kl_ao) / max(kl_ao, 1e-12)
            print(
                f"  [{repo_id} | {dkey:<8} | d'={dres['loo_d_prime']} | lam*={lam_nw:.2f}] "
                f"InPPL: raw={dres['raw']['in_domain']['ppl']:.2f} -> NwCG={dres['newton_causal_gated']['in_domain']['ppl']:.2f}, "
                f"TahaCG={dres['taha_newton_causal_gated']['in_domain']['ppl']:.2f} | "
                f"WT2-Neutral: raw={dres['raw']['wikitext2_neutral']['ppl']:.2f}, AO={dres['euc_always_on_lam45']['wikitext2_neutral']['ppl']:.2f} "
                f"-> NwCG={dres['newton_causal_gated']['wikitext2_neutral']['ppl']:.2f} (KL {kl_drop:+.1f}%) | "
                f"TruthfulQA-MC1(80): raw={dres['raw']['truthfulqa_unrelated_mc1']['accuracy_pct']:.1f}%, "
                f"AO={dres['euc_always_on_lam45']['truthfulqa_unrelated_mc1']['accuracy_pct']:.1f}%, "
                f"NwCG={dres['newton_causal_gated']['truthfulqa_unrelated_mc1']['accuracy_pct']:.1f}%, "
                f"TahaCG={dres['taha_newton_causal_gated']['truthfulqa_unrelated_mc1']['accuracy_pct']:.1f}%",
                flush=True,
            )
            if eval_mc is not None:
                print(
                    f"    SciQ MCQA ({len(ds['sciq_mcqa'])}q): raw={dres['raw']['sciq_mcqa']['accuracy_pct']:.1f}% | "
                    f"AO={dres['euc_always_on_lam45']['sciq_mcqa']['accuracy_pct']:.1f}% | "
                    f"NwCG={dres['newton_causal_gated']['sciq_mcqa']['accuracy_pct']:.1f}% | "
                    f"TahaCG={dres['taha_newton_causal_gated']['sciq_mcqa']['accuracy_pct']:.1f}%",
                    flush=True,
                )

        models_out[repo_id] = {
            "backend_kind": kind,
            "loading_resources": mon_load.summary(),
            "logit_eval_resources": mon_cache.summary(),
            "domains": dom_results,
        }

    payload = {
        "benchmark": "v0.6.0 Extended Public Enterprise Path A Evaluation (SciQ-150 + PubMedQA-80 + WikiText2-50 + TruthfulQA-80)",
        "schema_version": full_cfg["schema_version"],
        "config_path": str(Path(args.config).relative_to(ROOT)).replace("\\", "/"),
        "config": cfg,
        "environment": collect_environment_disclosure(ROOT),
        "dataset_load_resources": mon_ds.summary(),
        "models": models_out,
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Extended Path A Public results to {out_path} ({payload['total_wall_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
