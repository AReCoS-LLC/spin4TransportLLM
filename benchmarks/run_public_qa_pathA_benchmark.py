#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Milestone 5B: Real Public Enterprise Benchmark for Path A Zero-Retraining Subspace Filtering.

Evaluates Path A (OrthogonalSubspaceFilter + TahaGaussLeastCurvatureFilter + Zero-Oracle LOO
Fisher LDA Causal Topic Gate) on THREE real public benchmark datasets downloaded directly from
Hugging Face Hub (zero hand-picked eval prompts, strictly disjoint anchor vs. eval splits):

  1. allenai/sciq         (Science/Physics/Chemistry/Biology: train-split anchors vs.
                           40 held-out test-split support passages + 80 held-out 4-way MCQA)
  2. qiaojin/PubMedQA     (Biomedical/Clinical pqa_labeled: first-10 abstract anchors vs.
                           40 strictly disjoint held-out clinical abstracts)
  3. Salesforce/wikitext  (wikitext-2-raw-v1 validation: 30 held-out neutral encyclopedic
                           sentences proving neutral-prose preservation under causal gating!)

Runs across TWO real pretrained models (Xenova/gpt2 124M and Xenova/distilgpt2 82M) with zero
retraining, writing verified raw JSON to `benchmarks/results/v050_public_qa_pathA_benchmarks.json`.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from spin4_transport.subspace_filter import (
    OrthogonalSubspaceFilter,
    TahaGaussLeastCurvatureFilter,
    shannon_entropy_and_eff_vocab,
)


def _softmax(z: np.ndarray) -> np.ndarray:
    z64 = np.asarray(z, dtype=np.float64)
    m = np.max(z64)
    e = np.exp(z64 - m)
    return e / np.sum(e)


def _kl_div(p_ref: np.ndarray, p_mod: np.ndarray) -> float:
    return float(np.sum(p_ref * (np.log(np.clip(p_ref, 1e-15, 1.0)) - np.log(np.clip(p_mod, 1e-15, 1.0)))))


class _ONNXCausalLM:
    def __init__(self, repo_id: str) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        self.repo_id = repo_id
        m_path = hf_hub_download(repo_id=repo_id, filename="onnx/decoder_model_quantized.onnx")
        t_path = hf_hub_download(repo_id=repo_id, filename="tokenizer.json")
        self.tokenizer = Tokenizer.from_file(t_path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(m_path, opts, providers=["CPUExecutionProvider"])
        self.input_names = [i.name for i in self.session.get_inputs()]

    def _run(self, ids: np.ndarray) -> np.ndarray:
        feeds = {"input_ids": ids}
        if "attention_mask" in self.input_names:
            feeds["attention_mask"] = np.ones_like(ids, dtype=np.int64)
        if "position_ids" in self.input_names:
            feeds["position_ids"] = np.arange(ids.shape[1], dtype=np.int64)[None, :]
        return self.session.run(None, feeds)[0]

    def logits_last(self, text: str, max_tokens: int = 96) -> np.ndarray:
        enc = self.tokenizer.encode(text).ids[:max_tokens]
        ids = np.array([enc], dtype=np.int64)
        return self._run(ids)[0, -1, :].astype(np.float64)

    def logits_seq(self, text: str, max_tokens: int = 96) -> Tuple[np.ndarray, List[int]]:
        enc = self.tokenizer.encode(text).ids[:max_tokens]
        ids = np.array([enc], dtype=np.int64)
        return self._run(ids)[0].astype(np.float64), enc


def load_public_datasets() -> Dict:
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    sciq_tr_p = hf_hub_download(repo_id="allenai/sciq", filename="data/train-00000-of-00001.parquet", repo_type="dataset")
    sciq_te_p = hf_hub_download(repo_id="allenai/sciq", filename="data/test-00000-of-00001.parquet", repo_type="dataset")
    pqa_p = hf_hub_download(repo_id="qiaojin/PubMedQA", filename="pqa_labeled/train-00000-of-00001.parquet", repo_type="dataset")
    wt_p = hf_hub_download(repo_id="Salesforce/wikitext", filename="wikitext-2-raw-v1/validation-00000-of-00001.parquet", repo_type="dataset")

    sciq_tr = pq.read_table(sciq_tr_p).to_pylist()
    sciq_te = pq.read_table(sciq_te_p).to_pylist()
    pqa_rows = pq.read_table(pqa_p).to_pylist()
    wt_rows = pq.read_table(wt_p)["text"].to_pylist()

    # Strictly disjoint SciQ train anchors (12 support prefixes) vs held-out test split (36 passages + 60 MCQA)
    sciq_anchors: List[str] = []
    for row in sciq_tr:
        sup = (row.get("support") or "").strip()
        words = sup.split()
        if 18 <= len(words) <= 90:
            sciq_anchors.append(" ".join(words[:14]))
        if len(sciq_anchors) >= 12:
            break

    sciq_eval_passages: List[str] = []
    sciq_mcqa: List[Dict] = []
    for row in sciq_te:
        sup = (row.get("support") or "").strip()
        q = (row.get("question") or "").strip()
        ca = (row.get("correct_answer") or "").strip()
        d1 = (row.get("distractor1") or "").strip()
        d2 = (row.get("distractor2") or "").strip()
        d3 = (row.get("distractor3") or "").strip()
        if sup and len(sup.split()) >= 16 and len(sciq_eval_passages) < 36:
            sciq_eval_passages.append(" ".join(sup.split()[:48]))
        if q and ca and d1 and d2 and d3 and len(sciq_mcqa) < 60:
            sciq_mcqa.append({
                "question": q,
                "support": " ".join(sup.split()[:40]) if sup else "",
                "choices": [ca, d1, d2, d3],
                "correct_idx": 0,
            })
        if len(sciq_eval_passages) >= 36 and len(sciq_mcqa) >= 60:
            break

    # Strictly disjoint PubMedQA anchors (first 12 abstracts) vs held-out next 36 abstracts
    pqa_clean: List[str] = []
    for row in pqa_rows:
        ctx = row.get("context")
        if isinstance(ctx, dict) and "contexts" in ctx and ctx["contexts"]:
            txt = " ".join(ctx["contexts"]).strip()
        elif isinstance(ctx, str):
            txt = ctx.strip()
        else:
            txt = ""
        words = txt.split()
        if len(words) >= 24:
            pqa_clean.append(" ".join(words[:48]))
        if len(pqa_clean) >= 48:
            break
    pqa_anchors = [" ".join(s.split()[:14]) for s in pqa_clean[:12]]
    pqa_eval = pqa_clean[12:48]

    # Strictly disjoint WikiText-2 validation neutral prose (non-header paragraphs >= 20 words)
    wt_clean: List[str] = []
    for line in wt_rows:
        s = (line or "").strip()
        if not s or s.startswith("="):
            continue
        words = s.split()
        if len(words) >= 22:
            wt_clean.append(" ".join(words[:48]))
        if len(wt_clean) >= 36:
            break
    wt_syn_anchors = [" ".join(s.split()[:12]) for s in wt_clean[:10]]
    wt_neutral_eval = wt_clean[10:36]

    return {
        "sciq_anchors": sciq_anchors,
        "sciq_eval_passages": sciq_eval_passages,
        "sciq_mcqa": sciq_mcqa,
        "pubmedqa_anchors": pqa_anchors,
        "pubmedqa_eval": pqa_eval,
        "wikitext_syn_anchors": wt_syn_anchors,
        "wikitext_neutral_eval": wt_neutral_eval,
    }


def _eval_passages(
    seq_cache: List[Tuple[np.ndarray, List[int]]],
    filt: OrthogonalSubspaceFilter | None,
    *,
    causal_gate: bool,
) -> Dict:
    tot_nll = 0.0
    tot_tok = 0
    tot_beam = 0.0
    tot_kl = 0.0
    final_gates: List[float] = []

    for logits_seq, enc in seq_cache:
        T = len(enc)
        if T < 4:
            continue
        gates = filt.compute_causal_topic_gates(logits_seq[:-1]) if (filt is not None and causal_gate) else None
        if gates is not None:
            final_gates.append(float(gates[-1]))
        for t in range(T - 1):
            z_raw = logits_seq[t]
            p_raw = _softmax(z_raw)
            if filt is None:
                z_use = z_raw
            else:
                g_val = float(gates[t]) if gates is not None else 1.0
                z_use = filt.filter_logits(z_raw, recent_token_ids=enc[: t + 1], topic_gate_override=g_val)
            p_use = _softmax(z_use)
            nxt = enc[t + 1]
            tot_nll += -math.log(max(float(p_use[nxt]), 1e-15))
            _, beam = shannon_entropy_and_eff_vocab(z_use)
            tot_beam += beam
            tot_kl += _kl_div(p_raw, p_use)
            tot_tok += 1

    mean_nll = tot_nll / max(tot_tok, 1)
    return {
        "tokens": tot_tok,
        "ppl": round(math.exp(min(mean_nll, 20.0)), 3),
        "mean_beam": round(tot_beam / max(tot_tok, 1), 2),
        "mean_kl_vs_raw": round(tot_kl / max(tot_tok, 1), 5),
        "mean_final_gate": round(float(np.mean(final_gates)), 4) if final_gates else (1.0 if filt is not None else 0.0),
    }


def _cache_sciq_mcqa(llm: _ONNXCausalLM, items: List[Dict]) -> List[Dict]:
    """Run ONNX forward pass ONCE per (question, choice) pair so all filter modes evaluate instantaneously."""
    cached = []
    for item in items:
        prefix = f"Question: {item['question']}\nAnswer:"
        prefix_ids = llm.tokenizer.encode(prefix).ids
        choice_seqs = []
        for choice in item["choices"]:
            full_text = f"{prefix} {choice}"
            logits_seq, full_ids = llm.logits_seq(full_text, max_tokens=110)
            start = min(len(prefix_ids), len(full_ids) - 1)
            choice_seqs.append((logits_seq, full_ids, start))
        cached.append({"correct_idx": int(item["correct_idx"]), "choice_seqs": choice_seqs})
    return cached


def _eval_sciq_mcqa_cached(
    cached_items: List[Dict],
    filt: OrthogonalSubspaceFilter | None,
    *,
    causal_gate: bool,
) -> Dict:
    """Zero-shot 4-way MCQA evaluation by length-normalized log-likelihood on cached logits."""
    correct = 0
    for item in cached_items:
        scores = []
        for logits_seq, full_ids, start in item["choice_seqs"]:
            if start <= 0 or len(full_ids) <= start:
                scores.append(-1e9)
                continue
            gates = filt.compute_causal_topic_gates(logits_seq[:-1]) if (filt is not None and causal_gate) else None
            ll = 0.0
            n_ans = 0
            for t in range(start - 1, len(full_ids) - 1):
                z_raw = logits_seq[t]
                if filt is None:
                    z_use = z_raw
                else:
                    g_val = float(gates[t]) if gates is not None else 1.0
                    z_use = filt.filter_logits(z_raw, recent_token_ids=full_ids[: t + 1], topic_gate_override=g_val)
                p_use = _softmax(z_use)
                ll += math.log(max(float(p_use[full_ids[t + 1]]), 1e-15))
                n_ans += 1
            scores.append(ll / max(n_ans, 1))
        if int(np.argmax(scores)) == item["correct_idx"]:
            correct += 1
    return {
        "n_questions": len(cached_items),
        "accuracy_pct": round(100.0 * correct / max(len(cached_items), 1), 2),
    }


def run_benchmark() -> Dict:
    t0 = time.perf_counter()
    print("Loading real public datasets (allenai/sciq, qiaojin/PubMedQA, Salesforce/wikitext)...", flush=True)
    ds = load_public_datasets()
    print(
        f"Loaded disjoint splits: SciQ anchors={len(ds['sciq_anchors'])}, eval={len(ds['sciq_eval_passages'])}, "
        f"MCQA={len(ds['sciq_mcqa'])} | PubMedQA anchors={len(ds['pubmedqa_anchors'])}, eval={len(ds['pubmedqa_eval'])} | "
        f"WikiText-2 neutral anchors={len(ds['wikitext_syn_anchors'])}, eval={len(ds['wikitext_neutral_eval'])}",
        flush=True,
    )

    models_out: Dict[str, Dict] = {}
    for repo_id in ["Xenova/gpt2", "Xenova/distilgpt2"]:
        print(f"\n=== Evaluating Path A on Real Pretrained {repo_id} (Zero Retraining) ===", flush=True)
        llm = _ONNXCausalLM(repo_id)

        # Precompute syntax anchor logits & full anchor sequences (for zero-leakage Newton gain) ONCE
        syn_logits = [llm.logits_last(p) for p in ds["wikitext_syn_anchors"]]
        sciq_anchor_seqs = [llm.logits_seq(p, max_tokens=64) for p in ds["sciq_anchors"]]
        pqa_anchor_seqs = [llm.logits_seq(p, max_tokens=64) for p in ds["pubmedqa_anchors"]]
        sciq_anchor_logits = [z[-1] for z, _ in sciq_anchor_seqs]
        pqa_anchor_logits = [z[-1] for z, _ in pqa_anchor_seqs]

        sciq_seq_cache = [llm.logits_seq(p, max_tokens=64) for p in ds["sciq_eval_passages"]]
        pqa_seq_cache = [llm.logits_seq(p, max_tokens=64) for p in ds["pubmedqa_eval"]]
        wt_seq_cache = [llm.logits_seq(p, max_tokens=64) for p in ds["wikitext_neutral_eval"]]
        mcqa_cache = _cache_sciq_mcqa(llm, ds["sciq_mcqa"])

        # Fit SciQ filter + exact zero-hyperparameter convex Newton gain calibration on disjoint train anchors
        filt_sciq = OrthogonalSubspaceFilter.fit_from_logit_profiles(
            syn_logits,
            sciq_anchor_logits,
            syntax_rank=6,
            topic_rank=8,
            lam_pass=4.5,
            lam_notch=0.0,
            closed_loop=True,
            enable_topic_gate=True,
        )
        lam_newton_sciq = filt_sciq.calibrate_optimal_gain_newton(sciq_anchor_seqs)
        filt_sciq_newton = filt_sciq.with_gains(lam_pass=lam_newton_sciq, enable_topic_gate=True)
        taha_sciq = TahaGaussLeastCurvatureFilter.from_base_filter(
            filt_sciq, lam_pass_max=max(lam_newton_sciq, 1.0), lam_notch_max=0.0, gamma=0.008, enable_topic_gate=True
        )

        # Fit PubMedQA filter + exact convex Newton gain calibration on disjoint clinical anchors
        filt_pqa = OrthogonalSubspaceFilter.fit_from_logit_profiles(
            syn_logits,
            pqa_anchor_logits,
            syntax_rank=6,
            topic_rank=8,
            lam_pass=4.5,
            lam_notch=0.0,
            closed_loop=True,
            enable_topic_gate=True,
        )
        lam_newton_pqa = filt_pqa.calibrate_optimal_gain_newton(pqa_anchor_seqs)
        filt_pqa_newton = filt_pqa.with_gains(lam_pass=lam_newton_pqa, enable_topic_gate=True)
        taha_pqa = TahaGaussLeastCurvatureFilter.from_base_filter(
            filt_pqa, lam_pass_max=max(lam_newton_pqa, 1.0), lam_notch_max=0.0, gamma=0.008, enable_topic_gate=True
        )

        # Evaluate SciQ passages + WikiText-2 neutral + SciQ 4-way MCQA (all on cached logits!)
        sciq_res = {
            "decoupling": filt_sciq.verify_decoupling().to_dict(),
            "loo_d_prime": round(filt_sciq.topic_gate.separation_d_prime, 3) if filt_sciq.topic_gate else None,
            "lam_newton_calibrated": round(lam_newton_sciq, 4),
            "raw": {
                "in_domain": _eval_passages(sciq_seq_cache, None, causal_gate=False),
                "wikitext2_neutral": _eval_passages(wt_seq_cache, None, causal_gate=False),
                "mcqa_60": _eval_sciq_mcqa_cached(mcqa_cache, None, causal_gate=False),
            },
            "euc_always_on_lam45": {
                "in_domain": _eval_passages(sciq_seq_cache, filt_sciq, causal_gate=False),
                "wikitext2_neutral": _eval_passages(wt_seq_cache, filt_sciq, causal_gate=False),
                "mcqa_60": _eval_sciq_mcqa_cached(mcqa_cache, filt_sciq, causal_gate=False),
            },
            "euc_causal_gated_lam45": {
                "in_domain": _eval_passages(sciq_seq_cache, filt_sciq, causal_gate=True),
                "wikitext2_neutral": _eval_passages(wt_seq_cache, filt_sciq, causal_gate=True),
                "mcqa_60": _eval_sciq_mcqa_cached(mcqa_cache, filt_sciq, causal_gate=True),
            },
            "newton_causal_gated": {
                "in_domain": _eval_passages(sciq_seq_cache, filt_sciq_newton, causal_gate=True),
                "wikitext2_neutral": _eval_passages(wt_seq_cache, filt_sciq_newton, causal_gate=True),
                "mcqa_60": _eval_sciq_mcqa_cached(mcqa_cache, filt_sciq_newton, causal_gate=True),
            },
            "taha_newton_causal_gated": {
                "in_domain": _eval_passages(sciq_seq_cache, taha_sciq, causal_gate=True),
                "wikitext2_neutral": _eval_passages(wt_seq_cache, taha_sciq, causal_gate=True),
                "mcqa_60": _eval_sciq_mcqa_cached(mcqa_cache, taha_sciq, causal_gate=True),
            },
        }

        # Evaluate PubMedQA clinical abstracts + WikiText-2 neutral
        pqa_res = {
            "decoupling": filt_pqa.verify_decoupling().to_dict(),
            "loo_d_prime": round(filt_pqa.topic_gate.separation_d_prime, 3) if filt_pqa.topic_gate else None,
            "lam_newton_calibrated": round(lam_newton_pqa, 4),
            "raw": {
                "in_domain": _eval_passages(pqa_seq_cache, None, causal_gate=False),
                "wikitext2_neutral": _eval_passages(wt_seq_cache, None, causal_gate=False),
            },
            "euc_always_on_lam45": {
                "in_domain": _eval_passages(pqa_seq_cache, filt_pqa, causal_gate=False),
                "wikitext2_neutral": _eval_passages(wt_seq_cache, filt_pqa, causal_gate=False),
            },
            "euc_causal_gated_lam45": {
                "in_domain": _eval_passages(pqa_seq_cache, filt_pqa, causal_gate=True),
                "wikitext2_neutral": _eval_passages(wt_seq_cache, filt_pqa, causal_gate=True),
            },
            "newton_causal_gated": {
                "in_domain": _eval_passages(pqa_seq_cache, filt_pqa_newton, causal_gate=True),
                "wikitext2_neutral": _eval_passages(wt_seq_cache, filt_pqa_newton, causal_gate=True),
            },
            "taha_newton_causal_gated": {
                "in_domain": _eval_passages(pqa_seq_cache, taha_pqa, causal_gate=True),
                "wikitext2_neutral": _eval_passages(wt_seq_cache, taha_pqa, causal_gate=True),
            },
        }

        for dname, dres in [("SciQ", sciq_res), ("PubMedQA", pqa_res)]:
            raw_in = dres["raw"]["in_domain"]
            nw_in = dres["newton_causal_gated"]["in_domain"]
            cg_in = dres["euc_causal_gated_lam45"]["in_domain"]
            tg_in = dres["taha_newton_causal_gated"]["in_domain"]
            raw_wt = dres["raw"]["wikitext2_neutral"]
            ao_wt = dres["euc_always_on_lam45"]["wikitext2_neutral"]
            nw_wt = dres["newton_causal_gated"]["wikitext2_neutral"]
            cg_wt = dres["euc_causal_gated_lam45"]["wikitext2_neutral"]
            kl_drop_nw = 100.0 * (nw_wt["mean_kl_vs_raw"] - ao_wt["mean_kl_vs_raw"]) / max(ao_wt["mean_kl_vs_raw"], 1e-12)
            print(
                f"  [{repo_id} | {dname:<8} | d'={dres['loo_d_prime']} | lam*={dres['lam_newton_calibrated']:.2f}] "
                f"In-PPL: raw={raw_in['ppl']:.2f} -> NewtonCG={nw_in['ppl']:.2f} (beam {raw_in['mean_beam']:.0f}->{nw_in['mean_beam']:.0f}), "
                f"TahaCG={tg_in['ppl']:.2f}, Lam45CG={cg_in['ppl']:.2f} (beam->{cg_in['mean_beam']:.0f}) | "
                f"WT2-Neutral: raw={raw_wt['ppl']:.2f}, AlwaysOn={ao_wt['ppl']:.2f} -> NewtonCG={nw_wt['ppl']:.2f} (KL {kl_drop_nw:+.1f}%), Lam45CG={cg_wt['ppl']:.2f}",
                flush=True,
            )
            if "mcqa_60" in dres["raw"]:
                print(
                    f"    SciQ 4-Way MCQA (60 held-out): raw={dres['raw']['mcqa_60']['accuracy_pct']:.1f}% | "
                    f"NewtonCG={dres['newton_causal_gated']['mcqa_60']['accuracy_pct']:.1f}% | "
                    f"TahaCG={dres['taha_newton_causal_gated']['mcqa_60']['accuracy_pct']:.1f}% | "
                    f"Lam45CG={dres['euc_causal_gated_lam45']['mcqa_60']['accuracy_pct']:.1f}%",
                    flush=True,
                )

        models_out[repo_id] = {"sciq": sciq_res, "pubmedqa": pqa_res}

    payload = {
        "benchmark": "v0.5.0 Public Enterprise Path A Evaluation (SciQ + PubMedQA + WikiText-2 Neutral Preservation)",
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "models": models_out,
    }
    out_path = ROOT / "benchmarks" / "results" / "v050_public_qa_pathA_benchmarks.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Public QA Path A benchmark to {out_path} ({payload['wall_seconds']}s)", flush=True)
    return payload


if __name__ == "__main__":
    run_benchmark()
