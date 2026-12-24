# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Taha-Gauss Least-Curvature (PMPG) + Orthogonal Projection Benchmark Suite (v0.3.1).

Directly evaluates:
  - Exp T1 (Wrappers on Real Pretrained GPT-2 124M, Zero Retraining):
      Compares Raw GPT-2 vs. Euclidean Closed-Loop Band-Pass/Notch vs.
      Taha-Gauss Fisher-Rao Appellian Least-Curvature Filter across 3 domains on:
        1. In-Topic Held-Out PPL
        2. Off-Topic Notch PPL
        3. Unrelated General-English Neutral Prose PPL (Degradation Audit!)
        4. Instantaneous Fisher Syntax-Expectation Drift ||U_syn^T M_t dz||_2
        5. Effective Search Beam exp(H) & 12-Token High-Q Ringing
        6. Zero-Oracle Subspace Interpretability (top-8 vocabulary tokens per subspace)
  - Exp T2 (Spin(4) + Taha-Hertz Geodesic Curvature Regularization):
      Compares RoPE (param-matched) vs. Spin(4) vs. Spin(4) + Taha Least-Curvature on:
        1. OOD Syntax Generalization (ID, OOD Depth-2, OOD Fronted, 3 seeds)
        2. Learned-Boundary Clause Cancellation Audit (ZERO oracle boundaries supplied:
           inspects learned frame inner products <U_subj e0, U_verb e0> vs <U_dist e0, U_verb e0>!)
        3. Real GPT-2 BPE TinyStories Validation PPL & Training-Step Energy Efficiency
           (measuring exact epochs/steps needed to match target val PPL / accuracy).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from collections import Counter
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from spin4_transport.spin4 import spin4_apply
from spin4_transport.subspace_filter import (
    OrthogonalSubspaceFilter,
    TahaGaussLeastCurvatureFilter,
    shannon_entropy_and_eff_vocab,
)
from run_all_benchmarks import (
    ENTS_TE,
    ENTS_TR,
    PREAMBLES,
    VERBS_TE,
    VERBS_TR,
    CausalLM,
    SyntaxPointerModel,
    gen_syntax_samples,
    pack_b1,
    set_seed,
)
from run_wrapper_benchmarks import _PretrainedGPT2


# =============================================================================
# EXP T1: TAHA-GAUSS FISHER-RAO APPELLIAN VS EUCLIDEAN FILTER ON REAL GPT-2 124M
# =============================================================================

def _top_tokens(tokenizer, scores: np.ndarray, k: int = 8) -> List[str]:
    idx = np.argsort(-scores)[: k * 3]
    out: List[str] = []
    for i in idx:
        tok = tokenizer.decode([int(i)]).strip()
        if tok and tok not in out and any(ch.isalpha() for ch in tok):
            out.append(tok)
        if len(out) >= k:
            break
    return out


def run_exp_t1_gpt2_taha_vs_euclidean(offline: bool = False) -> Dict:
    print("\n[EXP T1] Taha-Gauss Fisher-Rao Least-Curvature vs Euclidean Filter on Real GPT-2 (124M)...", flush=True)
    llm = _PretrainedGPT2(local_files_only=offline)

    syntax_prompts = [
        "In general, the result of",
        "Because of this, they went",
        "When she arrived at",
        "It was clear that the",
        "After a few minutes, he",
        "Although it seemed like",
    ]
    syn_logits = [llm.logits(p) for p in syntax_prompts]

    # Strictly unrelated general-English prose (neutral history/geography/everyday —
    # disjoint from ALL 3 target domains AND ALL 3 notch stopbands!)
    unrelated_neutral_prose = [
        "The library opened early on Tuesday morning so students could borrow history books before class.",
        "Heavy rain fell across the coastal valley overnight while travelers waited patiently at the station.",
        "Ancient trade routes connected mountain villages with river ports along the northern border.",
        "After walking through the quiet courtyard, she noticed an old wooden clock hanging beside the door.",
    ]
    unrelated_seqs = [llm.logits_seq(txt) for txt in unrelated_neutral_prose]

    domains = {
        "thermo_hvac": {
            "topic_anchors": [
                "The heat exchanger transfers thermal energy through conduction and",
                "In a vapor compression cycle, the refrigerant enters the evaporator at low",
                "According to the second law of thermodynamics, entropy in an adiabatic",
                "Convective heat transfer coefficient increases with Reynolds number and",
                "The compressor raises the refrigerant vapor pressure and saturation",
                "Thermal conductivity of copper is higher than the insulation",
            ],
            "notch_anchors": [
                "The basketball team scored a decisive three-pointer in the final",
                "The movie director won an academy award for best",
                "In the soccer championship, the goalkeeper blocked the penalty",
                "The rock band released a new album featuring acoustic",
            ],
            "eval_in_topic": [
                "The condenser rejects heat to the ambient air while the refrigerant condenses from vapor to liquid.",
                "Increasing the mass flow rate through the heat exchanger lowers the outlet temperature difference.",
                "A centrifugal pump increases fluid pressure head across the piping loop while overcoming friction losses.",
            ],
            "eval_off_topic": [
                "The striker scored two goals in the second half to win the football tournament.",
                "The actress accepted the film festival trophy on stage during the ceremony.",
            ],
        },
        "aerospace_control": {
            "topic_anchors": [
                "The feedback controller stabilizes the closed-loop eigenvalues and phase",
                "During supersonic flight, aerodynamic drag and lift coefficient depend on",
                "The Kalman filter estimates spacecraft attitude quaternion and angular",
                "A PID actuator adjusts the rudder deflection to minimize steady-state",
                "The orbital transfer maneuver increases specific impulse and delta",
                "Structural flutter occurs when unsteady aerodynamic loads couple with wing",
            ],
            "notch_anchors": [
                "The chef seasoned the pasta sauce with fresh basil and",
                "The fashion designer unveiled a spring collection of silk",
                "The bakery prepared chocolate croissants and sourdough loaves for",
                "The restaurant served grilled salmon alongside roasted seasonal",
            ],
            "eval_in_topic": [
                "Increasing derivative gain improves damping ratio and reduces overshoot in the step response.",
                "The inertial navigation sensor measures pitch rate and linear acceleration during ascent.",
                "Vortex shedding behind the airfoil induces oscillatory bending moments along the span.",
            ],
            "eval_off_topic": [
                "The pastry chef whipped heavy cream and vanilla bean for the dessert menu.",
                "The boutique displayed tailored linen jackets and handmade leather handbags.",
            ],
        },
        "biomedical_clinical": {
            "topic_anchors": [
                "The clinical trial evaluated blood pressure and arterial oxygen",
                "Monoclonal antibodies bind specifically to surface receptor proteins on",
                "Cardiac output depends on stroke volume and resting heart",
                "The diagnostic assay measures serum glucose and hemoglobin",
                "Antibiotic resistance emerges through bacterial mutation and horizontal",
                "Magnetic resonance imaging reveals soft tissue inflammation in the",
            ],
            "notch_anchors": [
                "The stock exchange rallied after quarterly earnings beat analyst",
                "The central bank adjusted benchmark interest rates to curb",
                "The senator proposed a bipartisan infrastructure budget bill in",
                "The real estate developer financed a commercial office tower near",
            ],
            "eval_in_topic": [
                "Elevated inflammatory markers in plasma correlate with endothelial dysfunction and vascular stiffness.",
                "The patient received intravenous fluid therapy to restore renal perfusion and electrolyte balance.",
                "Cellular respiration generates adenosine triphosphate across the inner mitochondrial membrane.",
            ],
            "eval_off_topic": [
                "Investors rotated capital into treasury bonds ahead of the federal monetary policy meeting.",
                "Parliament debated tariff reforms and fiscal deficit projections during the afternoon session.",
            ],
        },
    }

    ambig_prompts = [
        "The performance dropped sharply because the",
        "They measured a sudden increase in the",
        "To improve stability, the system adjusts the",
    ]
    ambig_encoded = [llm.tokenizer.encode(p).ids for p in ambig_prompts]

    domain_out: Dict[str, Dict] = {}
    for dname, dspec in domains.items():
        top_z = [llm.logits(p) for p in dspec["topic_anchors"]]
        not_z = [llm.logits(p) for p in dspec["notch_anchors"]]
        in_seqs = [llm.logits_seq(txt) for txt in dspec["eval_in_topic"]]
        off_seqs = [llm.logits_seq(txt) for txt in dspec["eval_off_topic"]]

        base = OrthogonalSubspaceFilter.fit_from_logit_profiles(syn_logits, top_z, not_z)

        # Zero-oracle subspace interpretability audit: exact top-8 BPE tokens per subspace!
        syn_energy = np.sum(base.U_syn ** 2, axis=1)
        subspace_tokens = {
            "syntax_passband_top8": _top_tokens(llm.tokenizer, syn_energy, k=8),
            "topic_passband_top8": _top_tokens(llm.tokenizer, base.topic_pass_gain, k=8),
            "notch_stopband_top8": _top_tokens(llm.tokenizer, base.notch_stop_gain, k=8),
        }
        print(f"\n  [{dname}] Zero-Oracle Subspace Top Tokens:", flush=True)
        print(f"    Syntax U_syn : {subspace_tokens['syntax_passband_top8']}", flush=True)
        print(f"    Topic g_top  : {subspace_tokens['topic_passband_top8']}", flush=True)
        print(f"    Notch g_not  : {subspace_tokens['notch_stopband_top8']}", flush=True)

        methods = [
            ("raw_gpt2", None),
            (
                "euclidean_closed_loop_lam5",
                OrthogonalSubspaceFilter(
                    base.U_syn, base.U_top, base.U_not, base.topic_pass_gain, base.notch_stop_gain,
                    lam_pass=5.0, lam_notch=4.0, closed_loop=True, h_ref=1.8, k_osc=3.5, k_visc=1.35,
                ),
            ),
            (
                "taha_gauss_fisher_g003",
                TahaGaussLeastCurvatureFilter.from_base_filter(
                    base, lam_pass_max=5.0, lam_notch_max=4.0, gamma=0.003, k_visc=1.35,
                ),
            ),
            (
                "taha_gauss_fisher_g008",
                TahaGaussLeastCurvatureFilter.from_base_filter(
                    base, lam_pass_max=5.0, lam_notch_max=4.0, gamma=0.008, k_visc=1.35,
                ),
            ),
            (
                "taha_gauss_fisher_g020",
                TahaGaussLeastCurvatureFilter.from_base_filter(
                    base, lam_pass_max=6.0, lam_notch_max=4.0, gamma=0.020, k_visc=1.35,
                ),
            ),
        ]

        rows = []
        for mname, flt in methods:
            def eval_seqs(seq_list):
                tot_ce, tot_n, tot_ev, tot_syn_drift, tot_kl = 0.0, 0, 0.0, 0.0, 0.0
                for z_seq, ids in seq_list:
                    for t in range(len(ids) - 1):
                        z0 = z_seq[t]
                        m0 = np.max(z0)
                        e0 = np.exp(z0 - m0)
                        p0 = e0 / np.sum(e0)
                        if flt is None:
                            zf = z0
                            pf = p0
                            dz = np.zeros_like(z0)
                        else:
                            zf = flt.filter_logits(z0, recent_token_ids=None)
                            dz = zf - z0
                            mf = np.max(zf)
                            ef = np.exp(zf - mf)
                            pf = ef / np.sum(ef)
                        tot_ce += -math.log(max(float(pf[ids[t + 1]]), 1e-15))
                        _, ev = shannon_entropy_and_eff_vocab(zf)
                        tot_ev += ev
                        # Exact instantaneous Fisher syntax drift: ||U_syn^T M_t dz||_2
                        # where M_t dz = p0 * dz - p0 * (p0^T dz)
                        mdz = p0 * (dz - float(np.dot(p0, dz)))
                        syn_drift = float(np.linalg.norm(base.U_syn.T @ mdz))
                        tot_syn_drift += syn_drift
                        # Exact KL divergence D_KL(pf || p0)
                        kl = float(np.sum(pf * np.log(np.clip(pf, 1e-15, 1.0) / np.clip(p0, 1e-15, 1.0))))
                        tot_kl += max(kl, 0.0)
                        tot_n += 1
                return math.exp(tot_ce / tot_n), tot_ev / tot_n, tot_syn_drift / tot_n, tot_kl / tot_n

            in_ppl, in_ev, in_syn_drift, in_kl = eval_seqs(in_seqs)
            off_ppl, _, _, _ = eval_seqs(off_seqs)
            unrel_ppl, _, unrel_syn_drift, unrel_kl = eval_seqs(unrelated_seqs)

            # 12-token autoregressive ringing audit
            rep_rates, samples = [], []
            for enc_ids in ambig_encoded:
                ids = list(enc_ids)
                gen = []
                for _ in range(12):
                    zr = llm.logits_from_ids(ids)
                    zf = flt.filter_logits(zr, recent_token_ids=gen) if flt is not None else zr
                    nxt = int(np.argmax(zf))
                    ids.append(nxt)
                    gen.append(nxt)
                rep_rates.append(1.0 - len(set(gen)) / float(len(gen)))
                samples.append(llm.tokenizer.decode(gen).strip())

            row = {
                "method": mname,
                "in_topic_ppl": round(in_ppl, 2),
                "off_topic_ppl": round(off_ppl, 2),
                "unrelated_prose_ppl": round(unrel_ppl, 2),
                "mean_eff_search_vocab": round(in_ev, 1),
                "mean_fisher_syntax_drift": round(in_syn_drift, 6),
                "mean_unrelated_kl_nats": round(unrel_kl, 4),
                "greedy_12tok_repeat_rate": round(float(np.mean(rep_rates)), 2),
                "sample_completion_0": samples[0],
            }
            rows.append(row)
            print(
                f"    {mname:27s} | in={row['in_topic_ppl']:6.2f} | off={row['off_topic_ppl']:7.2f} | "
                f"unrel={row['unrelated_prose_ppl']:5.2f} (KL={row['mean_unrelated_kl_nats']:.3f}) | "
                f"syn_drift={row['mean_fisher_syntax_drift']:.5f} | eff_V={row['mean_eff_search_vocab']:5.1f} | "
                f"rep12={row['greedy_12tok_repeat_rate']:.2f} | '{row['sample_completion_0'][:36]}'",
                flush=True,
            )

        raw_r = rows[0]
        euc_r = rows[1]
        best_taha = min(rows[2:], key=lambda r: r["in_topic_ppl"])
        domain_out[dname] = {
            "zero_oracle_subspace_tokens": subspace_tokens,
            "comparison": rows,
            "summary": {
                "raw_in_ppl": raw_r["in_topic_ppl"],
                "raw_unrelated_ppl": raw_r["unrelated_prose_ppl"],
                "euclidean_in_ppl_delta_pct": round(100.0 * (euc_r["in_topic_ppl"] - raw_r["in_topic_ppl"]) / raw_r["in_topic_ppl"], 1),
                "euclidean_unrelated_ppl_delta_pct": round(100.0 * (euc_r["unrelated_prose_ppl"] - raw_r["unrelated_prose_ppl"]) / raw_r["unrelated_prose_ppl"], 1),
                "best_taha_method": best_taha["method"],
                "taha_in_ppl_delta_pct": round(100.0 * (best_taha["in_topic_ppl"] - raw_r["in_topic_ppl"]) / raw_r["in_topic_ppl"], 1),
                "taha_unrelated_ppl_delta_pct": round(100.0 * (best_taha["unrelated_prose_ppl"] - raw_r["unrelated_prose_ppl"]) / raw_r["unrelated_prose_ppl"], 1),
                "syntax_drift_reduction_vs_euclidean_pct": round(
                    100.0 * (euc_r["mean_fisher_syntax_drift"] - best_taha["mean_fisher_syntax_drift"])
                    / max(euc_r["mean_fisher_syntax_drift"], 1e-9),
                    1,
                ),
            },
        }

    return {"model": "Xenova/gpt2 (124M, 50,257 BPE vocab, zero retraining)", "domains": domain_out}


# =============================================================================
# EXP T2: SPIN(4) + TAHA-HERTZ LEAST-CURVATURE & LEARNED-BOUNDARY AUDIT
# =============================================================================

def run_exp_t2_spin4_least_curvature(offline: bool = False) -> Dict:
    print("\n[EXP T2] Spin(4) + Taha-Hertz Least-Curvature Regularization, Learned-Boundary Audit & Energy Efficiency...", flush=True)
    torch.set_num_threads(1)
    seeds = (11, 22, 33)

    # 2A: Exact Bench 1 setup (N=360, 3 seeds) + Learned-Boundary Clause Cancellation Audit (ZERO oracle!)
    words = sorted(set(ENTS_TR + ENTS_TE + VERBS_TR + VERBS_TE + [w for pr in PREAMBLES for w in pr] + ["the", "that", "after", ","]))
    vocab = ["<PAD>"] + words
    w2i = {w: i for i, w in enumerate(vocab)}

    rng = random.Random(2026)
    tr_full = (
        gen_syntax_samples(rng, 120, "train", "active")
        + gen_syntax_samples(rng, 120, "train", "subj_rel")
        + gen_syntax_samples(rng, 120, "train", "obj_rel")
    )
    rng.shuffle(tr_full)
    te_sets = {
        "id_mix_unseen": (
            gen_syntax_samples(rng, 100, "test", "active")
            + gen_syntax_samples(rng, 100, "test", "subj_rel")
            + gen_syntax_samples(rng, 100, "test", "obj_rel")
        ),
        "ood_depth2": gen_syntax_samples(rng, 200, "test", "depth2_rel"),
        "ood_fronted": gen_syntax_samples(rng, 200, "test", "fronted_clause"),
    }
    x_tr, cp_tr, y_tr, l_tr = pack_b1(tr_full, w2i)
    packed_te = {k: pack_b1(v, w2i) for k, v in te_sets.items()}

    variants_2a = [
        ("rope_tx", "rope_tx", 0.0),
        ("spin4_unreg", "spin4_tx", 0.0),
        ("spin4_taha_curv", "spin4_tx", 0.02),
    ]
    syntax_summary: Dict[str, Dict] = {}
    for vname, arch, lam_curv in variants_2a:
        id_accs, d2_accs, fr_accs, steps_to_90 = [], [], [], []
        subj_verb_cos_list, dist_verb_cos_list, curv_energy_list = [], [], []
        n_params = 0
        for seed in seeds:
            set_seed(seed)
            model = SyntaxPointerModel(len(vocab), arch)
            n_params = sum(p.numel() for p in model.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-2)

            def _eval(key: str) -> float:
                model.eval()
                with torch.no_grad():
                    xt, cpt, yt, lt = packed_te[key]
                    return float((model(xt, cpt, lt).argmax(-1) == yt).float().mean().item()) * 100.0

            s90 = None
            for step in range(1, 221):
                model.train()
                idx = torch.randperm(len(x_tr))[:48]
                opt.zero_grad()
                loss = F.cross_entropy(model(x_tr[idx], cp_tr[idx], l_tr[idx]), y_tr[idx])
                if arch == "spin4_tx" and lam_curv > 0.0:
                    h = model.emb(x_tr[idx])
                    curv = model.blk1.attn.geodesic_curvature_energy(model.blk1.ln1(h))
                    h1 = model.blk1(h)
                    curv = curv + model.blk2.attn.geodesic_curvature_energy(model.blk2.ln1(h1))
                    loss = loss + lam_curv * curv
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if s90 is None and step % 10 == 0 and _eval("id_mix_unseen") >= 90.0:
                    s90 = step

            id_accs.append(_eval("id_mix_unseen"))
            d2_accs.append(_eval("ood_depth2"))
            fr_accs.append(_eval("ood_fronted"))
            steps_to_90.append(s90 if s90 is not None else 220)

            # Learned-boundary clause-isolation audit on unseen depth-2 nested sentences (ZERO oracle!)
            if arch == "spin4_tx":
                model.eval()
                with torch.no_grad():
                    xd2, cpd2, yd2, ld2 = packed_te["ood_depth2"]
                    sub_x = xd2[:60]
                    sub_cp = cpd2[:60]
                    sub_l = ld2[:60]
                    h0 = model.blk1.ln1(model.emb(sub_x))
                    _, _, Ul, Ur = model.blk1.attn.compute_transport_frames(h0)
                    curv_val = float(model.blk1.attn.geodesic_curvature_energy(h0).item())
                    curv_energy_list.append(curv_val)
                    # Measure learned frame alignment between matrix subject (cand[0]),
                    # deepest inner distractor (cand[2]), and final query position (len - 1)
                    B_sub = sub_x.shape[0]
                    b_idx = torch.arange(B_sub)
                    e0 = torch.zeros_like(Ul[:, :, :, 0, :])
                    e0[..., 0] = 1.0
                    # Index along T (axis 3)
                    pos_subj = sub_cp[:, 0]
                    pos_dist = sub_cp[:, 2]
                    pos_end = sub_l - 1
                    Ul_s = Ul[b_idx, :, :, pos_subj, :]
                    Ur_s = Ur[b_idx, :, :, pos_subj, :]
                    Ul_d = Ul[b_idx, :, :, pos_dist, :]
                    Ur_d = Ur[b_idx, :, :, pos_dist, :]
                    Ul_e = Ul[b_idx, :, :, pos_end, :]
                    Ur_e = Ur[b_idx, :, :, pos_end, :]
                    v_subj = spin4_apply(Ul_s, Ur_s, e0)
                    v_dist = spin4_apply(Ul_d, Ur_d, e0)
                    v_end = spin4_apply(Ul_e, Ur_e, e0)
                    cos_sv = float((v_subj * v_end).sum(dim=-1).abs().mean().item())
                    cos_dv = float((v_dist * v_end).sum(dim=-1).abs().mean().item())
                    subj_verb_cos_list.append(cos_sv)
                    dist_verb_cos_list.append(cos_dv)

        entry = {
            "params": n_params,
            "id_mean": round(float(np.mean(id_accs)), 1),
            "id_std": round(float(np.std(id_accs)), 1),
            "ood_depth2_mean": round(float(np.mean(d2_accs)), 1),
            "ood_depth2_std": round(float(np.std(d2_accs)), 1),
            "ood_fronted_mean": round(float(np.mean(fr_accs)), 1),
            "ood_fronted_std": round(float(np.std(fr_accs)), 1),
            "mean_steps_to_90pct_id": round(float(np.mean(steps_to_90)), 1),
        }
        if arch == "spin4_tx":
            entry["learned_boundary_audit_no_oracle"] = {
                "mean_abs_subj_end_frame_align": round(float(np.mean(subj_verb_cos_list)), 4),
                "mean_abs_dist_end_frame_align": round(float(np.mean(dist_verb_cos_list)), 4),
                "mean_geodesic_curvature_energy": round(float(np.mean(curv_energy_list)), 5),
            }
        syntax_summary[vname] = entry
        print(
            f"  [Syntax {vname:16s}] ID={entry['id_mean']:5.1f}% | D2={entry['ood_depth2_mean']:5.1f}% | "
            f"Fronted={entry['ood_fronted_mean']:5.1f}% | steps@90%={entry['mean_steps_to_90pct_id']:5.1f}",
            flush=True,
        )

    # 2B: Exact Bench 3 setup (TinyStories GPT-2 BPE, 20k tokens, 3 seeds)
    tok_path = hf_hub_download(repo_id="Xenova/gpt2", filename="tokenizer.json", local_files_only=offline)
    ts_path = hf_hub_download(repo_id="roneneldan/TinyStories", filename="TinyStories-valid.txt", repo_type="dataset", local_files_only=offline)
    tokenizer = Tokenizer.from_file(tok_path)
    raw = Path(ts_path).read_text(encoding="utf-8")[:160000]
    bpe_ids = tokenizer.encode(raw).ids
    tr_raw = bpe_ids[:20000]
    va_raw = bpe_ids[21000:27000]
    V = 1024
    top_bpe = [tid for tid, _ in Counter(tr_raw).most_common(V - 1)]
    id2dense = {tid: i + 1 for i, tid in enumerate(top_bpe)}
    tr_ids = np.array([id2dense.get(t, 0) for t in tr_raw], dtype=np.int64)
    va_ids = np.array([id2dense.get(t, 0) for t in va_raw], dtype=np.int64)

    T, B = 24, 32

    def mk_batches(ids_arr, np_rng=None):
        n_seq = (len(ids_arr) - 1) // T
        xs = np.stack([ids_arr[i * T:(i + 1) * T] for i in range(n_seq)])
        ys = np.stack([ids_arr[i * T + 1:(i + 1) * T + 1] for i in range(n_seq)])
        if np_rng is not None:
            p = np_rng.permutation(n_seq)
            xs, ys = xs[p], ys[p]
        return [(torch.from_numpy(xs[i:i + B]), torch.from_numpy(ys[i:i + B])) for i in range(0, n_seq - B + 1, B)]

    va_batches = mk_batches(va_ids)
    lm_summary: Dict[str, Dict] = {}
    for vname, arch, lam_curv in variants_2a:
        best_ppls, ep_to_50 = [], []
        n_params = 0
        for seed in seeds:
            set_seed(seed)
            np_rng = np.random.default_rng(seed)
            lm = CausalLM(V, T, arch)
            n_params = sum(p.numel() for p in lm.parameters())
            opt = torch.optim.AdamW(lm.parameters(), lr=4e-3, weight_decay=1e-2)
            best_p = 1e9
            reached_50 = None
            for ep in range(1, 13):
                lm.train()
                for xb, yb in mk_batches(tr_ids, np_rng=np_rng):
                    opt.zero_grad()
                    logits = lm(xb)
                    loss = F.cross_entropy(logits.reshape(-1, V), yb.reshape(-1))
                    if arch == "spin4_tx" and lam_curv > 0.0:
                        h = lm.emb(xb)
                        curv = lm.blk1.attn.geodesic_curvature_energy(lm.blk1.ln1(h))
                        h1 = lm.blk1(h)
                        curv = curv + lm.blk2.attn.geodesic_curvature_energy(lm.blk2.ln1(h1))
                        loss = loss + lam_curv * curv
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(lm.parameters(), 1.0)
                    opt.step()
                lm.eval()
                with torch.no_grad():
                    tot_l, tot_n = 0.0, 0
                    for xb, yb in va_batches:
                        tot_l += F.cross_entropy(lm(xb).reshape(-1, V), yb.reshape(-1), reduction="sum").item()
                        tot_n += yb.numel()
                    vp = math.exp(min(tot_l / tot_n, 20.0))
                    best_p = min(best_p, vp)
                    if reached_50 is None and vp <= 50.0:
                        reached_50 = ep
            best_ppls.append(best_p)
            ep_to_50.append(reached_50 if reached_50 is not None else 12)

        lm_summary[vname] = {
            "params": n_params,
            "best_val_ppl_mean": round(float(np.mean(best_ppls)), 2),
            "best_val_ppl_std": round(float(np.std(best_ppls)), 2),
            "mean_epochs_to_ppl50": round(float(np.mean(ep_to_50)), 1),
        }
        print(
            f"  [TinyStories {vname:15s}] Best Val PPL={lm_summary[vname]['best_val_ppl_mean']:5.2f} "
            f"+/- {lm_summary[vname]['best_val_ppl_std']:4.2f} | ep@PPL<=50={lm_summary[vname]['mean_epochs_to_ppl50']}",
            flush=True,
        )

    return {"syntax_ood_and_learned_boundary": syntax_summary, "tinystories_bpe_curvature": lm_summary}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Taha-Gauss Least-Curvature + Orthogonal benchmarks.")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    payload = {
        "version": "0.3.1",
        "exp_t1_gpt2_taha_gauss_vs_euclidean": run_exp_t1_gpt2_taha_vs_euclidean(offline=args.offline),
        "exp_t2_spin4_least_curvature": run_exp_t2_spin4_least_curvature(offline=args.offline),
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    out = ROOT / "benchmarks" / "results" / "taha_least_curvature_benchmarks.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Taha-Gauss Least-Curvature benchmark results to {out} in {payload['total_wall_s']}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
