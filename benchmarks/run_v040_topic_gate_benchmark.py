#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Milestone 4A (v0.4.0): Zero-Oracle Orthogonal Energy-Ratio Topic-Gate Benchmark.

Evaluates the prompt-level leave-one-out Fisher LDA topic-gate router `g_topic(prompt) in [0, 1]`
derived strictly from the rank-normalized log-F-ratio between U_top and U_syn (zero dictionaries,
zero oracle, zero test-set peeking) on real pretrained `Xenova/gpt2` (124M, 50,257 BPE vocab).

Compares across all 3 domains (Thermo/HVAC-R, Aerospace/Control, Biomedical/Clinical) +
unrelated general-English neutral prose (original v0.3.1 4-sentence set AND extended 8-sentence set):
  1. raw_gpt2
  2. euclidean_always_on_lam5      (v0.3.0 baseline: degrades unrelated prose!)
  3. euclidean_step_gated_lam5     (stateless single-step g_topic(z_t))
  4. euclidean_causal_gated_lam5   (causal prefix g_topic(z_{0:t}) — zero lookahead!)
  5. euclidean_causal_gated_lam8   (high-gain focus + ringing check!)
  6. taha_gauss_always_on_g008     (v0.3.1 baseline: degrades unrelated prose!)
  7. taha_gauss_causal_gated_g008  (Fisher-Rao Appellian + causal g_topic!)

Writes raw JSON to `benchmarks/results/v040_topic_gate_benchmarks.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from run_wrapper_benchmarks import _PretrainedGPT2
from spin4_transport.subspace_filter import (
    OrthogonalSubspaceFilter,
    TahaGaussLeastCurvatureFilter,
    shannon_entropy_and_eff_vocab,
)


def _eval_sequences(
    seq_list: Sequence[Tuple[np.ndarray, List[int]]],
    flt: OrthogonalSubspaceFilter | None,
    *,
    gate_mode: str = "off",  # "off" | "step" | "causal"
    base_u_syn: np.ndarray | None = None,
) -> Dict[str, float]:
    tot_ce, tot_n, tot_ev, tot_kl, tot_syn_drift = 0.0, 0, 0.0, 0.0, 0.0
    gate_vals: List[float] = []
    for z_seq, ids in seq_list:
        n_steps = len(ids) - 1
        causal_g = flt.compute_causal_topic_gates(z_seq[:n_steps]) if (flt is not None and gate_mode == "causal") else None
        for t in range(n_steps):
            z0 = z_seq[t]
            m0 = np.max(z0)
            e0 = np.exp(z0 - m0)
            p0 = e0 / np.sum(e0)
            if flt is None:
                zf = z0
                pf = p0
                dz = np.zeros_like(z0)
                g_t = 0.0
            else:
                if gate_mode == "off":
                    g_t = 1.0
                elif gate_mode == "step":
                    g_t = flt.topic_gate_score(z0)
                elif gate_mode == "causal":
                    g_t = float(causal_g[t])
                else:
                    raise ValueError(gate_mode)
                zf = flt.filter_logits(z0, recent_token_ids=None, topic_gate_override=g_t)
                dz = zf - z0
                mf = np.max(zf)
                ef = np.exp(zf - mf)
                pf = ef / np.sum(ef)
            gate_vals.append(g_t)
            tot_ce += -math.log(max(float(pf[ids[t + 1]]), 1e-15))
            _, ev = shannon_entropy_and_eff_vocab(zf)
            tot_ev += ev
            kl = float(np.sum(pf * np.log(np.clip(pf, 1e-15, 1.0) / np.clip(p0, 1e-15, 1.0))))
            tot_kl += max(kl, 0.0)
            if base_u_syn is not None:
                mdz = p0 * (dz - float(np.dot(p0, dz)))
                tot_syn_drift += float(np.linalg.norm(base_u_syn.T @ mdz))
            tot_n += 1
    return {
        "ppl": round(math.exp(tot_ce / tot_n), 2),
        "eff_vocab": round(tot_ev / tot_n, 1),
        "kl_nats": round(tot_kl / tot_n, 4),
        "mean_gate": round(float(np.mean(gate_vals)), 4),
        "fisher_syn_drift": round(tot_syn_drift / tot_n, 6),
    }


def _eval_autoregressive_rollout(
    llm: _PretrainedGPT2,
    prompts: Sequence[str],
    flt: OrthogonalSubspaceFilter | None,
    *,
    gate_mode: str = "off",
    gen_len: int = 12,
) -> Dict:
    rep_rates: List[float] = []
    final_gates: List[float] = []
    samples: List[str] = []
    for p_txt in prompts:
        z_prompt, enc_ids = llm.logits_seq(p_txt)
        sum_l = 0.0
        cnt_l = 0
        if flt is not None and gate_mode == "causal":
            for t in range(z_prompt.shape[0]):
                sum_l += flt.log_energy_ratio(z_prompt[t])
                cnt_l += 1
        ids = list(enc_ids)
        gen: List[int] = []
        g_last = 1.0
        for step in range(gen_len):
            zr = z_prompt[-1] if step == 0 else llm.logits_from_ids(ids)
            if flt is None:
                zf = zr
                g_last = 0.0
            else:
                if gate_mode == "off":
                    g_last = 1.0
                elif gate_mode == "step":
                    g_last = flt.topic_gate_score(zr)
                elif gate_mode == "causal":
                    if step > 0:
                        sum_l += flt.log_energy_ratio(zr)
                        cnt_l += 1
                    g_last = flt.topic_gate_score(context_log_f_mean=sum_l / max(cnt_l, 1))
                zf = flt.filter_logits(zr, recent_token_ids=gen, topic_gate_override=g_last)
            nxt = int(np.argmax(zf))
            ids.append(nxt)
            gen.append(nxt)
        rep_rates.append(1.0 - len(set(gen)) / float(len(gen)))
        final_gates.append(g_last)
        samples.append(llm.tokenizer.decode(gen).strip())
    return {
        "mean_rep12": round(float(np.mean(rep_rates)), 2),
        "mean_gate_end": round(float(np.mean(final_gates)), 4),
        "sample_0": samples[0],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run v0.4.0 zero-oracle topic-gate benchmark on GPT-2 124M.")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("[v0.4.0 Milestone 4A] Zero-Oracle LOO Fisher LDA Topic-Gate Router on Real GPT-2 (124M)...", flush=True)
    llm = _PretrainedGPT2(local_files_only=args.offline)

    syntax_prompts = [
        "In general, the result of",
        "Because of this, they went",
        "When she arrived at",
        "It was clear that the",
        "After a few minutes, he",
        "Although it seemed like",
    ]
    syn_logits = [llm.logits(p) for p in syntax_prompts]

    # Exact v0.3.1 neutral-English set (apples-to-apples 91.36 PPL comparison!)
    unrelated_v031 = [
        "The library opened early on Tuesday morning so students could borrow history books before class.",
        "Heavy rain fell across the coastal valley overnight while travelers waited patiently at the station.",
        "Ancient trade routes connected mountain villages with river ports along the northern border.",
        "After walking through the quiet courtyard, she noticed an old wooden clock hanging beside the door.",
    ]
    # Extended unrelated neutral-English set (8 total sentences, disjoint from all 3 domains & stopbands)
    unrelated_ext = unrelated_v031 + [
        "The postman delivered three letters and a brown parcel before noon on Wednesday.",
        "Bright lanterns hung along the narrow stone street as neighbors gathered for the evening walk.",
        "Her younger brother learned to repair old bicycles in the wooden shed behind the house.",
        "Early morning fog lingered above the quiet lake until the first ferry crossed the water.",
    ]
    unrel_v031_seqs = [llm.logits_seq(txt) for txt in unrelated_v031]
    unrel_ext_seqs = [llm.logits_seq(txt) for txt in unrelated_ext]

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
            "in_topic_rollout_prompts": [
                "In the vapor compression loop, the evaporator heat transfer",
                "Raising the compressor discharge pressure causes the saturation",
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
            "in_topic_rollout_prompts": [
                "During supersonic ascent, the feedback controller adjusts the",
                "Unsteady aerodynamic loads couple with wing bending modes to",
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
            "in_topic_rollout_prompts": [
                "In the randomized clinical trial, elevated arterial blood",
                "Monoclonal antibodies selectively bind receptor proteins on",
            ],
        },
    }

    ambig_prompts = [
        "The performance dropped sharply because the",
        "They measured a sudden increase in the",
        "To improve stability, the system adjusts the",
    ]

    domain_out: Dict[str, Dict] = {}
    for dname, ds in domains.items():
        top_z = [llm.logits(p) for p in ds["topic_anchors"]]
        not_z = [llm.logits(p) for p in ds["notch_anchors"]]
        in_seqs = [llm.logits_seq(txt) for txt in ds["eval_in_topic"]]
        off_seqs = [llm.logits_seq(txt) for txt in ds["eval_off_topic"]]

        base = OrthogonalSubspaceFilter.fit_from_logit_profiles(syn_logits, top_z, not_z, enable_topic_gate=True)
        audit = base.verify_decoupling(tol=1e-12)
        gcal = base.topic_gate
        assert gcal is not None, "TopicGateCalibration missing"

        print(
            f"\n  [{dname}] decouple={audit.status} (max_fro={max(audit.u_syn_vs_u_top_fro, audit.u_top_vs_u_not_fro, audit.u_syn_vs_u_not_fro):.2e}) | "
            f"LOO d'={gcal.separation_d_prime:.2f} mid={gcal.midpoint:.3f} slope={gcal.slope:.2f}",
            flush=True,
        )

        # Prompt-level gate audit (exact full-prefix causal g_topic per held-out sentence)
        def _sent_gates(seqs):
            return [round(float(base.compute_causal_topic_gates(zs[: len(ids) - 1])[-1]), 4) for zs, ids in seqs]

        gate_audit = {
            "in_topic_prompt_gates": _sent_gates(in_seqs),
            "off_topic_prompt_gates": _sent_gates(off_seqs),
            "unrelated_v031_prompt_gates": _sent_gates(unrel_v031_seqs),
            "unrelated_ext_prompt_gates": _sent_gates(unrel_ext_seqs),
        }
        print(
            f"    Prompt gates: in={gate_audit['in_topic_prompt_gates']} | off={gate_audit['off_topic_prompt_gates']} | "
            f"unrel_v031={gate_audit['unrelated_v031_prompt_gates']}",
            flush=True,
        )

        euc_lam5 = OrthogonalSubspaceFilter(
            base.U_syn, base.U_top, base.U_not, base.topic_pass_gain, base.notch_stop_gain,
            lam_pass=5.0, lam_notch=4.0, closed_loop=True, h_ref=1.8, k_osc=3.5, k_visc=1.35,
            topic_gate=gcal, enable_topic_gate=True,
        )
        euc_lam8 = OrthogonalSubspaceFilter(
            base.U_syn, base.U_top, base.U_not, base.topic_pass_gain, base.notch_stop_gain,
            lam_pass=8.0, lam_notch=5.0, closed_loop=True, h_ref=1.8, k_osc=3.5, k_visc=1.35,
            topic_gate=gcal, enable_topic_gate=True,
        )
        taha_g008 = TahaGaussLeastCurvatureFilter.from_base_filter(
            base, lam_pass_max=5.0, lam_notch_max=4.0, gamma=0.008, k_visc=1.35, enable_topic_gate=True,
        )

        configs = [
            ("raw_gpt2", None, "off"),
            ("euclidean_always_on_lam5", euc_lam5, "off"),
            ("euclidean_step_gated_lam5", euc_lam5, "step"),
            ("euclidean_causal_gated_lam5", euc_lam5, "causal"),
            ("euclidean_causal_gated_lam8", euc_lam8, "causal"),
            ("taha_gauss_always_on_g008", taha_g008, "off"),
            ("taha_gauss_causal_gated_g008", taha_g008, "causal"),
        ]

        rows = []
        for cname, flt, gmode in configs:
            ev_in = _eval_sequences(in_seqs, flt, gate_mode=gmode, base_u_syn=base.U_syn)
            ev_off = _eval_sequences(off_seqs, flt, gate_mode=gmode, base_u_syn=base.U_syn)
            ev_u4 = _eval_sequences(unrel_v031_seqs, flt, gate_mode=gmode, base_u_syn=base.U_syn)
            ev_u8 = _eval_sequences(unrel_ext_seqs, flt, gate_mode=gmode, base_u_syn=base.U_syn)
            roll_in = _eval_autoregressive_rollout(llm, ds["in_topic_rollout_prompts"], flt, gate_mode=gmode)
            roll_amb = _eval_autoregressive_rollout(llm, ambig_prompts, flt, gate_mode=gmode)
            row = {
                "config": cname,
                "gate_mode": gmode,
                "in_topic": ev_in,
                "off_topic": ev_off,
                "unrelated_v031": ev_u4,
                "unrelated_ext8": ev_u8,
                "rollout_in_topic": roll_in,
                "rollout_ambiguous": roll_amb,
            }
            rows.append(row)
            print(
                f"    {cname:29s} | in={ev_in['ppl']:6.2f} (V={ev_in['eff_vocab']:5.1f}, g={ev_in['mean_gate']:.2f}) | "
                f"unrel4={ev_u4['ppl']:6.2f} (KL={ev_u4['kl_nats']:.3f}, g={ev_u4['mean_gate']:.2f}) | "
                f"unrel8={ev_u8['ppl']:6.2f} | rep12_in={roll_in['mean_rep12']:.2f}",
                flush=True,
            )

        raw = rows[0]
        euc_off = rows[1]
        euc_cg5 = rows[3]
        euc_cg8 = rows[4]
        taha_off = rows[5]
        taha_cg = rows[6]
        domain_out[dname] = {
            "decoupling_audit": audit.to_dict(),
            "topic_gate_calibration": gcal.to_dict(),
            "prompt_gate_audit": gate_audit,
            "configs": rows,
            "summary": {
                "raw_in_ppl": raw["in_topic"]["ppl"],
                "raw_in_beam": raw["in_topic"]["eff_vocab"],
                "raw_unrelated_v031_ppl": raw["unrelated_v031"]["ppl"],
                "raw_unrelated_ext8_ppl": raw["unrelated_ext8"]["ppl"],
                "euc_always_on_unrel_v031_ppl": euc_off["unrelated_v031"]["ppl"],
                "euc_causal_gated_lam5_in_ppl": euc_cg5["in_topic"]["ppl"],
                "euc_causal_gated_lam5_in_delta_pct": round(100.0 * (euc_cg5["in_topic"]["ppl"] - raw["in_topic"]["ppl"]) / raw["in_topic"]["ppl"], 1),
                "euc_causal_gated_lam5_unrel_v031_ppl": euc_cg5["unrelated_v031"]["ppl"],
                "euc_causal_gated_lam5_unrel_v031_delta_pct": round(100.0 * (euc_cg5["unrelated_v031"]["ppl"] - raw["unrelated_v031"]["ppl"]) / raw["unrelated_v031"]["ppl"], 1),
                "euc_causal_gated_lam5_unrel_ext8_ppl": euc_cg5["unrelated_ext8"]["ppl"],
                "euc_causal_gated_lam8_beam_delta_pct": round(100.0 * (euc_cg8["in_topic"]["eff_vocab"] - raw["in_topic"]["eff_vocab"]) / raw["in_topic"]["eff_vocab"], 1),
                "euc_causal_gated_lam8_rep12_in": euc_cg8["rollout_in_topic"]["mean_rep12"],
                "taha_always_on_unrel_v031_ppl": taha_off["unrelated_v031"]["ppl"],
                "taha_causal_gated_unrel_v031_ppl": taha_cg["unrelated_v031"]["ppl"],
                "taha_causal_gated_in_ppl": taha_cg["in_topic"]["ppl"],
                "euc_unrel_kl_reduction_pct": round(
                    100.0 * (euc_off["unrelated_v031"]["kl_nats"] - euc_cg5["unrelated_v031"]["kl_nats"])
                    / max(euc_off["unrelated_v031"]["kl_nats"], 1e-9),
                    1,
                ),
                "taha_unrel_kl_reduction_pct": round(
                    100.0 * (taha_off["unrelated_v031"]["kl_nats"] - taha_cg["unrelated_v031"]["kl_nats"])
                    / max(taha_off["unrelated_v031"]["kl_nats"], 1e-9),
                    1,
                ),
            },
        }

    payload = {
        "version": "0.4.0",
        "model": "Xenova/gpt2 (124M, 50,257 BPE vocab, zero retraining)",
        "method": "Leave-one-out Fisher LDA on rank-normalized orthogonal subspace log-F-ratio log((||U_top^T z_hat||^2 / r_top) / (||U_syn^T z_hat||^2 / r_syn))",
        "domains": domain_out,
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    out = ROOT / "benchmarks" / "results" / "v040_topic_gate_benchmarks.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved v0.4.0 topic-gate benchmark to {out} in {payload['total_wall_s']}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
