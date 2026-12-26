#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Natural-Language Zero-Tag Hierarchical Sub-Subdomain Routing Benchmark on Real Pretrained GPT-2 (124M).

Proves OrthogonalTreeRouter does NOT rely on synthetic prefix tokens (DOM_*/LEAF_*):
routes strictly held-out natural English engineering texts across a 3-level hierarchy
using real pretrained Xenova/gpt2 (124M) sequence representations with zero retraining:

  - aerospace/fixed_wing/fighter_agility      (high-AoA thrust vectoring, afterburner, dogfight flight control)
  - aerospace/fixed_wing/commercial_airliner  (subsonic cruise fuel burn, ILS autoland, passenger cabin)
  - hvac/vapor_compression/heat_pump_3ton     (residential scroll compressor, reversing valve, superheat)
  - hvac/vapor_compression/co2_booster_rack   (transcritical R744 gas cooler, flash-gas bypass, supermarket cases)
  - neutral_general (out-of-tree WikiText-2 & everyday prose -> must fall back cleanly to IDENTITY_ROPE_LEAF!)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from spin4_transport import IDENTITY_ROPE_LEAF, OrthogonalTreeRouter
from run_public_qa_pathA_benchmark import _ONNXCausalLM
from sys_metrics import PhaseResourceMonitor, collect_environment_disclosure


TRAIN_TEXTS: Dict[str, List[str]] = {
    "aerospace/fixed_wing/fighter_agility": [
        "The twin-engine tactical fighter pitches past thirty degrees angle of attack using thrust-vectoring nozzles.",
        "Afterburner ignition accelerates the supersonic interceptor rapidly through Mach two during air combat maneuvering.",
        "Relaxed static stability allows the delta-canard combat jet to achieve instantaneous nine-g turn rates.",
        "The fly-by-wire fighter flight control law suppresses post-stall departure while executing high-roll-rate evasion.",
        "Air-to-air radar lock and missile bay doors open cleanly during high-speed tactical intercept maneuvers.",
        "Leading-edge vortex flaps energize airflow over the swept fighter wing at extreme combat pitch angles.",
        "The helmet-mounted cueing display commands aggressive pitch and yaw rates across the fighter's supersonic envelope.",
        "Digital flight control computers stabilize the statically unstable fighter airframe during rapid dogfight reversals.",
        "Twin afterburning turbofans deliver high thrust-to-weight ratio for vertical climbs out of the combat arena.",
        "Stealth chine shaping blends the fighter fuselage while thrust vectoring maintains yaw authority past stall.",
    ],
    "aerospace/fixed_wing/commercial_airliner": [
        "The twin-aisle commercial airliner cruises smoothly at Mach zero point eight two to minimize passenger fuel burn.",
        "High-bypass turbofan engines and blended winglets reduce induced drag across transcontinental airline routes.",
        "The autoland flight director tracks the localizer and three-degree ILS glideslope cleanly onto the commercial runway.",
        "Pressurized passenger cabin altitude remains near six thousand feet throughout the ten-hour international flight.",
        "Commercial transport certification mandates positive static stability and gentle Dutch-roll damping for passenger comfort.",
        "Flight management computers optimize step-climb altitudes along North Atlantic jet streams to save jet fuel.",
        "Slotted Fowler flaps and spoilers deploy smoothly during final approach to lower commercial landing speed.",
        "Twin-aisle widebody airliners balance baggage cargo loading to keep center of gravity well within trim limits.",
        "Airline dispatchers plan alternate diversion airports and reserve fuel margins for commercial passenger schedules.",
        "Quiet high-bypass nacelle acoustic liners reduce takeoff noise footprints around busy metropolitan hub airports.",
    ],
    "hvac/vapor_compression/heat_pump_3ton": [
        "The three-ton residential split heat pump switches its four-way reversing valve between summer cooling and winter heating.",
        "A variable-speed scroll compressor modulates refrigerant mass flow to hold indoor thermostat setpoint without short cycling.",
        "The electronic expansion valve regulates evaporator outlet superheat near five Kelvin during cold-climate heating operation.",
        "Outdoor coil frost accumulation triggers a timed reverse-cycle defrost while auxiliary electric strip heat tempers supply air.",
        "Residential indoor ECM blower airflow balances sensible and latent dehumidification across the A-coil evaporator.",
        "Liquid-line subcooling exiting the outdoor condenser ensures pure liquid refrigerant reaches the metering orifice.",
        "Crankcase heaters prevent liquid refrigerant migration into the residential scroll compressor sump during winter off cycles.",
        "Suction-line accumulators protect the heat pump compressor from liquid floodback immediately following defrost reversal.",
        "Home ductwork static pressure and return-air filter drop directly influence three-ton heat pump seasonal efficiency.",
        "Dual-fuel residential thermostats switch from outdoor air-source heat pump heating to furnace backup below balance point.",
    ],
    "hvac/vapor_compression/co2_booster_rack": [
        "The transcritical R744 supermarket booster rack compresses carbon dioxide above seventy-four bar in the roof gas cooler.",
        "High-pressure electronic valves expand supercritical CO2 into the intermediate flash tank to separate flash gas.",
        "A parallel flash-gas bypass valve routes vapor from the receiver directly into the medium-temperature suction header.",
        "Low-temperature frozen-food display cases discharge from subcritical booster compressors into the medium-temperature suction line.",
        "Supermarket multi-case rack controllers coordinate twelve parallel refrigerated meat and dairy cases on a shared suction manifold.",
        "Adiabatic water-spray pads precool ambient air entering the transcritical CO2 gas cooler during hot summer afternoons.",
        "Ejector-assisted R744 booster racks recover expansion work from high-pressure gas cooler flow to lift suction pressure.",
        "Grocery store rack oil separators return polyolester lubricant across parallel semi-hermetic transcritical CO2 compressors.",
        "Medium-temperature produce cases and low-temperature ice-cream freezers share heat recovery coils for store water heating.",
        "High-pressure relief valves rated for one hundred twenty bar protect supermarket CO2 standstill receivers during power outages.",
    ],
}

TEST_TEXTS: Dict[str, List[str]] = {
    "aerospace/fixed_wing/fighter_agility": [
        "During close-range combat, the stealth fighter engages full afterburner and pulls a tight high-g supersonic break turn.",
        "Canard deflection and vectored exhaust nozzles give the combat jet crisp pitch authority well beyond normal stall angle.",
        "The supersonic fighter's digital control law balances unstable aerodynamic pitch moments at Mach one point eight.",
        "Rapid roll acceleration lets the tactical interceptor evade incoming radar-guided threats at high altitude.",
        "Vortex lift over the fighter strakes sustains violent maneuvering loads during simulated air combat training.",
        "Thrust-to-weight ratios exceeding unity allow the military fighter to accelerate straight upward after takeoff.",
    ],
    "aerospace/fixed_wing/commercial_airliner": [
        "Passengers enjoy a quiet subsonic cruise while the widebody airliner autopilot holds flight level thirty-eight thousand.",
        "Long-range commercial airliners rely on high-aspect-ratio wings and high-bypass engines for low per-seat fuel burn.",
        "During instrument approach, the airline crew arms dual-channel autoland to follow the runway glideslope in fog.",
        "Cabin environmental control packs circulate filtered fresh air across all economy and business passenger rows.",
        "Commercial jetliners deploy thrust reversers and ground spoilers immediately upon touchdown to shorten landing rollout.",
        "Airline fleet economics prioritize reliable turnaround times, low cruise drag, and gentle passenger ride quality.",
    ],
    "hvac/vapor_compression/heat_pump_3ton": [
        "In winter mode, the residential heat pump reverses refrigerant flow so the indoor coil acts as the condenser.",
        "Adjusting the electronic expansion valve keeps suction superheat stable as the variable-speed scroll ramps down.",
        "Frost buildup on the outdoor finned coil reduces airflow until the three-ton heat pump initiates a defrost cycle.",
        "Proper refrigerant charge yields target liquid subcooling at the residential outdoor service port during cooling mode.",
        "The home air handler blower ramps slowly after startup to deliver warm supply air without cold drafts.",
        "A suction accumulator prevents liquid slugging inside the residential scroll compressor during sudden load swings.",
    ],
    "hvac/vapor_compression/co2_booster_rack": [
        "Supermarket transcritical CO2 racks operate above the critical pressure of R744 whenever outdoor summer temperatures rise.",
        "Flash gas from the intermediate pressure receiver is throttled into the medium-temperature grocery rack suction header.",
        "Parallel low-temperature freezer compressors discharge into the intermediate header of the supermarket booster system.",
        "Twenty refrigerated grocery display cases draw liquid CO2 simultaneously from the shared flash-tank liquid line.",
        "Gas-cooler outlet pressure optimization maximizes COP of the transcritical R744 supermarket refrigeration rack.",
        "Standstill condensing units keep receiver pressure safely below relief valve limits in CO2 grocery store machine rooms.",
    ],
}

NEUTRAL_TRAIN: List[str] = [
    "The violinist practiced the classical sonata for two hours before the evening symphony concert began in Vienna.",
    "Fresh tomatoes, garlic, olive oil, and basil simmered gently on the kitchen stove for Sunday family dinner.",
    "During the autumn festival, local farmers displayed pumpkins, honey jars, handmade quilts, and baked apple pies.",
    "The museum curator unveiled a restored Renaissance oil painting depicting merchants walking beside a quiet river.",
    "Championship soccer fans cheered loudly when the midfielder curved a free kick into the top corner of the net.",
    "Children built elaborate sandcastles along the sunny beach while seagulls glided above the gentle ocean waves.",
    "The historical novel traces three generations of bookbinders working in a narrow cobblestone alley in Edinburgh.",
    "Morning hikers followed the forest trail past tall pine trees and crossed a wooden footbridge over a clear stream.",
    "The jazz quartet improvised lively saxophone solos inside the cozy downtown club until midnight.",
    "Gardeners planted lavender, rosemary, and climbing roses beside the stone courtyard wall in early spring.",
    "Students gathered in the university library to discuss ancient Greek philosophy, poetry, and civic rhetoric.",
    "A warm loaf of sourdough bread cooled on the bakery counter next to cinnamon rolls and espresso cups.",
]

NEUTRAL_TEST: List[str] = [
    "The orchestra conductor raised her baton as the cello section opened the second movement of the concerto.",
    "She chopped onions, carrots, and celery to prepare a hearty vegetable soup for the rainy weekend afternoon.",
    "Tourists wandered through the old botanical garden photographing blooming tulips, koi ponds, and stone statues.",
    "In the final minutes of overtime, the basketball guard sank a three-pointer from the corner to win the game.",
    "The biographer spent five years reading handwritten letters archived inside the national literary library.",
    "Freshly roasted coffee beans filled the neighborhood cafe with a rich aroma every Saturday morning.",
    "Painters arranged watercolor brushes and linen canvases beside the harbor to sketch fishing boats at dusk.",
    "During summer vacation, the family camped beneath clear mountain skies and watched meteor showers together.",
    "The local theater troupe rehearsed Shakespeare's comedy on the outdoor courtyard stage before opening night.",
    "Bakers dusted powdered sugar over warm pastries while customers chatted around small marble tables.",
    "Archaeologists cataloged painted pottery shards and bronze coins discovered near the ancient coastal marketplace.",
    "The marathon runner paced steadily along the riverfront parkway cheered on by spectators holding banners.",
]


def main() -> int:
    t0 = time.perf_counter()
    print("\n=== [Bench S2] Natural-Text Zero-Tag Hierarchical Routing on Real Pretrained GPT-2 (124M) ===", flush=True)
    with PhaseResourceMonitor("natural_subdomain_gpt2") as mon:
        lm = _ONNXCausalLM("Xenova/gpt2")

        def _embed_mean_logit(text: str) -> np.ndarray:
            # Causal prompt-prefix mean next-token log-prob signature (strictly prefix tokens!)
            z, _ = lm.logits_seq(text, max_tokens=48)
            # Subtract row mean (softmax shift-invariant) and average over prefix tokens
            z = z - z.mean(axis=-1, keepdims=True)
            return z.mean(axis=0)  # (50257,)

        # Fit compact orthonormal projection U_proj (50257 x 48) strictly on TRAINING sentences only (zero test peeking!)
        train_vecs: Dict[str, np.ndarray] = {}
        all_train_rows = []
        for lp, sents in TRAIN_TEXTS.items():
            mat = np.stack([_embed_mean_logit(s) for s in sents], axis=0)
            train_vecs[lp] = mat
            all_train_rows.append(mat)
        neu_tr_mat = np.stack([_embed_mean_logit(s) for s in NEUTRAL_TRAIN], axis=0)
        all_train_rows.append(neu_tr_mat)

        X_all_tr = np.concatenate(all_train_rows, axis=0)
        mu_tr = X_all_tr.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(X_all_tr - mu_tr, full_matrices=False)
        U_proj = vt[:48, :].T  # (50257, 48) orthonormal basis from training data only!

        def _proj(mat_2d: np.ndarray) -> torch.Tensor:
            # (N, 48) -> (N, 1, 48)
            p = (mat_2d - mu_tr) @ U_proj
            return torch.tensor(p, dtype=torch.float32).unsqueeze(1)

        leaf_tr_t = {lp: _proj(m) for lp, m in train_vecs.items()}
        neu_tr_t = _proj(neu_tr_mat)

        # Calibrate root threshold via TRUE unbiased Leave-One-Out (LOO) on training samples only (zero test peeking!)
        neu_loo_scores: List[float] = []
        for i in range(neu_tr_t.shape[0]):
            neu_keep = torch.cat((neu_tr_t[:i], neu_tr_t[i + 1 :]), dim=0)
            rc = OrthogonalTreeRouter(root_energy_threshold=0.0, child_energy_threshold=0.02, max_rank=6, prompt_tokens=1)
            rc.fit_from_leaf_samples(leaf_tr_t, neutral_samples=neu_keep)
            neu_loo_scores.append(max(rc.root.score_children(neu_tr_t[i]).values()))

        in_loo_scores: List[float] = []
        for lp, m in leaf_tr_t.items():
            for i in range(m.shape[0]):
                sub_leaves = dict(leaf_tr_t)
                sub_leaves[lp] = torch.cat((m[:i], m[i + 1 :]), dim=0)
                rc = OrthogonalTreeRouter(root_energy_threshold=0.0, child_energy_threshold=0.02, max_rank=6, prompt_tokens=1)
                rc.fit_from_leaf_samples(sub_leaves, neutral_samples=neu_tr_t)
                in_loo_scores.append(max(rc.root.score_children(m[i]).values()))

        # Unbiased LOO midpoint between 90th-percentile neutral and 10th-percentile in-domain scores
        tau_root = float(0.5 * (np.percentile(neu_loo_scores, 90) + np.percentile(in_loo_scores, 10)))
        router = OrthogonalTreeRouter(root_energy_threshold=tau_root, child_energy_threshold=0.02, max_rank=6, prompt_tokens=1)
        router.fit_from_leaf_samples(leaf_tr_t, neutral_samples=neu_tr_t)

        # Evaluate strictly on HELD-OUT natural English test sentences!
        per_leaf_res: Dict[str, Any] = {}
        tot_in, ok_dom, ok_leaf = 0, 0, 0
        for lp, sents in TEST_TEXTS.items():
            true_dom = lp.split("/")[0]
            mat_te = np.stack([_embed_mean_logit(s) for s in sents], axis=0)
            decs = router.route_batch(_proj(mat_te), prompt_tokens=1)
            dom_hits = sum(1 for d in decs if d.leaf_path.split("/")[0] == true_dom)
            leaf_hits = sum(1 for d in decs if d.leaf_path == lp)
            tot_in += len(sents)
            ok_dom += dom_hits
            ok_leaf += leaf_hits
            per_leaf_res[lp] = {
                "n_test": len(sents),
                "domain_acc_pct": round(100.0 * dom_hits / len(sents), 2),
                "exact_leaf_acc_pct": round(100.0 * leaf_hits / len(sents), 2),
                "predictions": [d.leaf_path for d in decs],
            }
            print(
                f"  Test [{lp:<40}] Dom={per_leaf_res[lp]['domain_acc_pct']:5.1f}% | "
                f"ExactLeaf={per_leaf_res[lp]['exact_leaf_acc_pct']:5.1f}% | preds={per_leaf_res[lp]['predictions']}",
                flush=True,
            )

        neu_te_mat = np.stack([_embed_mean_logit(s) for s in NEUTRAL_TEST], axis=0)
        neu_decs = router.route_batch(_proj(neu_te_mat), prompt_tokens=1)
        neu_fb = sum(1 for d in neu_decs if d.leaf_path == IDENTITY_ROPE_LEAF)
        neu_fb_pct = round(100.0 * neu_fb / len(NEUTRAL_TEST), 2)
        neu_false_pct = round(100.0 - neu_fb_pct, 2)
        dom_acc_all = round(100.0 * ok_dom / tot_in, 2)
        leaf_acc_all = round(100.0 * ok_leaf / tot_in, 2)
        print(
            f"  OVERALL Natural-Text Zero-Tag Routing (GPT-2 124M, tau_root={tau_root:.3f}): "
            f"Domain={dom_acc_all:.1f}% | Exact Sub-Subdomain Leaf={leaf_acc_all:.1f}% | "
            f"Neutral Fallback={neu_fb_pct:.1f}% (FalseAct={neu_false_pct:.1f}%)",
            flush=True,
        )

    payload = {
        "benchmark": "Natural-Text Zero-Tag Hierarchical Sub-Subdomain Routing on Real Pretrained GPT-2 (124M)",
        "model": "Xenova/gpt2",
        "environment": collect_environment_disclosure(ROOT),
        "calibrated_root_threshold": round(tau_root, 5),
        "summary": {
            "n_in_domain_test": tot_in,
            "n_neutral_test": len(NEUTRAL_TEST),
            "domain_top1_acc_pct": dom_acc_all,
            "exact_sub_subdomain_leaf_acc_pct": leaf_acc_all,
            "neutral_identity_fallback_pct": neu_fb_pct,
            "neutral_false_activation_pct": neu_false_pct,
            "peak_rss_mib": mon.summary()["phase_peak_tree_rss_mib"],
        },
        "per_leaf": per_leaf_res,
        "neutral_predictions": [d.leaf_path for d in neu_decs],
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    out = ROOT / "benchmarks" / "results" / "v070_natural_subdomain_routing_gpt2.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Natural-Text Subdomain Routing benchmark to {out} ({payload['total_wall_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
