# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Reproducible Wrapper-Suite & Lie-Adjoint Benchmark Suite (v0.3.0).

Runs three rigorous, reviewer-requested benchmarks and writes raw JSON to
`benchmarks/results/wrapper_benchmarks.json`:

  - Bench W1: Clifford Cl(N,0) Sentence Reorganizer vs. 3 Conventional Baselines
              (Coarse POS Slot-Matcher, Bigram Markov LM Reranker, Naive O(n!)
              Permutation Filter) across a 110-sentence multi-category test suite
              covering valid preservation, scrambled recovery, role-swap ambiguity
              safety, semantic garbage rejection, out-of-scope false-alarm rate,
              and per-sentence latency (us).
  - Bench W2: Real Pretrained GPT-2 (124M, 50,257 BPE vocab, zero retraining)
              Multi-Domain Control-Theory Orthogonal Band-Pass + Notch Filter
              across 3 independent domains (Thermodynamics/HVAC, Aerospace/Control,
              Biomedical/Clinical), comparing Raw GPT-2 vs. Open-Loop Static vs.
              Closed-Loop Feedback-Damped Controller (held-out PPL, selectivity,
              effective search beam exp(H), exact Gram-Schmidt decoupling, and
              12-token high-Q ringing suppression).
  - Bench W3: Exact SU(2) Lie-Algebra Adjoint Reverse-Cumsum Backward Pass
              (FP64 gradient parity vs. eager PyTorch autograd + 1-thread CPU
              forward+backward training step latency speedup vs. RoPE).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from spin4_transport.attention import Spin4FrameTransportAttention, apply_rope_so2
from spin4_transport.reorganizer import CliffordSentenceReorganizer
from spin4_transport.spin4 import cayley_unit_quaternion, quat_parallel_prefix, spin4_apply
from spin4_transport.subspace_filter import OrthogonalSubspaceFilter, shannon_entropy_and_eff_vocab
from spin4_transport.triton_kernel import fused_spin4_transport_qk


# =============================================================================
# BENCH W1: CLIFFORD Cl(N,0) REORGANIZER VS. 3 CONVENTIONAL BASELINES (110 CASES)
# =============================================================================

def _build_w1_dataset() -> List[Dict]:
    cases: List[Dict] = []

    # 1. Valid As-Is (20 cases)
    valid_sents = [
        "John drinks the water",
        "Mary eats the fresh cake",
        "Ali reads the old report",
        "Sara waters the flower",
        "Omar books the flight",
        "Elena quickly drinks the cold tea",
        "The pump sends water to the tank",
        "The compressor transfers refrigerant to the condenser",
        "The fan moves air through the duct",
        "The valve routes oil into the manifold",
        "The heater heats the water",
        "The chiller cools the coolant",
        "The pump sends cold water to the tank",
        "The pump sends the water to the tank",
        "Maryam wakes up in the morning",
        "Ahmed works in the office",
        "Sara walks quietly in the park",
        "John chased Mary",
        "The boy drinks the milk",
        "The chef bakes the bread",
    ]
    for s in valid_sents:
        cases.append({"category": "valid_as_is", "input": s, "expected_canonical": s})

    # 2. Scrambled Unique Recovery (35 cases)
    scrambled_pairs = [
        ("John drinks water the", "John drinks the water"),
        ("water the drinks John", "John drinks the water"),
        ("the eats Mary cake", "Mary eats the cake"),
        ("bread the bakes chef the", "the chef bakes the bread"),
        ("reads Ali the report", "Ali reads the report"),
        ("report old the reads Ali", "Ali reads the old report"),
        ("flower the waters Sara", "Sara waters the flower"),
        ("flight the Omar books", "Omar books the flight"),
        ("tea cold the drinks quickly Elena", "Elena quickly drinks the cold tea"),
        ("coffee hot the sips Omar", "Omar sips the hot coffee"),
        ("soup warm the eats Sara", "Sara eats the warm soup"),
        ("note the writes Mary", "Mary writes the note"),
        ("letter old the reads John", "John reads the old letter"),
        ("garden the waters Elena", "Elena waters the garden"),
        ("hotel the books Ali", "Ali books the hotel"),
        ("ticket the books Sara", "Sara books the ticket"),
        ("rice fresh the cooks Elena", "Elena cooks the fresh rice"),
        ("juice cold the pours John", "John pours the cold juice"),
        ("milk the drinks girl the", "the girl drinks the milk"),
        ("apple fresh the eats boy the", "the boy eats the fresh apple"),
        ("The sends pump water tank to the", "The pump sends water to the tank"),
        ("pump The water to tank the sends", "The pump sends water to the tank"),
        ("The transfers compressor refrigerant condenser to the", "The compressor transfers refrigerant to the condenser"),
        ("The moves fan air duct through the", "The fan moves air through the duct"),
        ("The routes valve oil manifold into the", "The valve routes oil into the manifold"),
        ("The supplies pump coolant loop to the", "The pump supplies coolant to the loop"),
        ("The delivers motor steam boiler from the", "The motor delivers steam from the boiler"),
        ("The feeds chiller refrigerant evaporator into the", "The chiller feeds refrigerant into the evaporator"),
        ("The heats heater water the", "The heater heats the water"),
        ("The cools chiller air the", "The chiller cools the air"),
        ("The sends pump cold water tank to the", "The pump sends cold water to the tank"),
        ("Maryam morning wakes up in the", "Maryam wakes up in the morning"),
        ("Ahmed office works in the", "Ahmed works in the office"),
        ("Laila home arrives at the", "Laila arrives at the home"),
        ("Zaid evening runs in the", "Zaid runs in the evening"),
    ]
    for inp, exp in scrambled_pairs:
        cases.append({"category": "scrambled_unique", "input": inp, "expected_canonical": exp})

    # 3. Ambiguous Role-Swap / Polysemy Safety (15 cases — MUST flag ambiguous, never silently flip!)
    ambig_sents = [
        "dog cat chased",
        "John Mary saw",
        "Ali Sara helped",
        "boy girl bit",
        "Elena Omar saw",
        "cat dog bit",
        "Mary John helped",
        "chef boy saw",
        "Sara Ali chased",
        "dog the chased cat the",
        "boy the saw girl the",
        "cat the bit dog the",
        "John chased Mary" if False else "John Mary chased",
        "Elena Sara helped",
        "Omar Ali saw",
    ]
    for s in ambig_sents:
        cases.append({"category": "ambiguous_role_swap", "input": s, "expected_canonical": None})

    # 4. Semantic / Structural Garbage (20 cases — MUST reject!)
    garbage_sents = [
        "John drinks brick the",
        "Mary eats rock the",
        "Ali sips concrete the",
        "Sara pours brick the",
        "Elena cooks rock the",
        "Omar bakes concrete the",
        "John reads brick the",
        "Mary waters rock the",
        "Ali books concrete the",
        "the brick concrete rock",
        "the the the the",
        "brick rock concrete the",
        "the pump sends brick to the tank",
        "the fan moves rock through the duct",
        "the heater heats concrete the",
        "the chiller cools brick the",
        "John brick the drinks",
        "cold hot fresh warm",
        "to in at from",
        "quickly quietly slowly steadily",
    ]
    for s in garbage_sents:
        cases.append({"category": "semantic_garbage", "input": s, "expected_canonical": None})

    # 5. Out-of-Scope Valid English (20 cases: 10 UNKNOWN_VOCAB + 10 UNSUPPORTED_STRUCTURE — 0% false garbage!)
    out_of_scope_sents = [
        # Unknown vocabulary (valid real-world English sentences outside domain lexicon)
        "Quantum entanglement defies classical locality",
        "The satellite orbits Earth every ninety minutes",
        "Photosynthesis converts sunlight into chemical energy",
        "The orchestra performed Beethoven during the symphony",
        "Cryptographic hashes verify software package integrity",
        "Glaciers slowly reshape alpine mountain valleys",
        "Superconductors expel magnetic fields below criticality",
        "The surgeon calibrated the laparoscopic instrument",
        "Volcanic ash drifted across the archipelago",
        "Algorithms optimize routing across fiber networks",
        # Unsupported structure (100% known lexicon words, valid English clause patterns outside template set)
        "John drinks the cold fresh tea",
        "Mary eats the bread and John drinks the tea"[:0] or "Mary eats the bread quickly in the kitchen",
        "The boy drinks the cold fresh water",
        "The chef cooks the hot fresh soup quietly",
        "The pump sends the cold water to the tank quickly",
        "Maryam wakes up early in the cold morning",
        "John quickly reads the old letter in the room",
        "The heater steadily heats the cold water in the tank",
        "Sara quietly waters the fresh flower in the garden",
        "The compressor transfers the hot refrigerant to the condenser",
    ]
    for s in out_of_scope_sents:
        cases.append({"category": "out_of_scope_valid", "input": s, "expected_canonical": None})

    assert len(cases) == 110, f"Expected 110 cases, got {len(cases)}"
    return cases


def _run_coarse_pos_baseline(reorg: CliffordSentenceReorganizer, tokens: Sequence[str]) -> Dict:
    """Baseline A: Conventional coarse POS matcher (ignores semantic selectional roles!)."""
    coarse_map = {
        "Person": "N", "Device": "N", "Container": "N", "Liquid": "N", "Fluid": "N",
        "Food": "N", "Text": "N", "Botany": "N", "Travel": "N", "Noun": "N", "Inanimate": "N",
        "LiquidVerb": "V", "FoodVerb": "V", "ReadVerb": "V", "PlantVerb": "V",
        "TravelVerb": "V", "ActionVerb": "V", "TransferVerb": "V", "ThermalVerb": "V", "IntransVerb": "V",
        "Det": "D", "Adj": "J", "Adv": "R", "Prep": "P", "Particle": "T",
        "Neg": "R", "NegAdv": "R", "NegDet": "D", "Aux": "V",
    }
    coarse_templates = sorted({tuple(coarse_map[r] for r in tmpl) for tmpl in reorg.templates})
    toks = tuple(t.strip(".,!?;:\"'()[]{}") for t in tokens if t.strip(".,!?;:\"'()[]{}"))
    n = len(toks)
    role_sets = [set(coarse_map[r] for r in reorg.token_roles(t)) for t in toks]
    if any(len(rs) == 0 for rs in role_sets):
        return {"status": "GARBAGE_REJECTED", "canonical": None}

    for tmpl in coarse_templates:
        if len(tmpl) == n and all(tmpl[i] in role_sets[i] for i in range(n)):
            return {"status": "VALID_AS_IS", "canonical": " ".join(toks)}

    matching = [t for t in coarse_templates if len(t) == n]
    found: Dict[Tuple[str, ...], int] = {}
    for tmpl in matching:
        compat = [[i for i in range(n) if tmpl[s] in role_sets[i]] for s in range(n)]
        if any(len(c) == 0 for c in compat):
            continue
        order = sorted(range(n), key=lambda s: len(compat[s]))
        assign = [-1] * n
        used = [False] * n

        def _dfs(d: int):
            if d == n:
                cand = tuple(toks[i] for i in assign)
                inv = sum(1 for i in range(n) for j in range(i + 1, n) if assign[i] > assign[j])
                if cand not in found or inv < found[cand]:
                    found[cand] = inv
                return
            s = order[d]
            for idx in compat[s]:
                if not used[idx]:
                    used[idx] = True
                    assign[s] = idx
                    _dfs(d + 1)
                    used[idx] = False

        _dfs(0)

    if not found:
        return {"status": "GARBAGE_REJECTED", "canonical": None}
    min_inv = min(found.values())
    best = [c for c, inv in found.items() if inv == min_inv]
    if len(best) == 1:
        return {"status": "REORGANIZED_UNIQUE", "canonical": " ".join(best[0])}
    return {"status": "AMBIGUOUS_CANDIDATES", "canonical": None}


class _BigramMarkovReranker:
    """Baseline B: Conventional statistical bigram Markov LM permutation reranker."""

    def __init__(self, train_sentences: Sequence[str]) -> None:
        self.bg: Counter = Counter()
        self.ug: Counter = Counter()
        self.vocab: set = set()
        for s in train_sentences:
            ws = ["<BOS>"] + [w.lower() for w in s.split()] + ["<EOS>"]
            for i in range(len(ws) - 1):
                self.bg[(ws[i], ws[i + 1])] += 1
                self.ug[ws[i]] += 1
                self.vocab.add(ws[i + 1])
        self.V = max(len(self.vocab), 1)

    def log_prob(self, toks: Sequence[str]) -> float:
        ws = ["<BOS>"] + [w.lower() for w in toks] + ["<EOS>"]
        lp = 0.0
        for i in range(len(ws) - 1):
            c = self.bg[(ws[i], ws[i + 1])]
            tot = self.ug[ws[i]]
            lp += math.log((c + 0.1) / (tot + 0.1 * self.V))
        return lp / max(len(toks), 1)

    def predict(self, tokens: Sequence[str]) -> Dict:
        toks = tuple(tokens)
        n = len(toks)
        orig_lp = self.log_prob(toks)
        if n > 8:
            return {"status": "VALID_AS_IS" if orig_lp > -4.6 else "GARBAGE_REJECTED", "canonical": " ".join(toks) if orig_lp > -4.6 else None}
        best_lp = orig_lp
        best_perm = toks
        # Cap brute-force perms at 5040 to keep benchmark fast for n=8
        for idx, perm in enumerate(itertools.permutations(toks)):
            if idx >= 5040:
                break
            lp = self.log_prob(perm)
            if lp > best_lp + 1e-9:
                best_lp = lp
                best_perm = perm
        if best_lp < -4.6:
            return {"status": "GARBAGE_REJECTED", "canonical": None}
        if best_perm == toks:
            return {"status": "VALID_AS_IS", "canonical": " ".join(toks)}
        return {"status": "REORGANIZED_UNIQUE", "canonical": " ".join(best_perm)}


def _run_naive_perm_baseline(reorg: CliffordSentenceReorganizer, tokens: Sequence[str]) -> Dict:
    """Baseline C: Naive O(n!) permutation filter (no ambiguity flag, no unknown/unsupported separation)."""
    toks = tuple(t.strip(".,!?;:\"'()[]{}") for t in tokens if t.strip(".,!?;:\"'()[]{}"))
    s0, _ = reorg.clifford_score(toks, allow_morphology=False)
    if s0 > 0.5:
        return {"status": "VALID_AS_IS", "canonical": " ".join(toks)}
    if len(toks) > 8:
        return {"status": "GARBAGE_REJECTED", "canonical": None}
    for perm in itertools.permutations(toks):
        sc, _ = reorg.clifford_score(perm, allow_morphology=False)
        if sc > 0.5:
            return {"status": "REORGANIZED_UNIQUE", "canonical": " ".join(perm)}
    return {"status": "GARBAGE_REJECTED", "canonical": None}


def run_bench_w1_reorganizer() -> Dict:
    print("\n[BENCH W1] Clifford Cl(N,0) Reorganizer vs. 3 Conventional Baselines (110 sentences)...", flush=True)
    reorg = CliffordSentenceReorganizer()
    cases = _build_w1_dataset()
    # Train bigram Markov baseline on 40 clean canonical patterns (realistic corpus prior)
    bigram_train = [
        "John drinks the water", "Mary eats the cake", "Ali reads the report", "Sara waters the flower",
        "Omar books the flight", "Elena quickly drinks the cold tea", "The pump sends water to the tank",
        "The compressor transfers refrigerant to the condenser", "The fan moves air through the duct",
        "The valve routes oil into the manifold", "The heater heats the water", "The chiller cools the air",
        "The pump sends cold water to the tank", "The boy drinks the milk", "The chef bakes the bread",
        "The girl drinks the juice", "Omar sips the hot coffee", "Sara eats the warm soup",
        "Mary writes the note", "John reads the old letter", "Elena waters the garden",
        "Ali books the hotel", "Sara books the ticket", "Elena cooks the fresh rice",
        "John pours the cold juice", "The boy eats the fresh apple", "The pump supplies coolant to the loop",
        "The motor delivers steam from the boiler", "The chiller feeds refrigerant into the evaporator",
        "John works in the office", "Mary wakes up in the morning", "Sara runs in the evening",
        "John chased Mary", "The dog chased the cat", "The boy saw the girl",
    ]
    markov = _BigramMarkovReranker(bigram_train)

    def eval_method(name: str, fn) -> Dict:
        t0 = time.perf_counter()
        counts = {
            "valid_ok": 0, "valid_tot": 0,
            "scram_ok": 0, "scram_tot": 0,
            "ambig_safe": 0, "ambig_tot": 0,
            "garb_ok": 0, "garb_tot": 0,
            "oos_false_garb": 0, "oos_tot": 0,
        }
        failures: List[Dict] = []
        for c in cases:
            toks = c["input"].split()
            out = fn(toks)
            cat = c["category"]
            st = out["status"]
            canon = out.get("canonical")
            if cat == "valid_as_is":
                counts["valid_tot"] += 1
                ok = (st == "VALID_AS_IS")
                counts["valid_ok"] += int(ok)
                if not ok and len(failures) < 5:
                    failures.append({"cat": cat, "input": c["input"], "got_status": st, "got_canon": canon})
            elif cat == "scrambled_unique":
                counts["scram_tot"] += 1
                ok = (st == "REORGANIZED_UNIQUE" and canon is not None and canon.lower() == c["expected_canonical"].lower())
                counts["scram_ok"] += int(ok)
                if not ok and len(failures) < 5:
                    failures.append({"cat": cat, "input": c["input"], "expected": c["expected_canonical"], "got_status": st, "got_canon": canon})
            elif cat == "ambiguous_role_swap":
                counts["ambig_tot"] += 1
                ok = (st == "AMBIGUOUS_CANDIDATES")
                counts["ambig_safe"] += int(ok)
                if not ok and len(failures) < 5:
                    failures.append({"cat": cat, "input": c["input"], "got_status": st, "got_canon": canon})
            elif cat == "semantic_garbage":
                counts["garb_tot"] += 1
                ok = (st == "GARBAGE_REJECTED")
                counts["garb_ok"] += int(ok)
                if not ok and len(failures) < 5:
                    failures.append({"cat": cat, "input": c["input"], "got_status": st, "got_canon": canon})
            elif cat == "out_of_scope_valid":
                counts["oos_tot"] += 1
                false_garb = (st == "GARBAGE_REJECTED")
                counts["oos_false_garb"] += int(false_garb)
                if false_garb and len(failures) < 5:
                    failures.append({"cat": cat, "input": c["input"], "got_status": st})
        elapsed_us = (time.perf_counter() - t0) * 1e6 / len(cases)
        res = {
            "valid_preserved_pct": round(100.0 * counts["valid_ok"] / counts["valid_tot"], 1),
            "scrambled_exact_recovery_pct": round(100.0 * counts["scram_ok"] / counts["scram_tot"], 1),
            "ambiguous_role_swap_safe_pct": round(100.0 * counts["ambig_safe"] / counts["ambig_tot"], 1),
            "semantic_garbage_recall_pct": round(100.0 * counts["garb_ok"] / counts["garb_tot"], 1),
            "out_of_scope_false_garbage_pct": round(100.0 * counts["oos_false_garb"] / counts["oos_tot"], 1),
            "mean_latency_us": round(elapsed_us, 1),
            "sample_failures": failures,
        }
        print(
            f"  {name:26s} | valid={res['valid_preserved_pct']:5.1f}% | scram={res['scrambled_exact_recovery_pct']:5.1f}% | "
            f"ambig_safe={res['ambiguous_role_swap_safe_pct']:5.1f}% | garb_rec={res['semantic_garbage_recall_pct']:5.1f}% | "
            f"oos_false_garb={res['out_of_scope_false_garbage_pct']:5.1f}% | {res['mean_latency_us']:7.1f} us/sent",
            flush=True,
        )
        return res

    return {
        "n_total_cases": len(cases),
        "category_counts": {
            "valid_as_is": 20,
            "scrambled_unique": 35,
            "ambiguous_role_swap": 15,
            "semantic_garbage": 20,
            "out_of_scope_valid": 20,
        },
        "methods": {
            "pos_slot_unconstrained": eval_method("pos_slot_unconstrained", lambda t: _run_coarse_pos_baseline(reorg, t)),
            "bigram_markov_reranker": eval_method("bigram_markov_reranker", markov.predict),
            "naive_perm_filter": eval_method("naive_perm_filter", lambda t: _run_naive_perm_baseline(reorg, t)),
            "clifford_cln0_reorganizer": eval_method("clifford_cln0_reorganizer", lambda t: reorg.reorganize(t).to_dict()),
        },
    }


# =============================================================================
# BENCH W2: REAL PRETRAINED GPT-2 (124M) MULTI-DOMAIN CLOSED-LOOP BAND-PASS/NOTCH
# =============================================================================

class _PretrainedGPT2:
    def __init__(self, local_files_only: bool = False) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        m_path = hf_hub_download(
            repo_id="Xenova/gpt2",
            filename="onnx/decoder_model_quantized.onnx",
            local_files_only=local_files_only,
        )
        t_path = hf_hub_download(
            repo_id="Xenova/gpt2",
            filename="tokenizer.json",
            local_files_only=local_files_only,
        )
        self.tokenizer = Tokenizer.from_file(t_path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(m_path, opts, providers=["CPUExecutionProvider"])
        self.input_names = [i.name for i in self.session.get_inputs()]

    def logits(self, text: str) -> np.ndarray:
        ids = np.array([self.tokenizer.encode(text).ids], dtype=np.int64)
        return self._run(ids)[0, -1, :].astype(np.float64)

    def logits_from_ids(self, id_list: Sequence[int]) -> np.ndarray:
        ids = np.array([list(id_list)], dtype=np.int64)
        return self._run(ids)[0, -1, :].astype(np.float64)

    def logits_seq(self, text: str) -> Tuple[np.ndarray, List[int]]:
        enc = self.tokenizer.encode(text).ids
        ids = np.array([enc], dtype=np.int64)
        return self._run(ids)[0].astype(np.float64), enc

    def _run(self, ids: np.ndarray) -> np.ndarray:
        feeds = {"input_ids": ids}
        if "attention_mask" in self.input_names:
            feeds["attention_mask"] = np.ones_like(ids, dtype=np.int64)
        if "position_ids" in self.input_names:
            feeds["position_ids"] = np.arange(ids.shape[1], dtype=np.int64)[None, :]
        return self.session.run(None, feeds)[0]


def run_bench_w2_gpt2_multidomain(offline: bool = False) -> Dict:
    print("\n[BENCH W2] Real Pretrained GPT-2 (124M) 3-Domain Closed-Loop Subspace Filter...", flush=True)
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

    configs = [
        ("raw_gpt2", 0.0, 0.0, False),
        ("open_loop_lam2", 2.0, 2.0, False),
        ("open_loop_lam4", 4.0, 4.0, False),
        ("open_loop_lam7", 7.0, 5.0, False),
        ("closed_loop_lam3", 3.0, 2.5, True),
        ("closed_loop_lam5", 5.0, 4.0, True),
        ("closed_loop_lam8", 8.0, 5.0, True),
    ]

    domain_results: Dict[str, Dict] = {}
    for dname, dspec in domains.items():
        top_z = [llm.logits(p) for p in dspec["topic_anchors"]]
        not_z = [llm.logits(p) for p in dspec["notch_anchors"]]

        # Precompute teacher-forced logit sequences once per domain for fast exact sweeps
        in_seqs = [llm.logits_seq(txt) for txt in dspec["eval_in_topic"]]
        off_seqs = [llm.logits_seq(txt) for txt in dspec["eval_off_topic"]]

        base_flt = OrthogonalSubspaceFilter.fit_from_logit_profiles(syn_logits, top_z, not_z)
        audit = base_flt.verify_decoupling(tol=1e-12)
        print(f"\n  Domain [{dname}] Gram-Schmidt decoupling: {audit.status} "
              f"(max_fro={max(audit.u_syn_vs_u_top_fro, audit.u_top_vs_u_not_fro, audit.u_syn_vs_u_not_fro):.2e})", flush=True)

        rows = []
        for cname, lp, ln, cl in configs:
            flt = OrthogonalSubspaceFilter(
                base_flt.U_syn, base_flt.U_top, base_flt.U_not,
                base_flt.topic_pass_gain, base_flt.notch_stop_gain,
                lam_pass=lp, lam_notch=ln, closed_loop=cl,
                h_ref=1.8, k_osc=3.5, k_visc=1.35, window=12,
            )

            def eval_seqs(seq_list):
                tot_ce, tot_n, tot_ev = 0.0, 0, 0.0
                for z_seq, ids in seq_list:
                    for t in range(len(ids) - 1):
                        zf = flt.filter_logits(z_seq[t], recent_token_ids=None) if lp > 0 or ln > 0 else z_seq[t]
                        m = np.max(zf)
                        e = np.exp(zf - m)
                        p = e / np.sum(e)
                        tot_ce += -math.log(max(float(p[ids[t + 1]]), 1e-15))
                        _, ev = shannon_entropy_and_eff_vocab(zf)
                        tot_ev += ev
                        tot_n += 1
                return math.exp(tot_ce / tot_n), tot_ev / tot_n

            in_ppl, in_ev = eval_seqs(in_seqs)
            off_ppl, _ = eval_seqs(off_seqs)

            # Autoregressive 12-token greedy rollout to test high-Q ringing stability
            rep_rates = []
            samples = []
            for enc_ids in ambig_encoded:
                ids = list(enc_ids)
                gen = []
                for _ in range(12):
                    z_raw = llm.logits_from_ids(ids)
                    zf = flt.filter_logits(z_raw, recent_token_ids=gen) if (lp > 0 or ln > 0) else z_raw
                    nxt = int(np.argmax(zf))
                    ids.append(nxt)
                    gen.append(nxt)
                rep_rates.append(1.0 - len(set(gen)) / float(len(gen)))
                samples.append(llm.tokenizer.decode(gen).strip())

            row = {
                "config": cname,
                "closed_loop": cl,
                "lam_pass": lp,
                "lam_notch": ln,
                "in_topic_ppl": round(in_ppl, 2),
                "off_topic_ppl": round(off_ppl, 2),
                "selectivity_ratio": round(off_ppl / max(in_ppl, 1e-6), 2),
                "mean_eff_search_vocab": round(in_ev, 1),
                "greedy_12tok_repeat_rate": round(float(np.mean(rep_rates)), 2),
                "sample_completion_0": samples[0],
            }
            rows.append(row)
            print(
                f"    {cname:18s} | in_ppl={row['in_topic_ppl']:6.2f} | off_ppl={row['off_topic_ppl']:7.2f} | "
                f"sel={row['selectivity_ratio']:4.2f}x | eff_V={row['mean_eff_search_vocab']:5.1f} | "
                f"rep12={row['greedy_12tok_repeat_rate']:.2f} | '{row['sample_completion_0'][:42]}'",
                flush=True,
            )

        raw = rows[0]
        best_cl = min([r for r in rows if r["closed_loop"]], key=lambda r: r["in_topic_ppl"])
        domain_results[dname] = {
            "decoupling_audit": audit.to_dict(),
            "sweep": rows,
            "summary_vs_raw": {
                "best_closed_loop_config": best_cl["config"],
                "in_topic_ppl_delta_pct": round(100.0 * (best_cl["in_topic_ppl"] - raw["in_topic_ppl"]) / raw["in_topic_ppl"], 1),
                "eff_vocab_delta_pct": round(100.0 * (best_cl["mean_eff_search_vocab"] - raw["mean_eff_search_vocab"]) / raw["mean_eff_search_vocab"], 1),
                "open_loop_lam7_repeat_rate": next(r["greedy_12tok_repeat_rate"] for r in rows if r["config"] == "open_loop_lam7"),
                "closed_loop_lam8_repeat_rate": next(r["greedy_12tok_repeat_rate"] for r in rows if r["config"] == "closed_loop_lam8"),
            },
        }

    return {
        "model": "Xenova/gpt2 (124M, 50,257 BPE vocab, zero retraining)",
        "domains": domain_results,
    }


# =============================================================================
# BENCH W3: EXACT SU(2) LIE-ALGEBRA ADJOINT BACKWARD VERIFICATION & SPEEDUP
# =============================================================================

def run_bench_w3_adjoint_backward() -> Dict:
    print("\n[BENCH W3] Exact SU(2) Lie-Algebra Adjoint Backward Parity & CPU Speedup...", flush=True)
    torch.set_num_threads(1)
    torch.manual_seed(0)

    # 1. FP64 exact gradient parity
    gen = torch.randn(2, 4, 2, 16, 6, dtype=torch.float64, requires_grad=True)
    q4 = torch.randn(2, 4, 2, 16, 4, dtype=torch.float64, requires_grad=True)
    k4 = torch.randn(2, 4, 2, 16, 4, dtype=torch.float64, requires_grad=True)
    wq = torch.randn_like(q4)
    wk = torch.randn_like(k4)

    gen_e = gen.detach().clone().requires_grad_(True)
    q4_e = q4.detach().clone().requires_grad_(True)
    k4_e = k4.detach().clone().requires_grad_(True)
    u_b = torch.stack((gen_e[..., :3], gen_e[..., 3:]), dim=0)
    U_b = quat_parallel_prefix(cayley_unit_quaternion(u_b), dim=-2)
    ((spin4_apply(U_b[0], U_b[1], q4_e) * wq).sum() + (spin4_apply(U_b[0], U_b[1], k4_e) * wk).sum()).backward()

    qr, kr, _, _ = fused_spin4_transport_qk(gen, q4, k4)
    ((qr * wq).sum() + (kr * wk).sum()).backward()

    err_gen = float((gen.grad - gen_e.grad).abs().max().item())
    err_q = float((q4.grad - q4_e.grad).abs().max().item())
    err_k = float((k4.grad - k4_e.grad).abs().max().item())

    # 2. CPU 1-thread Forward+Backward latency benchmark (B=4, H=4, d=64, T=128)
    B, H, d_model, T = 4, 4, 64, 128
    NB = (d_model // H) // 4
    x = torch.randn(B, T, d_model)

    def bench_ms(fn, iters: int = 8) -> float:
        for _ in range(2):
            fn()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        return round(1000.0 * (time.perf_counter() - t0) / iters, 2)

    # Pure transport kernel fwd+bwd: eager Hillis-Steele autograd vs Lie-algebra adjoint cumsum
    gen_bench = torch.randn(B, H, NB, T, 6, requires_grad=True)
    q4_bench = torch.randn(B, H, NB, T, 4, requires_grad=True)
    k4_bench = torch.randn(B, H, NB, T, 4, requires_grad=True)

    def eager_transport_step():
        gen_bench.grad = q4_bench.grad = k4_bench.grad = None
        ub = torch.stack((gen_bench[..., :3], gen_bench[..., 3:]), dim=0)
        Ub = quat_parallel_prefix(cayley_unit_quaternion(ub), dim=-2)
        qr0 = spin4_apply(Ub[0], Ub[1], q4_bench)
        kr0 = spin4_apply(Ub[0], Ub[1], k4_bench)
        (qr0.pow(2).mean() + kr0.pow(2).mean()).backward()

    def adjoint_transport_step():
        gen_bench.grad = q4_bench.grad = k4_bench.grad = None
        qr0, kr0, _, _ = fused_spin4_transport_qk(gen_bench, q4_bench, k4_bench)
        (qr0.pow(2).mean() + kr0.pow(2).mean()).backward()

    eager_ms = bench_ms(eager_transport_step, iters=10)
    adjoint_ms = bench_ms(adjoint_transport_step, iters=10)

    # Full Attention Layer fwd+bwd: RoPE vs Spin(4) (with Lie-algebra adjoint)
    spin4_attn = Spin4FrameTransportAttention(d_model=d_model, n_heads=H, causal=True)
    qkv_rope = torch.nn.Linear(d_model, 3 * d_model, bias=False)
    proj_rope = torch.nn.Linear(d_model, d_model, bias=False)

    def rope_attn_step():
        qkv_rope.zero_grad(set_to_none=True)
        proj_rope.zero_grad(set_to_none=True)
        qkv = qkv_rope(x).reshape(B, T, 3, H, d_model // H).permute(2, 0, 3, 1, 4)
        qr0, kr0 = apply_rope_so2(qkv[0], qkv[1])
        out = torch.nn.functional.scaled_dot_product_attention(qr0, kr0, qkv[2], is_causal=True)
        y = proj_rope(out.transpose(1, 2).reshape(B, T, d_model))
        y.pow(2).mean().backward()

    def spin4_attn_step():
        spin4_attn.zero_grad(set_to_none=True)
        y = spin4_attn(x)
        y.pow(2).mean().backward()

    rope_attn_ms = bench_ms(rope_attn_step, iters=10)
    spin4_attn_ms = bench_ms(spin4_attn_step, iters=10)

    res = {
        "fp64_grad_err_vs_eager": {
            "gen_max_abs_err": err_gen,
            "q4_max_abs_err": err_q,
            "k4_max_abs_err": err_k,
            "status": "VERIFIED" if max(err_gen, err_q, err_k) < 1e-11 else "FAILED",
        },
        "cpu_1thread_fwd_bwd_B4_H4_d64_T128": {
            "transport_eager_autograd_ms": eager_ms,
            "transport_lie_adjoint_ms": adjoint_ms,
            "transport_speedup_pct": round(100.0 * (eager_ms - adjoint_ms) / max(eager_ms, 1e-6), 1),
            "rope_attn_ms": rope_attn_ms,
            "spin4_attn_adjoint_ms": spin4_attn_ms,
            "spin4_over_rope_ratio": round(spin4_attn_ms / max(rope_attn_ms, 1e-6), 2),
        },
    }
    print(
        f"  FP64 grad max_err: gen={err_gen:.2e}, q4={err_q:.2e}, k4={err_k:.2e} ({res['fp64_grad_err_vs_eager']['status']})\n"
        f"  Transport fwd+bwd: eager={eager_ms} ms -> lie_adjoint={adjoint_ms} ms ({res['cpu_1thread_fwd_bwd_B4_H4_d64_T128']['transport_speedup_pct']}% faster)\n"
        f"  Full Attn fwd+bwd: RoPE={rope_attn_ms} ms | Spin(4) Adjoint={spin4_attn_ms} ms ({res['cpu_1thread_fwd_bwd_B4_H4_d64_T128']['spin4_over_rope_ratio']}x)",
        flush=True,
    )
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description="Run v0.3.0 wrapper & adjoint benchmarks.")
    parser.add_argument("--offline", action="store_true", help="Use locally cached GPT-2 ONNX weights only.")
    parser.add_argument("--w1-only", action="store_true", help="Re-run only Bench W1 and merge into existing JSON.")
    args = parser.parse_args()

    out_path = ROOT / "benchmarks" / "results" / "wrapper_benchmarks.json"
    t0 = time.perf_counter()
    if args.w1_only and out_path.exists():
        payload = json.loads(out_path.read_text(encoding="utf-8"))
        payload["bench_w1_reorganizer_vs_baselines"] = run_bench_w1_reorganizer()
    else:
        payload = {
            "version": "0.3.0",
            "bench_w1_reorganizer_vs_baselines": run_bench_w1_reorganizer(),
            "bench_w2_gpt2_multidomain_subspace_filter": run_bench_w2_gpt2_multidomain(offline=args.offline),
            "bench_w3_lie_adjoint_backward": run_bench_w3_adjoint_backward(),
            "total_wall_s": round(time.perf_counter() - t0, 2),
        }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved v0.3.0 wrapper benchmark results to {out_path}.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
