#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Milestone 4B (v0.4.0): BLiMP/SyntaxGym-Style Linguistic Generalization Suite + ALiBi Baseline.

Addresses external reviewer feedback with strict parameter & compute parity
(`torch.set_num_threads(1)`, 3 seeds, disjoint train/test lexicons, zero oracle boundaries):

Compares 5 architectures:
  1. `rope_tx`          : Standard Abelian SO(2) RoPE (boosted FFN so params >= spin4_tx)
  2. `alibi_tx`         : Exact Press et al. (2022) ALiBi linear distance bias (boosted FFN >= spin4_tx)
  3. `abelian_so2_tx`   : Exact parameter-matched input-dependent Abelian SO(2)xSO(2)
  4. `spin4_tx`         : Non-commutative paired unit-quaternion Spin(4)
  5. `spin4_taha_curv`  : Spin(4) + Taha-Hertz discrete geodesic curvature (lam_c = 0.02)

Four BLiMP / SyntaxGym-style generalization tasks:
  - L1 (`distractor_agreement`): Subject-verb number agreement across 1 (ID) and 2-3 (OOD)
                                 opposing-number prepositional attractors.
  - L2 (`negation_scope`):       Negative Polarity Item (NPI) licensing (`ever` vs `already`)
                                 distinguishing matrix c-commanding `no` from embedded relative-clause
                                 distractor `no` (ID 1-clause + OOD deeper/fronted).
  - L3 (`island_nesting`):       Matrix-subject binding across nested relative-clause islands
                                 (depth 0/1 in train; OOD depth-2 center-embedding & long island at test).
  - L4 (`unseen_reordering`):    Canonical main-first training (active + right-embedded + trailing
                                 subordinate); OOD fronted subordinate & fronted-PP+relative at test.

Also runs & saves a step-0 124M GPT-2 initialization sanity check (`std=0.02` tied embeddings).
Writes raw JSON to `benchmarks/results/linguistic_suite_benchmarks.json`.
"""

from __future__ import annotations

import json
import math
import platform
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import spin4_transport as s4
from spin4_transport import (
    Spin4TransformerBlock,
    apply_rope_so2,
    build_alibi_bias,
)

SEEDS = (11, 22, 33)
D_MODEL = 48
N_HEADS = 3
D_FF = 96
BIV_RANK = 12


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class BaselineBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, *, mode: str = "rope", causal: bool = True):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.dh = d_model // n_heads
        self.mode = mode
        self.causal = causal
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(B, T, 3, self.n_heads, self.dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if self.mode == "rope":
            q, k = apply_rope_so2(q, k)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        elif self.mode == "alibi":
            bias = build_alibi_bias(T, self.n_heads, causal=self.causal, dtype=q.dtype, device=q.device)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, is_causal=False)
        else:
            raise ValueError(self.mode)
        x = x + self.out_proj(out.transpose(1, 2).reshape(B, T, D))
        x = x + self.ff(self.ln2(x))
        return x


def make_block(variant: str, *, causal: bool) -> nn.Module:
    extra_ff = 16  # Keeps rope_tx / alibi_tx param count >= spin4_tx (exact parity discipline)
    if variant == "rope_tx":
        return BaselineBlock(D_MODEL, N_HEADS, D_FF + extra_ff, mode="rope", causal=causal)
    if variant == "alibi_tx":
        return BaselineBlock(D_MODEL, N_HEADS, D_FF + extra_ff, mode="alibi", causal=causal)
    if variant == "abelian_so2_tx":
        return Spin4TransformerBlock(D_MODEL, N_HEADS, D_FF, causal=causal, bivector_rank=BIV_RANK, abelian_only=True)
    if variant in ("spin4_tx", "spin4_taha_curv"):
        return Spin4TransformerBlock(D_MODEL, N_HEADS, D_FF, causal=causal, bivector_rank=BIV_RANK, abelian_only=False)
    raise ValueError(variant)


class MinimalPairClassifier(nn.Module):
    """2-layer causal Transformer binary minimal-pair scorer at final token position."""

    def __init__(self, vocab_size: int, variant: str, *, causal: bool = True):
        super().__init__()
        self.variant = variant
        self.emb = nn.Embedding(vocab_size, D_MODEL)
        self.blk1 = make_block(variant, causal=causal)
        self.blk2 = make_block(variant, causal=causal)
        self.ln_f = nn.LayerNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, 2, bias=False)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B = x.shape[0]
        h = self.emb(x)
        curv = h.new_tensor(0.0)
        if self.variant == "spin4_taha_curv":
            curv = curv + self.blk1.attn.geodesic_curvature_energy(self.blk1.ln1(h))
        h1 = self.blk1(h)
        if self.variant == "spin4_taha_curv":
            curv = curv + self.blk2.attn.geodesic_curvature_energy(self.blk2.ln1(h1))
        h2 = self.ln_f(self.blk2(h1))
        logits = self.head(h2[torch.arange(B, device=x.device), lengths - 1])
        return logits, curv


class PointerClassifier(nn.Module):
    """2-layer bidirectional Transformer candidate-pointer model (no shortcuts)."""

    def __init__(self, vocab_size: int, variant: str):
        super().__init__()
        self.variant = variant
        self.emb = nn.Embedding(vocab_size, D_MODEL)
        self.blk1 = make_block(variant, causal=False)
        self.blk2 = make_block(variant, causal=False)
        self.ln_f = nn.LayerNorm(D_MODEL)
        self.q_proj = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.k_proj = nn.Linear(D_MODEL, D_MODEL, bias=False)

    def forward(self, x: torch.Tensor, cand_pos: torch.Tensor, lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B = x.shape[0]
        h = self.emb(x)
        curv = h.new_tensor(0.0)
        if self.variant == "spin4_taha_curv":
            curv = curv + self.blk1.attn.geodesic_curvature_energy(self.blk1.ln1(h))
        h1 = self.blk1(h)
        if self.variant == "spin4_taha_curv":
            curv = curv + self.blk2.attn.geodesic_curvature_energy(self.blk2.ln1(h1))
        h2 = self.ln_f(self.blk2(h1))
        b_idx = torch.arange(B, device=x.device)
        q = self.q_proj(h2[b_idx, lengths - 1]).unsqueeze(1)
        k = self.k_proj(h2)
        scores = torch.matmul(q, k.transpose(-1, -2)).squeeze(1) / math.sqrt(D_MODEL)
        mask = torch.full_like(scores, -1e9)
        mask.scatter_(1, cand_pos, 0.0)
        return scores + mask, curv


VARIANTS = ("rope_tx", "alibi_tx", "abelian_so2_tx", "spin4_tx", "spin4_taha_curv")
CURV_W = 0.02


# =============================================================================
# TASK L1: SUBJECT-VERB AGREEMENT ACROSS ATTRACTORS (BLiMP distractor_agreement)
# =============================================================================

SUBJ_SG = ["boy", "girl", "chef", "guard", "pilot", "artist", "key", "box", "book", "lamp", "doctor", "driver"]
SUBJ_PL = ["boys", "girls", "chefs", "guards", "pilots", "artists", "keys", "boxes", "books", "lamps", "doctors", "drivers"]
PREPS = ["near", "behind", "beside", "across"]
LOC_SG = ["table", "chair", "window", "cabinet", "shelf", "wall", "door", "tree", "river", "bridge"]
LOC_PL = ["tables", "chairs", "windows", "cabinets", "shelves", "walls", "doors", "trees", "rivers", "bridges"]
ADJ_POOL = ["old", "tall", "small", "blue", "dark", "quiet"]


def _pack_cls(samples: Sequence[Tuple[List[str], int]], w2i: Dict[str, int], max_len: int):
    B = len(samples)
    xs = torch.zeros((B, max_len), dtype=torch.long)
    ys = torch.zeros(B, dtype=torch.long)
    ls = torch.zeros(B, dtype=torch.long)
    for i, (toks, y) in enumerate(samples):
        xs[i, : len(toks)] = torch.tensor([w2i[t] for t in toks])
        ys[i] = y
        ls[i] = len(toks)
    return xs, ys, ls


def run_task_l1_agreement() -> Dict:
    print("\n[L1] BLiMP-Style Subject-Verb Agreement Across Attractors (1 -> 2 & 3 OOD, No-Shortcut Preambles)...", flush=True)
    rng = random.Random(101)
    l1_preambles = [[], ["today", ","], ["quietly", ","], ["in", "the", "hall", ","], ["near", "the", "park", ","]]
    # Disjoint (subject_idx, last_attractor_idx) pairing between train and test:
    # every lexical noun's singular/plural number is learnable from training (no impossible
    # unseen-random-embedding guessing!), while the exact (subj, attr) combinations AND
    # 2- and 3-attractor depths are strictly held out!
    def gen(n: int, split: str, n_attr: int, mismatch: bool) -> List[Tuple[List[str], int]]:
        out = []
        while len(out) < n:
            is_sg = rng.random() < 0.5
            si = rng.randrange(len(SUBJ_SG))
            subj = SUBJ_SG[si] if is_sg else SUBJ_PL[si]
            pre = rng.choice(l1_preambles)
            toks = list(pre) + ["the", subj]
            li_last = 0
            for a_i in range(n_attr):
                p = rng.choice(PREPS)
                att_sg = (not is_sg) if (mismatch and a_i == n_attr - 1) else (rng.random() < 0.5)
                li = rng.randrange(len(LOC_SG))
                li_last = li
                loc = LOC_SG[li] if att_sg else LOC_PL[li]
                if rng.random() < 0.35:
                    toks += [p, "the", rng.choice(ADJ_POOL), loc]
                else:
                    toks += [p, "the", loc]
            if n_attr >= 1:
                is_te_pair = ((si + li_last) % 3 == 0)
                if split == "train" and is_te_pair:
                    continue
                if split == "test" and not is_te_pair:
                    continue
            toks.append("<MASK>")
            # Label 0 = singular ("is"), 1 = plural ("are")
            out.append((toks, 0 if is_sg else 1))
        return out

    vocab = sorted(set(["<PAD>", "<MASK>", "the", ","] + [w for pr in l1_preambles for w in pr] + SUBJ_SG + SUBJ_PL + PREPS + LOC_SG + LOC_PL + ADJ_POOL))
    w2i = {w: i for i, w in enumerate(vocab)}

    tr = gen(160, "train", 0, False) + gen(160, "train", 1, False) + gen(160, "train", 1, True)
    rng.shuffle(tr)
    te_sets = {
        "id_1attr_mismatch": gen(200, "test", 1, True),
        "ood_2attr_mismatch": gen(200, "test", 2, True),
        "ood_3attr_mismatch": gen(200, "test", 3, True),
    }
    max_len = 22
    x_tr, y_tr, l_tr = _pack_cls(tr, w2i, max_len)
    packed_te = {k: _pack_cls(v, w2i, max_len) for k, v in te_sets.items()}

    out = {}
    for v in VARIANTS:
        per_seed = []
        n_p = 0
        for seed in SEEDS:
            set_seed(seed)
            m = MinimalPairClassifier(len(vocab), v, causal=True)
            n_p = sum(p.numel() for p in m.parameters())
            opt = torch.optim.AdamW(m.parameters(), lr=4e-3, weight_decay=1e-2)
            for _ in range(160):
                m.train()
                idx = torch.randperm(len(x_tr))[:32]
                opt.zero_grad()
                logits, curv = m(x_tr[idx], l_tr[idx])
                loss = F.cross_entropy(logits, y_tr[idx])
                if v == "spin4_taha_curv":
                    loss = loss + CURV_W * curv
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            m.eval()
            row = {"seed": seed}
            with torch.no_grad():
                for k, (xt, yt, lt) in packed_te.items():
                    row[k] = round(float((m(xt, lt)[0].argmax(-1) == yt).float().mean().item()) * 100.0, 2)
            per_seed.append(row)
        stats = {
            "params": n_p,
            "per_seed": per_seed,
            **{k: round(float(np.mean([r[k] for r in per_seed])), 1) for k in te_sets},
            **{f"{k}_std": round(float(np.std([r[k] for r in per_seed])), 1) for k in te_sets},
        }
        out[v] = stats
        print(f"  {v:16s} ({n_p:>6,}p) | ID_1att={stats['id_1attr_mismatch']:5.1f}%±{stats['id_1attr_mismatch_std']:4.1f}% | "
              f"OOD_2att={stats['ood_2attr_mismatch']:5.1f}%±{stats['ood_2attr_mismatch_std']:4.1f}% | "
              f"OOD_3att={stats['ood_3attr_mismatch']:5.1f}%±{stats['ood_3attr_mismatch_std']:4.1f}%", flush=True)
    return out


# =============================================================================
# TASK L2: NEGATION SCOPE / NPI LICENSING (SyntaxGym / BLiMP npi_present)
# =============================================================================

NP_TR = ["man", "woman", "boy", "girl", "chef", "guard", "pilot", "artist", "fox", "wolf"]
NP_TE = ["driver", "nurse", "author", "singer", "tiger", "horse"]
TV_TR = ["saw", "met", "helped", "called", "heard", "knew"]
TV_TE = ["trusted", "warned"]
MOD_TR = ["today", "often", "still", "quietly", "probably"]


def run_task_l2_negation_scope() -> Dict:
    print("\n[L2] SyntaxGym-Style Negation Scope / NPI Licensing (Matrix vs Embedded Distractor 'no')...", flush=True)
    rng = random.Random(202)

    def gen(n: int, split: str, kind: str) -> List[Tuple[List[str], int]]:
        nps = NP_TR if split == "train" else NP_TE
        tvs = TV_TR if split == "train" else TV_TE
        out = []
        for _ in range(n):
            a, b, c = rng.sample(nps, 3)
            v1, v2 = rng.choice(tvs), rng.choice(tvs)
            m = rng.choice(MOD_TR)
            # Label 1 = NPI licensed (`ever`), Label 0 = unlicensed (`already`)
            if kind == "simple_neg":
                toks, y = ["no", a, "has", "<MASK>"], 1
            elif kind == "simple_pos":
                toks, y = ["the", a, "has", "<MASK>"], 0
            elif kind == "rel_matrix_neg":
                # Matrix subject has `no` -> LICENSES NPI across embedded clause
                toks, y = ["no", a, "that", "the", b, v1, "has", "<MASK>"], 1
            elif kind == "rel_distractor_neg":
                # `no` trapped INSIDE relative clause -> does NOT license matrix NPI!
                toks, y = ["the", a, "that", "no", b, v1, "has", "<MASK>"], 0
            elif kind == "ood_deep_matrix_neg":
                toks, y = ["no", a, "that", "the", b, v1, "and", "the", c, v2, m, "has", "<MASK>"], 1
            elif kind == "ood_deep_distractor_neg":
                toks, y = ["the", a, "that", "the", b, v1, "and", "no", c, v2, m, "has", "<MASK>"], 0
            elif kind == "ood_fronted_neg":
                # Fronted clause contains `no` (does NOT c-command matrix verb!)
                toks, y = ["after", "no", b, v1, "the", c, ",", "the", a, "has", "<MASK>"], 0
            elif kind == "ood_fronted_matrix_neg":
                toks, y = ["after", "the", b, v1, "the", c, ",", "no", a, "has", "<MASK>"], 1
            else:
                raise ValueError(kind)
            out.append((toks, y))
        return out

    vocab = sorted(set(["<PAD>", "<MASK>", "no", "the", "that", "has", "and", "after", ","] + NP_TR + NP_TE + TV_TR + TV_TE + MOD_TR))
    w2i = {w: i for i, w in enumerate(vocab)}
    tr = (
        gen(90, "train", "simple_neg") + gen(90, "train", "simple_pos")
        + gen(140, "train", "rel_matrix_neg") + gen(140, "train", "rel_distractor_neg")
    )
    rng.shuffle(tr)
    te_sets = {
        "id_rel_scope": gen(150, "test", "rel_matrix_neg") + gen(150, "test", "rel_distractor_neg"),
        "ood_deep_scope": gen(150, "test", "ood_deep_matrix_neg") + gen(150, "test", "ood_deep_distractor_neg"),
        "ood_fronted_scope": gen(150, "test", "ood_fronted_neg") + gen(150, "test", "ood_fronted_matrix_neg"),
    }
    max_len = 16
    x_tr, y_tr, l_tr = _pack_cls(tr, w2i, max_len)
    packed_te = {k: _pack_cls(v, w2i, max_len) for k, v in te_sets.items()}

    out = {}
    for v in VARIANTS:
        per_seed = []
        n_p = 0
        for seed in SEEDS:
            set_seed(seed)
            m = MinimalPairClassifier(len(vocab), v, causal=True)
            n_p = sum(p.numel() for p in m.parameters())
            opt = torch.optim.AdamW(m.parameters(), lr=4e-3, weight_decay=1e-2)
            for _ in range(180):
                m.train()
                idx = torch.randperm(len(x_tr))[:40]
                opt.zero_grad()
                logits, curv = m(x_tr[idx], l_tr[idx])
                loss = F.cross_entropy(logits, y_tr[idx])
                if v == "spin4_taha_curv":
                    loss = loss + CURV_W * curv
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            m.eval()
            row = {"seed": seed}
            with torch.no_grad():
                for k, (xt, yt, lt) in packed_te.items():
                    row[k] = round(float((m(xt, lt)[0].argmax(-1) == yt).float().mean().item()) * 100.0, 2)
            per_seed.append(row)
        stats = {
            "params": n_p,
            "per_seed": per_seed,
            **{k: round(float(np.mean([r[k] for r in per_seed])), 1) for k in te_sets},
            **{f"{k}_std": round(float(np.std([r[k] for r in per_seed])), 1) for k in te_sets},
        }
        out[v] = stats
        print(f"  {v:16s} ({n_p:>6,}p) | ID_rel={stats['id_rel_scope']:5.1f}%±{stats['id_rel_scope_std']:4.1f}% | "
              f"OOD_deep={stats['ood_deep_scope']:5.1f}%±{stats['ood_deep_scope_std']:4.1f}% | "
              f"OOD_front={stats['ood_fronted_scope']:5.1f}%±{stats['ood_fronted_scope_std']:4.1f}%", flush=True)
    return out


# =============================================================================
# TASKS L3 & L4: ISLAND / RELATIVE-CLAUSE NESTING + UNSEEN CLAUSE REORDERING
# =============================================================================

ENTS_TR = ["dog", "cat", "wolf", "fox", "bear", "lion", "boy", "girl", "chef", "guard", "pilot", "artist"]
ENTS_TE = ["tiger", "horse", "deer", "duck", "man", "woman", "nurse", "driver"]
VERBS_TR = ["chased", "bit", "saw", "pushed", "helped", "scared"]
VERBS_TE = ["kicked", "saved"]
PREAMBLES = [[], ["today", ","], ["quietly", ","], ["in", "the", "park", ","], ["near", "the", "river", ","]]


def _gen_ptr(rng: random.Random, n: int, split: str, kind: str):
    ents = ENTS_TR if split == "train" else ENTS_TE
    vs = VERBS_TR if split == "train" else VERBS_TE
    out = []
    for _ in range(n):
        a, b, c, d = rng.sample(ents, 4)
        v1, v2, v3 = [rng.choice(vs) for _ in range(3)]
        pre = rng.choice(PREAMBLES)
        if kind == "active":
            core, noun_idx = ["the", a, v1, "the", b], [1, 4]
        elif kind == "subj_rel":
            core, noun_idx = ["the", a, "that", v2, "the", c, v1, "the", b], [1, 5, 8]
        elif kind == "obj_rel":
            core, noun_idx = ["the", a, "that", "the", c, v2, v1, "the", b], [1, 4, 8]
        elif kind == "trailing_sub":
            core, noun_idx = ["the", a, v1, "the", b, "after", v2, "the", c], [1, 4, 8]
        elif kind == "depth2_island":
            core, noun_idx = ["the", a, "that", "the", c, "that", "the", d, v3, v2, v1, "the", b], [1, 4, 7, 12]
        elif kind == "fronted_sub":
            pre, core, noun_idx = [], ["after", v2, "the", c, ",", "the", a, v1, "the", b], [3, 6, 9]
        elif kind == "fronted_pp_rel":
            pre, core, noun_idx = ["near", "the", "river", ","], ["after", v2, "the", c, ",", "the", a, "that", v3, "the", d, v1, "the", b], [3, 6, 10, 13]
        else:
            raise ValueError(kind)
        toks = pre + core
        cand_pos = [len(pre) + j for j in noun_idx]
        tgt_pos = [j for j in cand_pos if toks[j] == a][0]
        out.append((toks, cand_pos, tgt_pos))
    return out


def _pack_ptr(samples, w2i, max_len=20):
    B = len(samples)
    xs = torch.zeros((B, max_len), dtype=torch.long)
    cp = torch.zeros((B, 4), dtype=torch.long)
    ys = torch.zeros(B, dtype=torch.long)
    ls = torch.zeros(B, dtype=torch.long)
    for i, (toks, cands, tgt) in enumerate(samples):
        xs[i, : len(toks)] = torch.tensor([w2i[t] for t in toks])
        cp[i] = torch.tensor((cands + [cands[-1]] * 4)[:4])
        ys[i] = tgt
        ls[i] = len(toks)
    return xs, cp, ys, ls


def run_tasks_l3_l4_nesting_and_reordering() -> Dict:
    print("\n[L3 & L4] Island/Relative-Clause Nesting & Unseen Clause Reordering (5 Models, 3 Seeds)...", flush=True)
    words = sorted(set(ENTS_TR + ENTS_TE + VERBS_TR + VERBS_TE + [w for pr in PREAMBLES for w in pr] + ["the", "that", "after", ","]))
    vocab = ["<PAD>"] + words
    w2i = {w: i for i, w in enumerate(vocab)}

    rng = random.Random(2026)
    tr_full = (
        _gen_ptr(rng, 100, "train", "active")
        + _gen_ptr(rng, 100, "train", "subj_rel")
        + _gen_ptr(rng, 100, "train", "obj_rel")
        + _gen_ptr(rng, 100, "train", "trailing_sub")
    )
    rng.shuffle(tr_full)
    te_sets = {
        "id_canonical_mix": (
            _gen_ptr(rng, 75, "test", "active")
            + _gen_ptr(rng, 75, "test", "subj_rel")
            + _gen_ptr(rng, 75, "test", "obj_rel")
            + _gen_ptr(rng, 75, "test", "trailing_sub")
        ),
        "l3_ood_depth2_island": _gen_ptr(rng, 200, "test", "depth2_island"),
        "l4_ood_fronted_sub": _gen_ptr(rng, 200, "test", "fronted_sub"),
        "l4_ood_fronted_pp_rel": _gen_ptr(rng, 200, "test", "fronted_pp_rel"),
    }
    x_tr, cp_tr, y_tr, l_tr = _pack_ptr(tr_full, w2i)
    packed_te = {k: _pack_ptr(v, w2i) for k, v in te_sets.items()}

    out = {}
    for v in VARIANTS:
        per_seed = []
        n_p = 0
        for seed in SEEDS:
            set_seed(seed)
            m = PointerClassifier(len(vocab), v)
            n_p = sum(p.numel() for p in m.parameters())
            opt = torch.optim.AdamW(m.parameters(), lr=4e-3, weight_decay=1e-2)
            for _ in range(200):
                m.train()
                idx = torch.randperm(len(x_tr))[:32]
                opt.zero_grad()
                logits, curv = m(x_tr[idx], cp_tr[idx], l_tr[idx])
                loss = F.cross_entropy(logits, y_tr[idx])
                if v == "spin4_taha_curv":
                    loss = loss + CURV_W * curv
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            m.eval()
            row = {"seed": seed}
            with torch.no_grad():
                for k, (xt, cpt, yt, lt) in packed_te.items():
                    row[k] = round(float((m(xt, cpt, lt)[0].argmax(-1) == yt).float().mean().item()) * 100.0, 2)
            per_seed.append(row)
        stats = {
            "params": n_p,
            "per_seed": per_seed,
            **{k: round(float(np.mean([r[k] for r in per_seed])), 1) for k in te_sets},
            **{f"{k}_std": round(float(np.std([r[k] for r in per_seed])), 1) for k in te_sets},
        }
        out[v] = stats
        print(
            f"  {v:16s} ({n_p:>6,}p) | ID={stats['id_canonical_mix']:5.1f}% | "
            f"L3_D2={stats['l3_ood_depth2_island']:5.1f}%±{stats['l3_ood_depth2_island_std']:4.1f}% | "
            f"L4_front={stats['l4_ood_fronted_sub']:5.1f}%±{stats['l4_ood_fronted_sub_std']:4.1f}% | "
            f"L4_front_pp_rel={stats['l4_ood_fronted_pp_rel']:5.1f}%±{stats['l4_ood_fronted_pp_rel_std']:4.1f}%",
            flush=True,
        )
    return out


# =============================================================================
# STEP-0 124M GPT-2 INITIALIZATION SMOKE VERIFICATION (std=0.02 tied embeddings)
# =============================================================================

def run_124m_step0_smoke() -> Dict:
    print("\n[124M INIT SMOKE] Verifying GPT-2 std=0.02 tied-embedding init (expected ln(50257)=10.8249)...", flush=True)
    sys.path.insert(0, str(ROOT / "benchmarks"))
    from gpu_scaling_124m import GPTScaleLM

    expected_ce = math.log(50257)
    rows = {}
    for v in ("rope_tx", "alibi_tx", "abelian_so2_tx", "spin4_tx", "spin4_taha_curv"):
        torch.manual_seed(42)
        m = GPTScaleLM(vocab_size=50257, d_model=768, n_heads=12, n_layers=12, d_ff=3072, variant=v, bivector_rank=16)
        m.eval()
        torch.manual_seed(999)
        xb = torch.randint(0, 50257, (1, 32))
        yb = torch.randint(0, 50257, (1, 32))
        with torch.no_grad():
            logits = m(xb)
            ce = float(F.cross_entropy(logits.reshape(-1, 50257), yb.reshape(-1)).item())
            l16 = logits.to(torch.float16)
            ce16 = float(F.cross_entropy(l16.float().reshape(-1, 50257), yb.reshape(-1)).item())
            fin = bool(torch.isfinite(logits).all().item() and torch.isfinite(l16).all().item())
            rows[v] = {
                "params": sum(p.numel() for p in m.parameters()),
                "step0_val_ce_fp32": round(ce, 4),
                "step0_val_ce_fp16": round(ce16, 4),
                "err_vs_ln_V": round(ce - expected_ce, 4),
                "logit_std": round(float(logits.std().item()), 4),
                "logit_max_abs": round(float(logits.abs().max().item()), 4),
                "all_finite": fin,
            }
        print(f"  {v:16s} | params={rows[v]['params']:,} | ce32={ce:.4f} | ce16={ce16:.4f} | logit_max={rows[v]['logit_max_abs']:.3f} | finite={fin}", flush=True)
        del m
    return {"expected_ln_50257": round(expected_ce, 4), "models": rows}


def main() -> int:
    t0 = time.perf_counter()
    payload = {
        "version": "0.4.0",
        "software_manifest": {
            "spin4_transport_llm": s4.__version__,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "threads": 1,
            "seeds": list(SEEDS),
        },
        "l1_distractor_agreement": run_task_l1_agreement(),
        "l2_negation_scope_npi": run_task_l2_negation_scope(),
        "l3_l4_nesting_and_reordering": run_tasks_l3_l4_nesting_and_reordering(),
        "gpt2_124m_step0_init_smoke": run_124m_step0_smoke(),
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    out = ROOT / "benchmarks" / "results" / "linguistic_suite_benchmarks.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved v0.4.0 linguistic suite benchmark to {out} in {payload['total_wall_s']}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
