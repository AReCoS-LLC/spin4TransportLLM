#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Reproducible Benchmark Suite for Spin(4) Clifford Frame-Transport Attention.

Evaluates RoPE-initialized non-commutative Spin(4) dual-quaternion frame transport
head-to-head against standard AbsPos and Abelian SO(2) RoPE Transformers on:
  1. No-Shortcut English Role-Swap, Relative Clauses, Depth-2 & Fronted-Clause OOD
  2. Scarce-Data Nested-Clause Distractor Hallucination (zero hard mask)
  3. Real Open-Domain English Language Modeling (TinyStories, V=1024, zero oracle)
  4. Forward+Backward Throughput vs. 4x4 Cayley Matrix Solve

Saves verified metrics to benchmarks/results/spin4_benchmarks.json.
"""

from __future__ import annotations

import json
import math
import platform
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import spin4_transport as s4
from spin4_transport import Spin4TransformerBlock, apply_rope_so2
from spin4_transport.__main__ import run_verify

OUT_JSON = ROOT / "benchmarks" / "results" / "spin4_benchmarks.json"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# =============================================================================
# BASELINE ATTENTION BLOCKS (AbsPos & Abelian SO(2) RoPE)
# =============================================================================

class StandardBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, *, mode: str = "rope", causal: bool = True):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.dh = d_model // n_heads
        self.mode = mode
        self.causal = causal
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(B, T, 3, self.n_heads, self.dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if self.mode == "rope":
            q, k = apply_rope_so2(q, k)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.dh)
        if self.causal:
            scores = scores + torch.triu(torch.full((T, T), float("-inf"), device=x.device), diagonal=1)
        attn = F.softmax(scores, dim=-1)
        x = x + self.out(torch.matmul(attn, v).transpose(1, 2).reshape(B, T, D))
        x = x + self.ff(self.ln2(x))
        return x


def make_block(variant: str, d_model: int, n_heads: int, d_ff: int, causal: bool) -> nn.Module:
    if variant == "abs_tx":
        return StandardBlock(d_model, n_heads, d_ff, mode="abs", causal=causal)
    if variant == "rope_tx":
        return StandardBlock(d_model, n_heads, d_ff, mode="rope", causal=causal)
    if variant == "spin4_tx":
        return Spin4TransformerBlock(d_model, n_heads, d_ff, causal=causal, bivector_rank=12)
    raise ValueError(variant)


# =============================================================================
# BENCHMARK 1: NO-SHORTCUT ENGLISH ROLE-SWAP, RELATIVE CLAUSES, DEPTH-2 & FRONTED
# =============================================================================

ENTS_TR = ["dog", "cat", "wolf", "fox", "bear", "lion", "boy", "girl", "chef", "guard", "pilot", "artist"]
ENTS_TE = ["tiger", "horse", "deer", "duck", "man", "woman", "nurse", "driver"]
VERBS_TR = ["chased", "bit", "saw", "pushed", "helped", "scared"]
VERBS_TE = ["kicked", "saved"]
PREAMBLES = [[], ["today", ","], ["quietly", ","], ["in", "the", "park", ","], ["near", "the", "river", ","]]


def gen_syntax_samples(rng: random.Random, n: int, split: str, kind: str):
    ents = ENTS_TR if split == "train" else ENTS_TE
    vs = VERBS_TR if split == "train" else VERBS_TE
    out = []
    for _ in range(n):
        a, b, c, d = rng.sample(ents, 4)
        v1, v2, v3 = [rng.choice(vs) for _ in range(3)]
        pre = rng.choice(PREAMBLES)
        if kind == "active":
            core = ["the", a, v1, "the", b]
            noun_idx = [1, 4]
        elif kind == "subj_rel":
            core = ["the", a, "that", v2, "the", c, v1, "the", b]
            noun_idx = [1, 5, 8]
        elif kind == "obj_rel":
            core = ["the", a, "that", "the", c, v2, v1, "the", b]
            noun_idx = [1, 4, 8]
        elif kind == "depth2_rel":
            core = ["the", a, "that", "the", c, "that", "the", d, v3, v2, v1, "the", b]
            noun_idx = [1, 4, 7, 12]
        elif kind == "fronted_clause":
            pre = []
            core = ["after", v2, "the", c, ",", "the", a, v1, "the", b]
            noun_idx = [3, 6, 9]
        else:
            raise ValueError(kind)
        toks = pre + core
        cand_pos = [len(pre) + j for j in noun_idx]
        tgt_pos = [j for j in cand_pos if toks[j] == a][0]
        out.append((toks, cand_pos, tgt_pos))
    return out


class SyntaxPointerModel(nn.Module):
    def __init__(self, vocab_size: int, variant: str, d_model: int = 48, n_heads: int = 3):
        super().__init__()
        self.variant = variant
        self.d_model = d_model
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(24, d_model) if variant == "abs_tx" else None
        self.blk1 = make_block(variant, d_model, n_heads, d_ff=96, causal=False)
        self.blk2 = make_block(variant, d_model, n_heads, d_ff=96, causal=False)
        self.ln_f = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, cand_pos: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        B, T = x.shape
        h = self.emb(x)
        if self.pos is not None:
            h = h + self.pos(torch.arange(T, device=x.device).unsqueeze(0).expand(B, T))
        h = self.ln_f(self.blk2(self.blk1(h)))
        b_idx = torch.arange(B, device=x.device)
        q = self.q_proj(h[b_idx, lengths - 1]).unsqueeze(1)
        k = self.k_proj(h)
        scores = torch.matmul(q, k.transpose(-1, -2)).squeeze(1) / math.sqrt(self.d_model)
        mask = torch.full_like(scores, -1e9)
        mask.scatter_(1, cand_pos, 0.0)
        return scores + mask


def pack_b1(samples, w2i, max_len=20):
    B = len(samples)
    xs = torch.zeros((B, max_len), dtype=torch.long)
    cp = torch.zeros((B, 4), dtype=torch.long)
    ys = torch.zeros(B, dtype=torch.long)
    ls = torch.zeros(B, dtype=torch.long)
    for i, (toks, cands, tgt) in enumerate(samples):
        L = len(toks)
        xs[i, :L] = torch.tensor([w2i[t] for t in toks])
        cp[i] = torch.tensor((cands + [cands[-1]] * 4)[:4])
        ys[i] = tgt
        ls[i] = L
    return xs, cp, ys, ls


def run_benchmark_1() -> Dict:
    print("\n[BENCH 1] No-Shortcut English Role-Swap, Relative Clauses, Depth-2 & Fronted OOD...", flush=True)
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
    packed_te = {k: pack_b1(v, w2i) for k, v in te_sets.items()}

    out = {}
    for n_tr in (120, 360):
        x_tr, cp_tr, y_tr, l_tr = pack_b1(tr_full[:n_tr], w2i)
        out[f"N_{n_tr}"] = {}
        print(f"  --- N = {n_tr} ---", flush=True)
        for v in ("abs_tx", "rope_tx", "spin4_tx"):
            per = {k: [] for k in te_sets}
            n_p = 0
            for seed in (11, 22, 33):
                set_seed(seed)
                m = SyntaxPointerModel(len(vocab), v)
                n_p = sum(p.numel() for p in m.parameters())
                opt = torch.optim.AdamW(m.parameters(), lr=4e-3, weight_decay=1e-2)
                for _ in range(180):
                    m.train()
                    idx = torch.randperm(n_tr)[:32]
                    opt.zero_grad()
                    F.cross_entropy(m(x_tr[idx], cp_tr[idx], l_tr[idx]), y_tr[idx]).backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step()
                m.eval()
                with torch.no_grad():
                    for k, (xt, cpt, yt, lt) in packed_te.items():
                        per[k].append(float((m(xt, cpt, lt).argmax(-1) == yt).float().mean().item()) * 100.0)
            row = {
                "params": n_p,
                **{k: round(float(np.mean(vs)), 1) for k, vs in per.items()},
                **{f"{k}_std": round(float(np.std(vs)), 1) for k, vs in per.items()},
            }
            out[f"N_{n_tr}"][v] = row
            print(f"    {v:<10} ({n_p:>6,}p): ID={row['id_mix_unseen']:5.1f}%±{row['id_mix_unseen_std']:4.1f}% | "
                  f"Depth2={row['ood_depth2']:5.1f}%±{row['ood_depth2_std']:4.1f}% | "
                  f"Fronted={row['ood_fronted']:5.1f}%±{row['ood_fronted_std']:4.1f}%", flush=True)
    return out


# =============================================================================
# BENCHMARK 2: SCARCE-DATA NESTED-CLAUSE DISTRACTOR HALLUCINATION (ZERO HARD MASK)
# =============================================================================

SUBJS_A = ["John", "Ali", "Omar", "David"]
SUBJS_B = ["Mary", "Sara", "Elena", "Nora"]
CAT_SPEC = [
    ("Liquid", ["drinks", "pours", "sips"], "water", "tea", ["water", "tea", "juice", "milk"]),
    ("Food",   ["eats", "bakes", "cooks"],  "bread", "cake", ["bread", "cake", "rice", "soup"]),
    ("Text",   ["reads", "writes", "edits"], "book", "letter", ["book", "letter", "note", "report"]),
    ("Botany", ["waters", "plants"],        "tree", "flower", ["tree", "flower", "rose", "grass"]),
]


def gen_distractor_data(seed: int = 99):
    rng = random.Random(seed)
    all_objs = [w for _, _, _, _, ws in CAT_SPEC for w in ws]
    obj_to_cat = {w: cat for cat, _, _, _, ws in CAT_SPEC for w in ws}

    def dist_obj(cat):
        return rng.choice([w for w in all_objs if obj_to_cat[w] != cat])

    tr, te_id, te_ood = [], [], []
    for grp, subs in [(0, SUBJS_A), (1, SUBJS_B)]:
        for s in subs:
            for cat, verbs, pa, pb, _ in CAT_SPEC:
                tgt = pa if grp == 0 else pb
                for v in verbs:
                    d1, d2, d3 = dist_obj(cat), dist_obj(cat), dist_obj(cat)
                    s0 = ([s, v, "the"], tgt, cat)
                    s1 = ([s, ",", "who", "hates", d1, ",", v, "the"], tgt, cat)
                    s2 = ([s, "who", "loves", d2, v, "the"], tgt, cat)
                    s3 = ([s, ",", "who", "hates", d1, "and", "loves", d3, ",", "quickly", v, "the", "cold"], tgt, cat)
                    for it in (s0, s1, s2):
                        (tr if rng.random() < 0.55 else te_id).append(it)
                    te_ood.append(s3)
    rng.shuffle(tr)
    vocab = ["<PAD>"] + sorted(set([w for ds in (tr, te_id, te_ood) for t, _, _ in ds for w in t] + all_objs))
    w2i = {w: i for i, w in enumerate(vocab)}
    return vocab, w2i, obj_to_cat, tr, te_id, te_ood


class DistractorLM(nn.Module):
    def __init__(self, vocab_size: int, variant: str, d_model: int = 48, n_heads: int = 3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(24, d_model) if variant == "abs_tx" else None
        self.blk1 = make_block(variant, d_model, n_heads, d_ff=96, causal=True)
        self.blk2 = make_block(variant, d_model, n_heads, d_ff=96, causal=True)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        B, T = x.shape
        h = self.emb(x)
        if self.pos is not None:
            h = h + self.pos(torch.arange(T, device=x.device).unsqueeze(0).expand(B, T))
        h = self.ln_f(self.blk2(self.blk1(h)))
        return self.head(h[torch.arange(B, device=x.device), lengths - 1])


def pack_b2(ds, w2i, max_len=16):
    B = len(ds)
    xs = torch.zeros((B, max_len), dtype=torch.long)
    ys = torch.zeros(B, dtype=torch.long)
    ls = torch.zeros(B, dtype=torch.long)
    cats = []
    for i, (toks, tgt, cat) in enumerate(ds):
        xs[i, :len(toks)] = torch.tensor([w2i[t] for t in toks])
        ys[i] = w2i[tgt]
        ls[i] = len(toks)
        cats.append(cat)
    return xs, ys, ls, cats


def run_benchmark_2() -> Dict:
    print("\n[BENCH 2] Scarce-Data Nested-Clause Distractor Hallucination (zero hard mask)...", flush=True)
    vocab, w2i, obj_to_cat, tr, te_id, te_ood = gen_distractor_data()
    x_id, y_id, l_id, c_id = pack_b2(te_id, w2i)
    x_oo, y_oo, l_oo, c_oo = pack_b2(te_ood, w2i)

    def eval_s(m, x, y, l, cats):
        with torch.no_grad():
            p = m(x, l).argmax(-1)
            ex = float((p == y).float().mean().item()) * 100.0
            hl = 100.0 * sum(1 for i, c in enumerate(cats) if obj_to_cat.get(vocab[int(p[i].item())]) != c) / len(cats)
            return ex, hl

    out = {}
    for n_tr in (60, min(140, len(tr))):
        x_tr, y_tr, l_tr, _ = pack_b2(tr[:n_tr], w2i)
        out[f"N_{n_tr}"] = {}
        print(f"  --- N = {n_tr} ---", flush=True)
        for v in ("abs_tx", "rope_tx", "spin4_tx"):
            ei, hi, eo, ho = [], [], [], []
            n_p = 0
            for seed in (11, 22, 33):
                set_seed(seed)
                m = DistractorLM(len(vocab), v)
                n_p = sum(p.numel() for p in m.parameters())
                opt = torch.optim.AdamW(m.parameters(), lr=5e-3, weight_decay=1e-2)
                for _ in range(180):
                    m.train()
                    idx = torch.randperm(n_tr)[:32]
                    opt.zero_grad()
                    F.cross_entropy(m(x_tr[idx], l_tr[idx]), y_tr[idx]).backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step()
                m.eval()
                e1, h1 = eval_s(m, x_id, y_id, l_id, c_id)
                e2, h2 = eval_s(m, x_oo, y_oo, l_oo, c_oo)
                ei.append(e1); hi.append(h1); eo.append(e2); ho.append(h2)
            row = {
                "params": n_p,
                "unseen_exact_pct": round(float(np.mean(ei)), 1),
                "unseen_halluc_pct": round(float(np.mean(hi)), 1),
                "ood_long_exact_pct": round(float(np.mean(eo)), 1),
                "ood_long_exact_std": round(float(np.std(eo)), 1),
                "ood_long_halluc_pct": round(float(np.mean(ho)), 1),
                "ood_long_halluc_std": round(float(np.std(ho)), 1),
            }
            out[f"N_{n_tr}"][v] = row
            print(f"    {v:<10} ({n_p:>6,}p): ID exact={row['unseen_exact_pct']:5.1f}% hal={row['unseen_halluc_pct']:4.1f}% | "
                  f"OOD-long exact={row['ood_long_exact_pct']:5.1f}%±{row['ood_long_exact_std']:4.1f}% "
                  f"hal={row['ood_long_halluc_pct']:5.1f}%±{row['ood_long_halluc_std']:4.1f}%", flush=True)
    return out


# =============================================================================
# BENCHMARK 3: REAL OPEN-DOMAIN ENGLISH (TINYSTORIES V=1024, ZERO ORACLE)
# =============================================================================

class CausalLM(nn.Module):
    def __init__(self, vocab_size: int, seq_len: int, variant: str, d_model: int = 48, n_heads: int = 3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(seq_len, d_model) if variant == "abs_tx" else None
        self.blk1 = make_block(variant, d_model, n_heads, d_ff=96, causal=True)
        self.blk2 = make_block(variant, d_model, n_heads, d_ff=96, causal=True)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape
        h = self.emb(x)
        if self.pos is not None:
            h = h + self.pos(torch.arange(T, device=x.device).unsqueeze(0).expand(B, T))
        return self.head(self.ln_f(self.blk2(self.blk1(h))))


def run_benchmark_3_tinystories() -> Dict:
    print("\n[BENCH 3] Real Open-Domain English (TinyStories, V=1024, ZERO oracle, 3 seeds)...", flush=True)
    ts_path = hf_hub_download(
        repo_id="roneneldan/TinyStories",
        filename="TinyStories-valid.txt",
        repo_type="dataset",
        local_files_only=True,
    )
    with open(ts_path, "r", encoding="utf-8") as f:
        raw = f.read(350000)
    toks = re.findall(r"[A-Za-z']+|[.,!?;:\"]", raw.lower())
    V, T, B = 1024, 24, 32
    tr_raw = toks[:16000]
    va_raw = toks[17000:23000]
    counts = Counter(tr_raw)
    vocab = ["<UNK>"] + [w for w, _ in counts.most_common(V - 1)]
    w2i = {w: i for i, w in enumerate(vocab)}
    tr_ids = np.array([w2i.get(w, 0) for w in tr_raw], dtype=np.int64)
    va_ids = np.array([w2i.get(w, 0) for w in va_raw], dtype=np.int64)
    unk_tr = round(100.0 * float(np.mean(tr_ids == 0)), 2)
    unk_va = round(100.0 * float(np.mean(va_ids == 0)), 2)

    def mk_batches(ids, rng=None):
        n_seq = (len(ids) - 1) // T
        xs = np.stack([ids[i * T : (i + 1) * T] for i in range(n_seq)])
        ys = np.stack([ids[i * T + 1 : (i + 1) * T + 1] for i in range(n_seq)])
        if rng is not None:
            p = rng.permutation(n_seq)
            xs, ys = xs[p], ys[p]
        return [(torch.from_numpy(xs[i:i+B]), torch.from_numpy(ys[i:i+B])) for i in range(0, n_seq - B + 1, B)]

    va_batches = mk_batches(va_ids)
    out = {"vocab_size": V, "train_tokens": len(tr_ids), "val_tokens": len(va_ids), "unk_train_pct": unk_tr, "unk_val_pct": unk_va, "models": {}}

    for v in ("abs_tx", "rope_tx", "spin4_tx"):
        best_ppls, curves = [], []
        n_p = 0
        for seed in (11, 22, 33):
            set_seed(seed)
            m = CausalLM(V, T, v)
            n_p = sum(p.numel() for p in m.parameters())
            opt = torch.optim.AdamW(m.parameters(), lr=4e-3, weight_decay=1e-2)
            ep_rng = np.random.default_rng(seed + 100)
            best_ce = 1e9
            curve = []
            for ep in range(1, 13):
                m.train()
                for xb, yb in mk_batches(tr_ids, ep_rng):
                    opt.zero_grad()
                    F.cross_entropy(m(xb).reshape(-1, V), yb.reshape(-1)).backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step()
                if ep in (2, 4, 6, 8, 10, 12):
                    m.eval()
                    tot_ce, tot_n = 0.0, 0
                    with torch.no_grad():
                        for xb, yb in va_batches:
                            tot_ce += float(F.cross_entropy(m(xb).reshape(-1, V), yb.reshape(-1), reduction="sum").item())
                            tot_n += xb.numel()
                    ce = tot_ce / tot_n
                    best_ce = min(best_ce, ce)
                    curve.append((ep, round(math.exp(ce), 2)))
            best_ppls.append(math.exp(best_ce))
            curves.append(curve)
        mean_curve = {str(ep): round(float(np.mean([c[i][1] for c in curves])), 2) for i, (ep, _) in enumerate(curves[0])}
        out["models"][v] = {
            "params": n_p,
            "best_val_ppl_mean": round(float(np.mean(best_ppls)), 2),
            "best_val_ppl_std": round(float(np.std(best_ppls)), 2),
            "ppl_by_epoch": mean_curve,
        }
        print(f"  {v:<10} ({n_p:>7,}p): best PPL={out['models'][v]['best_val_ppl_mean']:6.2f}±{out['models'][v]['best_val_ppl_std']:4.2f} | {mean_curve}", flush=True)
    return out


# =============================================================================
# BENCHMARK 4: THROUGHPUT — SPIN(4) DUAL-QUATERNION vs 4x4 CAYLEY linalg.solve
# =============================================================================

def run_benchmark_4_speed() -> Dict:
    print("\n[BENCH 4] CPU Forward+Backward Latency: Spin(4) Dual-Quaternion vs 4x4 Cayley Solve vs RoPE...", flush=True)
    B, T, D, H = 16, 64, 128, 4
    x = torch.randn(B, T, D, requires_grad=True)

    blk_rope = StandardBlock(D, H, 256, mode="rope", causal=True)
    blk_s4 = Spin4TransformerBlock(D, H, 256, causal=True, bivector_rank=16)

    def time_blk(blk, iters=15):
        # warmup
        for _ in range(3):
            blk(x).sum().backward()
            blk.zero_grad(set_to_none=True)
            x.grad = None
        t0 = time.perf_counter()
        for _ in range(iters):
            blk(x).sum().backward()
            blk.zero_grad(set_to_none=True)
            x.grad = None
        return (time.perf_counter() - t0) * 1000.0 / iters

    # Naive 4x4 matrix Cayley linalg.solve step timing on identical shape (B, H, NB=8, T, 4, 4)
    A = torch.randn(B, H, 8, T, 4, 4, requires_grad=True)
    eye = torch.eye(4).expand_as(A)
    for _ in range(3):
        sk = 0.5 * (A - A.transpose(-1, -2))
        Q = torch.linalg.solve(eye + sk, eye - sk)
        Q.sum().backward()
        A.grad = None
    t0 = time.perf_counter()
    for _ in range(15):
        sk = 0.5 * (A - A.transpose(-1, -2))
        Q = torch.linalg.solve(eye + sk, eye - sk)
        Q.sum().backward()
        A.grad = None
    ms_cayley4 = (time.perf_counter() - t0) * 1000.0 / 15

    ms_rope = time_blk(blk_rope)
    ms_spin4 = time_blk(blk_s4)
    res = {
        "shape": f"B={B}, T={T}, D={D}, H={H}",
        "rope_block_fwd_bwd_ms": round(ms_rope, 2),
        "spin4_block_fwd_bwd_ms": round(ms_spin4, 2),
        "naive_4x4_cayley_solve_only_ms": round(ms_cayley4, 2),
        "spin4_vs_naive_cayley_speedup_x": round(ms_cayley4 / max(ms_spin4 - ms_rope, 1e-3), 2),
    }
    print(f"  RoPE block: {res['rope_block_fwd_bwd_ms']} ms | Spin(4) block: {res['spin4_block_fwd_bwd_ms']} ms | "
          f"Naive 4x4 Cayley solve alone: {res['naive_4x4_cayley_solve_only_ms']} ms", flush=True)
    return res


def main() -> int:
    t0 = time.perf_counter()
    payload = {
        "software_manifest": {
            "spin4_transport_llm": s4.__version__,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "math_verification": run_verify(),
        "bench1_noshortcut_syntax": run_benchmark_1(),
        "bench2_distractor_hallucination": run_benchmark_2(),
        "bench3_tinystories_open_domain": run_benchmark_3_tinystories(),
        "bench4_throughput": run_benchmark_4_speed(),
    }
    payload["total_wall_s"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved verified Spin(4) benchmark suite to {OUT_JSON} in {payload['total_wall_s']}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
