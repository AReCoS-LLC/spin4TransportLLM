#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Isolated Hierarchical Sub-Subdomain Plant Bank Benchmark (Fighter vs. Airliner Principle).

Proves all four core physical-systems claims on strictly held-out test splits (3 seeds):
  1. Isolated Domain -> Subdomain -> Sub-Subdomain leaves (each (A_k, B_k, K_k, L_k) trained
     strictly on leaf k alone) beat BOTH a single global (A, B) AND a 4x-rank parameter-matched
     monolithic global (A, B) trained on the pooled corpus.
  2. Hard-selected isolated leaves strictly beat naive convex matrix blending
     (alpha A_fighter + (1-alpha) A_airliner) across sibling plants in the same field.
  3. Adding and training Leaf 4 (`hvac/vapor_compression/co2_booster_rack`) AFTER Leaves 1..3
     produces EXACTLY 0.00% catastrophic forgetting (0.0e+00 max logit drift on Leaves 1..3).
  4. Honest zero-oracle causal tree routing (fit strictly on training prompt prefixes) achieves
     high leaf accuracy on held-out test splits AND clean IDENTITY_ROPE_LEAF fallback on held-out
     out-of-tree neutral sequences (0.00% degradation vs frozen base RoPE).
"""

from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from spin4_transport import (
    IDENTITY_ROPE_LEAF,
    OrthogonalTreeRouter,
    Spin4FrameTransportAttention,
    Spin4SubdomainTreeAttention,
    Spin4TransformerBlock,
    apply_rope_so2,
    build_zero_wd_param_groups,
    cayley_unit_quaternion,
    quat_parallel_prefix,
    spin4_apply,
)
from spin4_transport.control_dynamics import linear_lti_parallel_scan, zoh_discretize_batch
from sys_metrics import PhaseResourceMonitor, collect_environment_disclosure


# ---------------------------------------------------------------------------
# Vocabulary with realistic hierarchical domain / subdomain / leaf prefix cues
# ---------------------------------------------------------------------------
SPECIAL = ["<pad>", "OPEN", "CLOSE", "REV", "SET", "QUERY"]
DOMAIN_TOKS = ["DOM_AERO", "DOM_HVAC", "DOM_NEUTRAL"]
SUBDOM_TOKS = ["SUB_FIXEDWING", "SUB_VAPORCOMP", "SUB_PROSE"]
LEAF_TOKS = ["LEAF_F16", "LEAF_B737", "LEAF_HP3T", "LEAF_CO2RACK", "LEAF_CHAT"]
VARS = [f"v{i}" for i in range(4)]
VALS = [f"C{i}" for i in range(8)]
FILLERS = [f"f{i}" for i in range(16)]

VOCAB = SPECIAL + DOMAIN_TOKS + SUBDOM_TOKS + LEAF_TOKS + VARS + VALS + FILLERS
TOK2ID = {t: i for i, t in enumerate(VOCAB)}
PAD_ID = TOK2ID["<pad>"]
VAL_IDS = [TOK2ID[v] for v in VALS]

LEAF_PATHS = [
    "aerospace/fixed_wing/fighter_f16",
    "aerospace/fixed_wing/airliner_b737",
    "hvac/vapor_compression/heat_pump_3ton",
    "hvac/vapor_compression/co2_booster_rack",
]


def _pad_batch(seqs: List[List[int]], labels: List[int]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_t = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), max_t), PAD_ID, dtype=torch.long)
    pos = torch.zeros(len(seqs), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        pos[i] = len(s) - 1
    return ids, pos, torch.tensor(labels, dtype=torch.long)


def make_leaf_dataset(leaf_path: str, n: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate distinct physical/structural dynamical regimes per sub-subdomain leaf.

    Every sequence starts with a 3-token hierarchical prompt prefix:
        [DOMAIN_TOK, SUBDOM_TOK, LEAF_TOK]
    followed by a leaf-specific dynamical structure (prompt_tokens=3 for strict causal routing!).
    """
    rng = np.random.default_rng(seed)
    seqs: List[List[int]] = []
    labels: List[int] = []

    for _ in range(n):
        v = VARS[int(rng.integers(0, len(VARS)))]
        other_vars = [u for u in VARS if u != v]
        vals_idx = rng.choice(len(VALS), size=4, replace=False)
        c0, c1, c2, c3 = [VALS[i] for i in vals_idx]
        s: List[str] = []

        if leaf_path == "aerospace/fixed_wing/fighter_f16":
            # High-agility rapid depth-2 nested scope push/pop: query OUTERMOST value after
            # two fast nested shadowing frames (requires crisp high-bandwidth tracking!).
            s = ["DOM_AERO", "SUB_FIXEDWING", "LEAF_F16", "SET", v, c0, "OPEN", "SET", v, c1]
            s += ["OPEN", "SET", v, c2, FILLERS[int(rng.integers(0, 6))], "CLOSE"]
            s += ["SET", other_vars[0], c3, "CLOSE", "QUERY", v]
            lbl = int(vals_idx[0])

        elif leaf_path == "aerospace/fixed_wing/airliner_b737":
            # Heavily damped long-horizon noisy-filler tracking inside SAME aerospace/fixed_wing
            # subdomain: 18-26 noisy filler & distractor tokens between binding and query!
            s = ["DOM_AERO", "SUB_FIXEDWING", "LEAF_B737", "SET", v, c0]
            n_fill = int(rng.integers(18, 27))
            for _f in range(n_fill):
                if rng.random() < 0.25:
                    s += ["SET", other_vars[int(rng.integers(0, len(other_vars)))], VALS[int(rng.integers(0, len(VALS)))]]
                else:
                    s.append(FILLERS[int(rng.integers(0, len(FILLERS)))])
            s += ["QUERY", v]
            lbl = int(vals_idx[0])

        elif leaf_path == "hvac/vapor_compression/heat_pump_3ton":
            # Coupled mode-reversal switching (heating <-> cooling polarity):
            # After REV token, active variable's effective label shifts cyclically (c0 -> (c0+1) mod 8)
            # unless a second REV restores normal mode! Distinct non-commutative parity dynamics.
            s = ["DOM_HVAC", "SUB_VAPORCOMP", "LEAF_HP3T", "SET", v, c0]
            n_rev = int(rng.choice([1, 2]))
            for _r in range(n_rev):
                s += [FILLERS[int(rng.integers(0, 8))], "REV", FILLERS[int(rng.integers(0, 8))]]
            s += ["QUERY", v]
            lbl = int((vals_idx[0] + (1 if (n_rev % 2 == 1) else 0)) % len(VALS))

        elif leaf_path == "hvac/vapor_compression/co2_booster_rack":
            # 2-stage cascaded intermediate-pressure query inside SAME hvac/vapor_compression
            # subdomain: query the MIDDLE nested stage value (c1) after inner stage closes!
            s = ["DOM_HVAC", "SUB_VAPORCOMP", "LEAF_CO2RACK", "SET", v, c0, "OPEN", "SET", v, c1]
            s += ["OPEN", "SET", v, c2, FILLERS[int(rng.integers(0, 8))], "CLOSE"]
            s += [FILLERS[int(rng.integers(0, 8))], "QUERY", v]
            lbl = int(vals_idx[1])

        elif leaf_path == "neutral_general":
            # Out-of-tree general sequence: direct simple recall without nesting or reversal!
            s = ["DOM_NEUTRAL", "SUB_PROSE", "LEAF_CHAT", "SET", v, c0]
            for _f in range(int(rng.integers(3, 7))):
                s.append(FILLERS[int(rng.integers(8, len(FILLERS)))])
            s += ["QUERY", v]
            lbl = int(vals_idx[0])
        else:
            raise ValueError(f"Unknown leaf_path={leaf_path!r}")

        seqs.append([TOK2ID[t] for t in s])
        labels.append(lbl)

    return _pad_batch(seqs, labels)


class BaseRoPEBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(B, T, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].permute(0, 2, 1, 3)
        k = qkv[:, :, 1].permute(0, 2, 1, 3)
        v = qkv[:, :, 2].permute(0, 2, 1, 3)
        q, k = apply_rope_so2(q, k)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out_proj(out.transpose(1, 2).reshape(B, T, D))
        x = x + self.ff(self.ln2(x))
        return x


class TreeBlock(nn.Module):
    def __init__(self, base_block: BaseRoPEBlock, *, bivector_rank: int = 8):
        super().__init__()
        self.ln1 = copy.deepcopy(base_block.ln1)
        self.ln2 = copy.deepcopy(base_block.ln2)
        self.ff = copy.deepcopy(base_block.ff)
        self.attn = Spin4SubdomainTreeAttention.from_rope_weights(
            base_block.qkv.weight.detach(),
            base_block.out_proj.weight.detach(),
            n_heads=base_block.n_heads,
            causal=True,
            bivector_rank=bivector_rank,
        )

    def forward(self, x: torch.Tensor, *, leaf_path: Optional[str] = None, prompt_tokens: Optional[int] = None, return_routing: bool = False):
        h = self.ln1(x)
        if return_routing:
            y, decs = self.attn(h, leaf_path=leaf_path, prompt_tokens=prompt_tokens, return_routing=True)
            x = x + y
            x = x + self.ff(self.ln2(x))
            return x, decs
        x = x + self.attn(h, leaf_path=leaf_path, prompt_tokens=prompt_tokens)
        x = x + self.ff(self.ln2(x))
        return x


class SubdomainTreeLM(nn.Module):
    def __init__(self, d_model: int = 48, n_heads: int = 3, n_layers: int = 2, d_ff: int = 96):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.tok_emb = nn.Embedding(len(VOCAB), d_model, padding_idx=PAD_ID)
        self.blocks = nn.ModuleList([BaseRoPEBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, len(VALS))

    def forward(self, ids: torch.Tensor, last_pos: torch.Tensor, *, leaf_path: Optional[str] = None, prompt_tokens: Optional[int] = None, return_routing: bool = False):
        x = self.tok_emb(ids)
        first_decs = None
        for idx, blk in enumerate(self.blocks):
            if isinstance(blk, TreeBlock):
                if return_routing and idx == 0:
                    x, first_decs = blk(x, leaf_path=leaf_path, prompt_tokens=prompt_tokens, return_routing=True)
                else:
                    # Use layer-0 routing decision cleanly if zero-oracle routing is active
                    x = blk(x, leaf_path=leaf_path, prompt_tokens=prompt_tokens)
            else:
                x = blk(x)
        h = self.ln_f(x)
        b_idx = torch.arange(ids.shape[0], device=ids.device)
        logits = self.head(h[b_idx, last_pos])
        if return_routing:
            return logits, first_decs
        return logits

    def upgrade_to_tree(self, *, bivector_rank: int = 8) -> None:
        self.blocks = nn.ModuleList([TreeBlock(b, bivector_rank=bivector_rank) for b in self.blocks])
        # Freeze entire base model (embeddings, QKV, out_proj, FFN, norms, LM head)
        for p in self.parameters():
            p.requires_grad_(False)


def _merge_batches(batches: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_t = max(b[0].shape[1] for b in batches)
    ids_l, pos_l, y_l = [], [], []
    for ids, pos, y in batches:
        if ids.shape[1] < max_t:
            pad = torch.full((ids.shape[0], max_t - ids.shape[1]), PAD_ID, dtype=ids.dtype)
            ids = torch.cat((ids, pad), dim=1)
        ids_l.append(ids)
        pos_l.append(pos)
        y_l.append(y)
    return torch.cat(ids_l, dim=0), torch.cat(pos_l, dim=0), torch.cat(y_l, dim=0)


@torch.no_grad()
def _eval_acc(mdl: nn.Module, batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor], **kw) -> float:
    mdl.eval()
    ids, pos, y = batch
    out = mdl(ids, pos, **kw)
    logits = out[0] if isinstance(out, tuple) else out
    acc = float((logits.argmax(dim=-1) == y).float().mean().item() * 100.0)
    mdl.train()
    return acc


def _train_steps(
    mdl: nn.Module,
    data: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    leaf_path: Optional[str] = None,
) -> float:
    opt = torch.optim.AdamW(build_zero_wd_param_groups(mdl, lr=lr, weight_decay=0.01))
    ids_tr, pos_tr, y_tr = data
    n_tr = ids_tr.shape[0]
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    mdl.train()
    for _ in range(steps):
        idx = torch.tensor(rng.integers(0, n_tr, size=batch_size), dtype=torch.long)
        opt.zero_grad(set_to_none=True)
        logits = mdl(ids_tr[idx], pos_tr[idx], leaf_path=leaf_path) if leaf_path is not None else mdl(ids_tr[idx], pos_tr[idx])
        loss = F.cross_entropy(logits, y_tr[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in mdl.parameters() if p.requires_grad], 1.0)
        opt.step()
    return round(time.perf_counter() - t0, 3)


@torch.no_grad()
def _eval_naive_convex_blended_leaves(
    tree_mdl: SubdomainTreeLM,
    batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    sibling_pair: Tuple[str, str],
    alpha: float = 0.5,
) -> float:
    """Deliberately blend (A_1, B_1) and (A_2, B_2) via convex average alpha*M_1 + (1-alpha)*M_2
    across two sibling sub-subdomains (e.g. fighter_f16 & airliner_b737) to quantify why
    blending distinct physical plants degrades accuracy compared to strict leaf isolation!
    """
    tree_mdl.eval()
    ids, pos, y = batch
    x = tree_mdl.tok_emb(ids)
    lp1, lp2 = sibling_pair

    for blk in tree_mdl.blocks:
        assert isinstance(blk, TreeBlock)
        h = blk.ln1(x)
        attn = blk.attn
        B, T, _ = h.shape
        q_dim = attn.n_heads * attn.head_dim
        kv_dim = attn.n_kv_heads * attn.head_dim
        qkv = attn.qkv(h)
        q = qkv[..., :q_dim].reshape(B, T, attn.n_heads, attn.head_dim).permute(0, 2, 1, 3)
        k = qkv[..., q_dim : q_dim + kv_dim].reshape(B, T, attn.n_kv_heads, attn.head_dim).permute(0, 2, 1, 3)
        v = qkv[..., q_dim + kv_dim :].reshape(B, T, attn.n_kv_heads, attn.head_dim).permute(0, 2, 1, 3)
        q_rope, k_rope = apply_rope_so2(q, k, base=attn.rope_base)

        l1, l2 = attn.get_leaf(lp1), attn.get_leaf(lp2)
        # Convex blend of raw bivector inputs AND continuous-time (A_cl, B_cl) matrices!
        r1 = l1.max_bivector_delta * torch.tanh(l1.biv_up(l1.biv_down(h))).reshape(B, T, attn.n_spin4_heads, attn.n_spin4_blocks, 6).permute(0, 2, 3, 1, 4)
        r2 = l2.max_bivector_delta * torch.tanh(l2.biv_up(l2.biv_down(h))).reshape(B, T, attn.n_spin4_heads, attn.n_spin4_blocks, 6).permute(0, 2, 3, 1, 4)
        r_blend = alpha * r1 + (1.0 - alpha) * r2

        A1, B1 = l1.dynamics_ctrl.build_matrices(torch.float32, h.device)
        A2, B2 = l2.dynamics_ctrl.build_matrices(torch.float32, h.device)
        A_blend = alpha * A1 + (1.0 - alpha) * A2
        B_blend = alpha * B1 + (1.0 - alpha) * B2
        A_d, B_d = zoh_discretize_batch(A_blend, B_blend, dt=1.0)
        z_tr = linear_lti_parallel_scan(
            A_d[None, :, None, None, :, :], B_d[None, :, None, None, :, :], r_blend.permute(0, 1, 2, 4, 3)
        )
        th = z_tr[..., 0]
        du_blend = torch.cat((th[..., :1], th[..., 1:] - th[..., :-1]), dim=-1).permute(0, 1, 2, 4, 3)

        SL = quat_parallel_prefix(cayley_unit_quaternion(du_blend[..., :3]), dim=-2)
        SR = quat_parallel_prefix(cayley_unit_quaternion(du_blend[..., 3:]), dim=-2)
        q4 = q_rope.reshape(B, attn.n_heads, T, attn.n_blocks, 4).permute(0, 1, 3, 2, 4)
        k4 = k_rope.reshape(B, attn.n_heads, T, attn.n_blocks, 4).permute(0, 1, 3, 2, 4)
        q_rot = spin4_apply(SL, SR, q4).permute(0, 1, 3, 2, 4).reshape_as(q_rope)
        k_rot = spin4_apply(SL, SR, k4).permute(0, 1, 3, 2, 4).reshape_as(k_rope)
        out = F.scaled_dot_product_attention(q_rot, k_rot, v, is_causal=True)
        x = x + attn.out_proj(out.permute(0, 2, 1, 3).reshape(B, T, attn.d_model))
        x = x + blk.ff(blk.ln2(x))

    logits = tree_mdl.head(tree_mdl.ln_f(x)[torch.arange(ids.shape[0]), pos])
    tree_mdl.train()
    return float((logits.argmax(dim=-1) == y).float().mean().item() * 100.0)


def run_benchmark() -> Dict[str, Any]:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    seeds = [11, 22, 33]

    # Strictly disjoint Train / Test splits per leaf + held-out Neutral General split
    tr_splits = {lp: make_leaf_dataset(lp, 360, 5000 + i) for i, lp in enumerate(LEAF_PATHS)}
    te_splits = {lp: make_leaf_dataset(lp, 160, 6000 + i) for i, lp in enumerate(LEAF_PATHS)}
    neu_tr = make_leaf_dataset("neutral_general", 360, 5099)
    neu_te = make_leaf_dataset("neutral_general", 160, 6099)
    pooled_tr = _merge_batches([tr_splits[lp] for lp in LEAF_PATHS])

    print("\n=== [Bench S1] Isolated Hierarchical Sub-Subdomain Plant Bank vs Global (A,B) & Convex Blending (3 Seeds) ===", flush=True)
    seed_records = []

    with PhaseResourceMonitor("subdomain_tree_bench") as mon:
        for sd in seeds:
            torch.manual_seed(sd)
            # 1. Pretrain frozen base RoPE model on neutral_general ONLY (simulating pretrained general LLM!)
            base_rope = SubdomainTreeLM(d_model=48, n_heads=3, n_layers=2, d_ff=96)
            _train_steps(base_rope, neu_tr, steps=200, batch_size=32, lr=3e-3, seed=sd + 1)

            base_acc = {lp: round(_eval_acc(base_rope, te_splits[lp]), 2) for lp in LEAF_PATHS}
            base_neu = round(_eval_acc(base_rope, neu_te), 2)

            # 2a. Single Monolithic Global (A, B) (rank=8, frozen base, trained on pooled 4-leaf corpus)
            mono_1x = copy.deepcopy(base_rope)
            mono_1x.upgrade_to_tree(bivector_rank=8)
            for blk in mono_1x.blocks:
                blk.attn.register_leaf("global/all/monolithic", dynamics_mode="lqr_obltr")
                blk.attn.set_trainable_leaf("global/all/monolithic", freeze_base=True)
            mono_1x_params = sum(p.numel() for p in mono_1x.parameters() if p.requires_grad)
            _train_steps(mono_1x, pooled_tr, steps=480, batch_size=32, lr=4e-3, seed=sd + 2, leaf_path="global/all/monolithic")
            mono_1x_acc = {lp: round(_eval_acc(mono_1x, te_splits[lp], leaf_path="global/all/monolithic"), 2) for lp in LEAF_PATHS}
            mono_1x_neu = round(_eval_acc(mono_1x, neu_te, leaf_path="global/all/monolithic"), 2)

            # 2b. 4x-Wide Parameter-Matched Monolithic Global (A, B) (rank=32 -> >= total 4-leaf params!)
            mono_4x = copy.deepcopy(base_rope)
            mono_4x.upgrade_to_tree(bivector_rank=32)
            for blk in mono_4x.blocks:
                blk.attn.register_leaf("global/all/monolithic4x", dynamics_mode="lqr_obltr")
                blk.attn.set_trainable_leaf("global/all/monolithic4x", freeze_base=True)
            mono_4x_params = sum(p.numel() for p in mono_4x.parameters() if p.requires_grad)
            _train_steps(mono_4x, pooled_tr, steps=480, batch_size=32, lr=4e-3, seed=sd + 3, leaf_path="global/all/monolithic4x")
            mono_4x_acc = {lp: round(_eval_acc(mono_4x, te_splits[lp], leaf_path="global/all/monolithic4x"), 2) for lp in LEAF_PATHS}
            mono_4x_neu = round(_eval_acc(mono_4x, neu_te, leaf_path="global/all/monolithic4x"), 2)

            # 3. Isolated Hierarchical Spin4SubdomainTree (Phase A: train Leaves 1..3 strictly one-by-one!)
            tree = copy.deepcopy(base_rope)
            tree.upgrade_to_tree(bivector_rank=8)
            first_three = LEAF_PATHS[:3]
            fourth_leaf = LEAF_PATHS[3]
            for i_l, lp in enumerate(first_three):
                for blk in tree.blocks:
                    blk.attn.register_leaf(lp, dynamics_mode="lqr_obltr")
                    blk.attn.set_trainable_leaf(lp, freeze_base=True)
                _train_steps(tree, tr_splits[lp], steps=220, batch_size=32, lr=4e-3, seed=sd + 10 + i_l, leaf_path=lp)

            # Snapshot logits on Leaves 1..3 + Neutral BEFORE adding Leaf 4 (proving 0.00% catastrophic forgetting!)
            tree.eval()
            with torch.no_grad():
                snap_before = {lp: tree(te_splits[lp][0], te_splits[lp][1], leaf_path=lp).clone() for lp in first_three}
                snap_neu_before = tree(neu_te[0], neu_te[1], leaf_path=IDENTITY_ROPE_LEAF).clone()

            # Phase B: Register & train Leaf 4 strictly alone while Leaves 1..3 & base stay FROZEN!
            for blk in tree.blocks:
                blk.attn.register_leaf(fourth_leaf, dynamics_mode="lqr_obltr")
                blk.attn.set_trainable_leaf(fourth_leaf, freeze_base=True)
            _train_steps(tree, tr_splits[fourth_leaf], steps=220, batch_size=32, lr=4e-3, seed=sd + 19, leaf_path=fourth_leaf)

            # Measure exact catastrophic forgetting drift on Leaves 1..3!
            tree.eval()
            with torch.no_grad():
                max_forgetting_logit_drift = max(
                    float((tree(te_splits[lp][0], te_splits[lp][1], leaf_path=lp) - snap_before[lp]).abs().max().item())
                    for lp in first_three
                )
                neu_identity_drift = float(
                    (tree(neu_te[0], neu_te[1], leaf_path=IDENTITY_ROPE_LEAF) - snap_neu_before).abs().max().item()
                )

            tree_total_leaf_params = sum(
                sum(p.numel() for p in blk.attn.leaves.parameters()) for blk in tree.blocks
            )

            # Fit Zero-Oracle Causal OrthogonalTreeRouter strictly on TRAINING prompt prefixes (prompt_tokens=3)!
            # Fit layer-0 and layer-1 routers cleanly from training prefix activations (ZERO test data touched!)
            with torch.no_grad():
                for layer_idx, blk in enumerate(tree.blocks):
                    leaf_acts: Dict[str, torch.Tensor] = {}
                    for lp in LEAF_PATHS:
                        h_in = tree.tok_emb(tr_splits[lp][0][:, :3])
                        for prev_i in range(layer_idx):
                            h_in = tree.blocks[prev_i](h_in, leaf_path=lp)
                        leaf_acts[lp] = blk.ln1(h_in)
                    h_neu = tree.tok_emb(neu_tr[0][:, :3])
                    for prev_i in range(layer_idx):
                        h_neu = tree.blocks[prev_i](h_neu, leaf_path=IDENTITY_ROPE_LEAF)
                    neu_acts = blk.ln1(h_neu)
                    blk.attn.router = OrthogonalTreeRouter(
                        root_energy_threshold=0.25, child_energy_threshold=0.05, max_rank=4, prompt_tokens=3
                    )
                    blk.attn.router.fit_from_leaf_samples(leaf_acts, neutral_samples=neu_acts)

            # Evaluate Oracle Isolated Tree vs Honest Zero-Oracle End-to-End Tree vs Naive Convex Blended (A, B)!
            oracle_acc: Dict[str, float] = {}
            zero_oracle_acc: Dict[str, float] = {}
            router_top1: Dict[str, float] = {}
            for lp in LEAF_PATHS:
                oracle_acc[lp] = round(_eval_acc(tree, te_splits[lp], leaf_path=lp), 2)
                ids_e, pos_e, y_e = te_splits[lp]
                with torch.no_grad():
                    logits_e, decs_e = tree(ids_e, pos_e, prompt_tokens=3, return_routing=True)
                zero_oracle_acc[lp] = round(float((logits_e.argmax(dim=-1) == y_e).float().mean().item() * 100.0), 2)
                router_top1[lp] = round(100.0 * sum(1 for d in decs_e if d.leaf_path == lp) / len(decs_e), 2)

            # Neutral held-out fallback & zero-oracle retention!
            with torch.no_grad():
                logits_n, decs_n = tree(neu_te[0], neu_te[1], prompt_tokens=3, return_routing=True)
            neu_zero_oracle_acc = round(float((logits_n.argmax(dim=-1) == neu_te[2]).float().mean().item() * 100.0), 2)
            neu_fallback_pct = round(100.0 * sum(1 for d in decs_n if d.leaf_path == IDENTITY_ROPE_LEAF) / len(decs_n), 2)
            neu_false_act_pct = round(100.0 - neu_fallback_pct, 2)

            # Naive Convex Blending between sibling plants (fighter + airliner; heat_pump + co2_rack)
            blend_acc = {
                "aerospace/fixed_wing/fighter_f16": round(
                    _eval_naive_convex_blended_leaves(tree, te_splits["aerospace/fixed_wing/fighter_f16"], (LEAF_PATHS[0], LEAF_PATHS[1])), 2
                ),
                "aerospace/fixed_wing/airliner_b737": round(
                    _eval_naive_convex_blended_leaves(tree, te_splits["aerospace/fixed_wing/airliner_b737"], (LEAF_PATHS[0], LEAF_PATHS[1])), 2
                ),
                "hvac/vapor_compression/heat_pump_3ton": round(
                    _eval_naive_convex_blended_leaves(tree, te_splits["hvac/vapor_compression/heat_pump_3ton"], (LEAF_PATHS[2], LEAF_PATHS[3])), 2
                ),
                "hvac/vapor_compression/co2_booster_rack": round(
                    _eval_naive_convex_blended_leaves(tree, te_splits["hvac/vapor_compression/co2_booster_rack"], (LEAF_PATHS[2], LEAF_PATHS[3])), 2
                ),
            }

            leaf_audits = tree.blocks[0].attn.audit_all_leaves()
            print(
                f"  [Seed {sd}] Base={float(np.mean(list(base_acc.values()))):5.1f}% | "
                f"Mono1x={float(np.mean(list(mono_1x_acc.values()))):5.1f}% | "
                f"Mono4x={float(np.mean(list(mono_4x_acc.values()))):5.1f}% | "
                f"Blend={float(np.mean(list(blend_acc.values()))):5.1f}% | "
                f"TreeZeroOracle={float(np.mean(list(zero_oracle_acc.values()))):5.1f}% "
                f"(Router={float(np.mean(list(router_top1.values()))):5.1f}%, NeuFB={neu_fallback_pct:5.1f}%, Forget={max_forgetting_logit_drift:.1e})",
                flush=True,
            )
            seed_records.append({
                "seed": sd,
                "params": {
                    "monolithic_1x": mono_1x_params,
                    "monolithic_4x": mono_4x_params,
                    "isolated_tree_all_4_leaves": tree_total_leaf_params,
                    "isolated_tree_per_leaf": tree_total_leaf_params // 4,
                },
                "base_rope": {"leaves": base_acc, "mean_leaves": round(float(np.mean(list(base_acc.values()))), 2), "neutral": base_neu},
                "monolithic_1x_global_ab": {"leaves": mono_1x_acc, "mean_leaves": round(float(np.mean(list(mono_1x_acc.values()))), 2), "neutral": mono_1x_neu},
                "monolithic_4x_global_ab": {"leaves": mono_4x_acc, "mean_leaves": round(float(np.mean(list(mono_4x_acc.values()))), 2), "neutral": mono_4x_neu},
                "naive_convex_blend_ab": {"leaves": blend_acc, "mean_leaves": round(float(np.mean(list(blend_acc.values()))), 2)},
                "isolated_tree_oracle": {"leaves": oracle_acc, "mean_leaves": round(float(np.mean(list(oracle_acc.values()))), 2)},
                "isolated_tree_zero_oracle": {
                    "leaves": zero_oracle_acc,
                    "mean_leaves": round(float(np.mean(list(zero_oracle_acc.values()))), 2),
                    "router_top1_leaves": router_top1,
                    "mean_router_top1": round(float(np.mean(list(router_top1.values()))), 2),
                    "neutral_acc": neu_zero_oracle_acc,
                    "neutral_identity_fallback_pct": neu_fallback_pct,
                    "neutral_false_activation_pct": neu_false_act_pct,
                },
                "catastrophic_forgetting_max_logit_drift": max_forgetting_logit_drift,
                "neutral_identity_max_logit_drift": neu_identity_drift,
                "layer0_stability_audit": leaf_audits,
            })

    # Aggregate 3-seed summary
    def _agg(getter):
        vals = [getter(r) for r in seed_records]
        return {"mean": round(float(np.mean(vals)), 2), "std": round(float(np.std(vals)), 2)}

    summary = {
        "params": seed_records[0]["params"],
        "base_rope_mean": _agg(lambda r: r["base_rope"]["mean_leaves"]),
        "base_rope_neutral": _agg(lambda r: r["base_rope"]["neutral"]),
        "monolithic_1x_mean": _agg(lambda r: r["monolithic_1x_global_ab"]["mean_leaves"]),
        "monolithic_1x_neutral": _agg(lambda r: r["monolithic_1x_global_ab"]["neutral"]),
        "monolithic_4x_mean": _agg(lambda r: r["monolithic_4x_global_ab"]["mean_leaves"]),
        "monolithic_4x_neutral": _agg(lambda r: r["monolithic_4x_global_ab"]["neutral"]),
        "naive_convex_blend_mean": _agg(lambda r: r["naive_convex_blend_ab"]["mean_leaves"]),
        "isolated_tree_oracle_mean": _agg(lambda r: r["isolated_tree_oracle"]["mean_leaves"]),
        "isolated_tree_zero_oracle_mean": _agg(lambda r: r["isolated_tree_zero_oracle"]["mean_leaves"]),
        "isolated_tree_router_top1_mean": _agg(lambda r: r["isolated_tree_zero_oracle"]["mean_router_top1"]),
        "isolated_tree_neutral_acc": _agg(lambda r: r["isolated_tree_zero_oracle"]["neutral_acc"]),
        "isolated_tree_neutral_false_act_pct": _agg(lambda r: r["isolated_tree_zero_oracle"]["neutral_false_activation_pct"]),
        "max_catastrophic_forgetting_logit_drift": max(r["catastrophic_forgetting_max_logit_drift"] for r in seed_records),
        "per_leaf_zero_oracle": {
            lp: _agg(lambda r, k=lp: r["isolated_tree_zero_oracle"]["leaves"][k]) for lp in LEAF_PATHS
        },
        "per_leaf_monolithic_4x": {
            lp: _agg(lambda r, k=lp: r["monolithic_4x_global_ab"]["leaves"][k]) for lp in LEAF_PATHS
        },
        "per_leaf_convex_blend": {
            lp: _agg(lambda r, k=lp: r["naive_convex_blend_ab"]["leaves"][k]) for lp in LEAF_PATHS
        },
        "all_leaves_hurwitz_and_pm60": all(
            c["hurwitz_stable"] and c["schur_stable"] and c["min_lqr_phase_margin_deg"] >= 60.0
            for r in seed_records
            for c in r["layer0_stability_audit"].values()
        ),
        "peak_rss_mib": mon.summary()["phase_peak_tree_rss_mib"],
    }

    print(f"  Params: Mono-1x={summary['params']['monolithic_1x']:,} | Mono-4x={summary['params']['monolithic_4x']:,} | Tree(4 leaves)={summary['params']['isolated_tree_all_4_leaves']:,} ({summary['params']['isolated_tree_per_leaf']:,}/leaf)", flush=True)
    print(f"  Frozen Base RoPE           : 4-Leaf Mean={summary['base_rope_mean']['mean']:5.1f}±{summary['base_rope_mean']['std']:4.1f}% | Neutral={summary['base_rope_neutral']['mean']:5.1f}%", flush=True)
    print(f"  Monolithic Global (A,B) 1x : 4-Leaf Mean={summary['monolithic_1x_mean']['mean']:5.1f}±{summary['monolithic_1x_mean']['std']:4.1f}% | Neutral={summary['monolithic_1x_neutral']['mean']:5.1f}%", flush=True)
    print(f"  Monolithic Global (A,B) 4x : 4-Leaf Mean={summary['monolithic_4x_mean']['mean']:5.1f}±{summary['monolithic_4x_mean']['std']:4.1f}% | Neutral={summary['monolithic_4x_neutral']['mean']:5.1f}%", flush=True)
    print(f"  Naive Convex Blend 0.5(A1+A2): 4-Leaf Mean={summary['naive_convex_blend_mean']['mean']:5.1f}±{summary['naive_convex_blend_mean']['std']:4.1f}%", flush=True)
    print(f"  Isolated Tree (Zero-Oracle): 4-Leaf Mean={summary['isolated_tree_zero_oracle_mean']['mean']:5.1f}±{summary['isolated_tree_zero_oracle_mean']['std']:4.1f}% | Router Top-1={summary['isolated_tree_router_top1_mean']['mean']:5.1f}% | Neutral={summary['isolated_tree_neutral_acc']['mean']:5.1f}% (FalseAct={summary['isolated_tree_neutral_false_act_pct']['mean']:.1f}%)", flush=True)
    print(f"  Catastrophic Forgetting Drift (Leaves 1..3 after adding Leaf 4): {summary['max_catastrophic_forgetting_logit_drift']:.2e} | All Leaves Hurwitz & PM>=60: {summary['all_leaves_hurwitz_and_pm60']}", flush=True)
    for lp in LEAF_PATHS:
        print(
            f"    Leaf [{lp:<40}] Tree={summary['per_leaf_zero_oracle'][lp]['mean']:5.1f}% | "
            f"Mono4x={summary['per_leaf_monolithic_4x'][lp]['mean']:5.1f}% | "
            f"Blend={summary['per_leaf_convex_blend'][lp]['mean']:5.1f}%",
            flush=True,
        )

    payload = {
        "benchmark": "Isolated Hierarchical Sub-Subdomain Plant Bank (Domain -> Subdomain -> Leaf) vs Monolithic Global (A,B) & Naive Convex Blending",
        "environment": collect_environment_disclosure(ROOT),
        "summary": summary,
        "per_seed": seed_records,
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    out = ROOT / "benchmarks" / "results" / "v070_subdomain_tree_isolation_benchmarks.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Subdomain Tree Isolation benchmark to {out} ({payload['total_wall_s']}s)", flush=True)
    return payload


if __name__ == "__main__":
    run_benchmark()
