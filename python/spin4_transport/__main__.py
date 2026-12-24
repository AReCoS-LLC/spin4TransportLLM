# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""CLI entrypoint for quick mathematical verification and smoke demos."""

from __future__ import annotations

import argparse
import json
import torch

from .attention import Spin4FrameTransportAttention, apply_rope_so2
from .spin4 import (
    cayley_unit_quaternion,
    quat_mul,
    quat_parallel_prefix,
    spin4_apply,
    spin4_to_so4_matrix,
)


def run_verify() -> dict:
    torch.manual_seed(0)
    u1 = torch.randn(4, 3)
    u2 = torch.randn(4, 3)
    v = torch.randn(4, 4)

    q1 = cayley_unit_quaternion(u1)
    q1_inv = cayley_unit_quaternion(-u1)
    q2 = cayley_unit_quaternion(u2)

    # 1. Exact isometry
    v_rot = spin4_apply(q1, q2, v)
    iso_err = float((v_rot.norm(dim=-1) - v.norm(dim=-1)).abs().max().item())

    # 2. Exact SO(4) orthogonality & determinant +1
    R = spin4_to_so4_matrix(q1, q2)
    eye = torch.eye(4).expand_as(R)
    so4_err = float((R.transpose(-1, -2) @ R - eye).abs().max().item())
    det_err = float((torch.linalg.det(R) - 1.0).abs().max().item())

    # 3. Exact open/close clause cancellation q(u)*q(-u) == (1,0,0,0)
    id_q = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand_as(q1)
    cancel_err = float((quat_mul(q1, q1_inv) - id_q).abs().max().item())

    # 4. Strict non-commutativity
    noncomm = float((quat_mul(q1, q2) - quat_mul(q2, q1)).norm(dim=-1).mean().item())

    # 5. Exact step-0 RoPE equivalence
    attn = Spin4FrameTransportAttention(d_model=32, n_heads=2, causal=True)
    x = torch.randn(2, 12, 32)
    qkv = attn.qkv(x).reshape(2, 12, 3, 2, 16).permute(2, 0, 3, 1, 4)
    q, k = qkv[0], qkv[1]
    q_rope, k_rope = apply_rope_so2(q, k)
    s_rope = torch.matmul(q_rope, k_rope.transpose(-1, -2))

    _, _, U_l, U_r = attn.compute_transport_frames(x)
    q4 = q.reshape(2, 2, 12, 4, 4).permute(0, 1, 3, 2, 4)
    k4 = k.reshape(2, 2, 12, 4, 4).permute(0, 1, 3, 2, 4)
    q_s4 = spin4_apply(U_l, U_r, q4).permute(0, 1, 3, 2, 4).reshape(2, 2, 12, 16)
    k_s4 = spin4_apply(U_l, U_r, k4).permute(0, 1, 3, 2, 4).reshape(2, 2, 12, 16)
    s_s4 = torch.matmul(q_s4, k_s4.transpose(-1, -2))
    rope_eq_err = float((s_s4 - s_rope).abs().max().item())

    # 6. Parallel prefix vs sequential equivalence
    seq_q = cayley_unit_quaternion(torch.randn(2, 11, 3))
    U_par = quat_parallel_prefix(seq_q, dim=-2)
    cur = seq_q[:, 0, :]
    seq_list = [cur]
    for t in range(1, 11):
        cur = quat_mul(cur, seq_q[:, t, :])
        seq_list.append(cur)
    U_seq = torch.stack(seq_list, dim=1)
    prefix_err = float((U_par - U_seq).abs().max().item())

    return {
        "isometry_norm_err": iso_err,
        "so4_orthogonality_err": so4_err,
        "so4_det_minus_1_err": det_err,
        "clause_open_close_cancel_err": cancel_err,
        "mean_non_commutativity_norm": round(noncomm, 6),
        "step0_exact_rope_score_err": rope_eq_err,
        "parallel_prefix_vs_seq_err": prefix_err,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Spin(4) Clifford Frame-Transport & Wrapper CLI")
    parser.add_argument("cmd", nargs="?", default="verify", choices=["verify", "mcp", "curate"])
    parser.add_argument("--input", type=str, default=None, help="Path to newline-delimited sentences for `curate`")
    parser.add_argument("--rules", type=str, default=None, help="Optional JSON domain rule pack for `curate`")
    parser.add_argument("--json-out", type=str, default=None, help="Output JSON report path for `curate`")
    parser.add_argument("--md-out", type=str, default=None, help="Output Markdown report path for `curate`")
    args = parser.parse_args()
    if args.cmd == "mcp":
        from .mcp_server import serve_stdio
        return serve_stdio()
    if args.cmd == "curate":
        from pathlib import Path
        from .reorganizer import CliffordSentenceReorganizer

        reorg = CliffordSentenceReorganizer()
        if args.rules:
            reorg.merge_rules_file(args.rules)
        if not args.input:
            parser.error("`curate` requires --input <sentences.txt>")
        lines = [ln.strip() for ln in Path(args.input).read_text(encoding="utf-8").splitlines() if ln.strip()]
        report = reorg.curate_and_export(
            [ln.split() for ln in lines],
            json_path=args.json_out,
            md_path=args.md_out,
        )
        print(json.dumps(report["counts"], indent=2))
        return 0
    res = run_verify()
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
