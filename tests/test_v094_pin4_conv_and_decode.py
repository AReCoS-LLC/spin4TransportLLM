# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""First-principles unit tests for v0.9.4 & Item 4b primitives:
  1. Exact Pin(4) -> O(4) semidirect-product Lie-algebra + parity STE reverse-cumsum adjoint
     (verified against independent sequential PyTorch autograd to < 1e-11 in FP64).
  2. Strictly causal depthwise gen_conv (k=4) step-0 identity init & prefill-vs-decode bit parity.
  3. Item 4b 1-launch fused single-token (T=1) decode step (MHA & GQA, exp & cayley,
     isotropic_ball_squash, multiscale_omega_min, boundary_gate, gen_conv) matching full prefill.
  4. Exact parameter parity of v0.9.4 SO(4) and Pin(4) arms vs 29,937,024 RoPE baseline.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from spin4_transport import (
    Spin4FrameTransportAttention,
    Spin4TransformerBlock,
    cayley_unit_quaternion,
    exp_unit_quaternion,
    fused_pin4_transport_qk_recompute,
    fused_spin4_decode_step,
    pin4_apply,
    pin4_compose,
)


def _sequential_pin4_reference(
    gen: torch.Tensor,
    parity_logit: torch.Tensor,
    q4: torch.Tensor,
    k4: torch.Tensor,
    *,
    map_type: str = "exp",
    temperature: float = 1.0,
):
    """Independent exact sequential O(T) recurrence U_t = pin4_compose(U_{t-1}, r_t) in FP64."""
    u_l, u_r = gen[..., :3], gen[..., 3:]
    q_l = exp_unit_quaternion(u_l) if map_type == "exp" else cayley_unit_quaternion(u_l)
    q_r = exp_unit_quaternion(u_r) if map_type == "exp" else cayley_unit_quaternion(u_r)
    pl = parity_logit.unsqueeze(-1)
    p_hard = torch.where(pl >= 0.0, torch.ones_like(pl), -torch.ones_like(pl))
    p_soft = torch.tanh(pl / temperature)
    p_ste = p_hard + (p_soft - p_soft.detach())

    T = gen.shape[-2]
    Ul_list, Ur_list, Up_list = [], [], []
    cur_l = q_l[..., 0, :]
    cur_r = q_r[..., 0, :]
    cur_p = p_ste[..., 0, :]
    Ul_list.append(cur_l)
    Ur_list.append(cur_r)
    Up_list.append(cur_p)
    for t in range(1, T):
        cur_l, cur_r, cur_p = pin4_compose(cur_l, cur_r, cur_p, q_l[..., t, :], q_r[..., t, :], p_ste[..., t, :])
        # Unit-sphere S^3 projection matching exact Pin(4) manifold & Triton _pin4_mul_combine
        cur_l = cur_l * torch.rsqrt(torch.sum(cur_l * cur_l, dim=-1, keepdim=True).clamp_min(1e-12))
        cur_r = cur_r * torch.rsqrt(torch.sum(cur_r * cur_r, dim=-1, keepdim=True).clamp_min(1e-12))
        Ul_list.append(cur_l)
        Ur_list.append(cur_r)
        Up_list.append(cur_p)
    Ul = torch.stack(Ul_list, dim=-2)
    Ur = torch.stack(Ur_list, dim=-2)
    Up = torch.stack(Up_list, dim=-2)
    q_rot = pin4_apply(Ul, Ur, Up, q4)
    k_rot = pin4_apply(Ul, Ur, Up, k4)
    return q_rot, k_rot


@pytest.mark.parametrize("map_type", ["exp", "cayley"])
@pytest.mark.parametrize("temperature", [1.0, 0.5])
def test_pin4_exact_semidirect_adjoint_matches_sequential_fp64(map_type: str, temperature: float):
    """Exact verification of our Pin(4) Lie-algebra + parity STE reverse-cumsum theorem in FP64."""
    torch.manual_seed(42)
    B, hs, n_blk, T = 2, 2, 3, 17
    gen = (torch.randn(B, hs, n_blk, T, 6, dtype=torch.float64) * 0.7).requires_grad_(True)
    # Mix of positive and negative logits so det=+1 and det=-1 reflections interleave arbitrarily!
    pl = (torch.randn(B, hs, n_blk, T, dtype=torch.float64) * 1.2).requires_grad_(True)
    q4 = torch.randn(B, hs, n_blk, T, 4, dtype=torch.float64, requires_grad=True)
    k4 = torch.randn(B, hs, n_blk, T, 4, dtype=torch.float64, requires_grad=True)
    gq = torch.randn_like(q4)
    gk = torch.randn_like(k4)

    # 1. Exact sequential reference
    qr_ref, kr_ref = _sequential_pin4_reference(gen, pl, q4, k4, map_type=map_type, temperature=temperature)
    loss_ref = (qr_ref * gq).sum() + (kr_ref * gk).sum()
    dg_ref, dpl_ref, dq_ref, dk_ref = torch.autograd.grad(loss_ref, (gen, pl, q4, k4))

    # 2. Our fused Pin(4) adjoint theorem
    gen2 = gen.detach().clone().requires_grad_(True)
    pl2 = pl.detach().clone().requires_grad_(True)
    q4_2 = q4.detach().clone().requires_grad_(True)
    k4_2 = k4.detach().clone().requires_grad_(True)
    qr_fast, kr_fast = fused_pin4_transport_qk_recompute(
        gen2, pl2, q4_2, k4_2, map_type=map_type, temperature=temperature
    )
    loss_fast = (qr_fast * gq).sum() + (kr_fast * gk).sum()
    dg_fast, dpl_fast, dq_fast, dk_fast = torch.autograd.grad(loss_fast, (gen2, pl2, q4_2, k4_2))

    assert (qr_fast - qr_ref).abs().max().item() < 1e-12
    assert (kr_fast - kr_ref).abs().max().item() < 1e-12
    assert (dq_fast - dq_ref).abs().max().item() < 1e-11
    assert (dk_fast - dk_ref).abs().max().item() < 1e-11
    assert (dg_fast - dg_ref).abs().max().item() < 1e-11
    assert (dpl_fast - dpl_ref).abs().max().item() < 1e-11
    # Verify parity gradient is genuinely non-zero so SGD can learn det=-1 reflections
    assert dpl_fast.abs().mean().item() > 1e-3


def test_gen_conv_step0_identity_and_causality():
    """Causal depthwise gen_conv (k=4) must be exact identity at init and strictly causal after random weights."""
    torch.manual_seed(7)
    attn_conv = Spin4FrameTransportAttention(
        d_model=32, n_heads=2, bivector_rank=8, map_type="exp",
        interaction_picture=True, zero_carrier_structural=True,
        boundary_gate=True, gen_conv_kernel_size=4,
    )
    x = torch.randn(2, 12, 32)
    x_gen, _ = attn_conv._apply_gen_conv(x)
    assert (x_gen - x).abs().max().item() < 1e-6

    # Randomize conv weights and verify strict causality: perturbing token t > s cannot change output at <= s
    with torch.no_grad():
        attn_conv.gen_conv.weight.normal_(0.0, 0.3)
        attn_conv.biv_up.weight.normal_(0.0, 0.2)
    y1 = attn_conv(x)
    x2 = x.clone()
    x2[:, 7:, :] += 5.0
    y2 = attn_conv(x2)
    assert (y1[:, :7, :] - y2[:, :7, :]).abs().max().item() < 1e-6


@pytest.mark.parametrize("n_kv_heads", [4, 2])
@pytest.mark.parametrize("isotropic_squash", [False, True])
@pytest.mark.parametrize("gen_conv_k", [0, 4])
def test_item4b_fused_decode_matches_full_prefill(n_kv_heads: int, isotropic_squash: bool, gen_conv_k: int):
    """Item 4b fused T=1 decode path must match full-sequence prefill identically across MHA & GQA."""
    torch.manual_seed(123)
    attn = Spin4FrameTransportAttention(
        d_model=64,
        n_heads=4,
        n_kv_heads=n_kv_heads,
        bivector_rank=8,
        map_type="exp",
        interaction_picture=True,
        zero_carrier_structural=True,
        boundary_gate=True,
        boundary_gate_bias=1.0,
        multiscale_omega_min=math.pi / 16.0,
        isotropic_squash=isotropic_squash,
        gen_conv_kernel_size=gen_conv_k,
        recompute_backward=True,
    ).double().eval()

    with torch.no_grad():
        attn.biv_up.weight.normal_(0.0, 0.4)
        attn.gate_proj.weight.normal_(0.0, 0.3)
        if attn.gen_conv is not None:
            attn.gen_conv.weight.normal_(0.0, 0.25)

    x = torch.randn(1, 14, 64, dtype=torch.float64)
    with torch.no_grad():
        y_full = attn(x)
        # Prefill 8 tokens, then decode 6 tokens one by one through fused_spin4_decode_step!
        y_pre, cache = attn(x[:, :8, :], use_cache=True, max_cache_len=32)
        outs = [y_pre]
        for t in range(8, 14):
            yt, cache = attn(x[:, t : t + 1, :], kv_cache=cache, use_cache=True)
            outs.append(yt)
        y_inc = torch.cat(outs, dim=1)

    err = (y_full - y_inc).abs().max().item()
    assert err < 1e-11, f"Fused T=1 decode drifted from full prefill: max_err={err}"


def test_pin4_prefill_vs_incremental_decode_parity():
    """Pin(4) -> O(4) block with mixed det=+-1 reflections matches full prefill vs incremental decode."""
    torch.manual_seed(99)
    blk = Spin4TransformerBlock(
        d_model=64,
        n_heads=4,
        d_ff=128,
        bivector_rank=8,
        map_type="exp",
        interaction_picture=True,
        zero_carrier_structural=True,
        boundary_gate=True,
        multiscale_omega_min=math.pi / 16.0,
        isotropic_squash=True,
        gen_conv_kernel_size=4,
        use_pin4=True,
        pin4_parity_bias=0.0,
    ).double().eval()

    with torch.no_grad():
        blk.attn.biv_up.weight.normal_(0.0, 0.4)
        blk.attn.parity_proj.weight.normal_(0.0, 1.5)
        blk.attn.gen_conv.weight.normal_(0.0, 0.2)

    x = torch.randn(1, 12, 64, dtype=torch.float64)
    with torch.no_grad():
        y_full = blk(x)
        y_pre, cache = blk(x[:, :6, :], use_cache=True, max_cache_len=24)
        outs = [y_pre]
        for t in range(6, 12):
            yt, cache = blk(x[:, t : t + 1, :], kv_cache=cache, use_cache=True)
            outs.append(yt)
        y_inc = torch.cat(outs, dim=1)
    assert (y_full - y_inc).abs().max().item() < 1e-11
    assert blk.attn.last_parity_neg_fraction is not None
    assert 0.0 < blk.attn.last_parity_neg_fraction < 1.0


def test_v094_locked_configs_exact_param_parity():
    """Verify v0.9.4 SO(4) & Pin(4) arms match RoPE (29,937,024) within 0.01%."""
    sys.path.insert(0, str(ROOT / "benchmarks"))
    from bench_v094_so4_pin4_and_s5 import V094Spin4LM, v094_locked_configs

    rope_ref = 29_937_024
    cfgs = v094_locked_configs()
    for name, cfg in cfgs.items():
        m = V094Spin4LM(cfg)
        n_p = m.param_count()
        rel = abs(n_p - rope_ref) / rope_ref
        assert rel < 1e-4, f"{name} param count {n_p} deviates {rel:.5f} from {rope_ref}"


def test_v094_e2e_stage_pipeline_dry_run(tmp_path: Path):
    """Gate A V5: End-to-end dry run of _load_cached_shards, sweep, 3 seeds, gate diagnostics,
    evaluate_stage1_promotion, and aggregate on realistic synthetic Python shards (< 5s CPU).
    """
    import hashlib
    import json
    import numpy as np

    sys.path.insert(0, str(ROOT / "benchmarks"))
    from bench_v094_so4_pin4_and_s5 import (
        V094Config,
        _load_cached_shards,
        evaluate_stage1_promotion,
        run_v094_stage,
    )

    # Simple ASCII byte-level codec (vocab_size=128) preserving exact character offsets & Python delimiters!
    def _enc(text: str):
        ids = [min(ord(c), 127) for c in text]
        offs = [(i, i + 1) for i in range(len(text))]
        return ids, offs

    def _dec(tid: int) -> str:
        return chr(int(tid))

    py_sample = (
        "def compute_flow(alpha, beta):\n"
        "    if alpha > 0:\n"
        "        vals = [(alpha + beta), (alpha - beta)]\n"
        "        for item in vals:\n"
        "            if item > 1:\n"
        "                total = (item * (alpha + (beta + 1)))\n"
        "                return total\n"
        "    return alpha\n"
    )
    long_py = (py_sample * 18)  # > 3000 chars -> > 4 * 32 tokens with nested delimiters & scopes!
    toks = np.array(_enc(long_py)[0], dtype=np.uint16)

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    for split in ("train", "val", "test"):
        (data_dir / f"{split}.bin").write_bytes(toks.tobytes())
    jsonl_line = json.dumps({"repo_name": "synthetic/demo", "path": "demo.py", "content": long_py}) + "\n"
    (data_dir / "test_code_files.jsonl").write_text(jsonl_line * 2, encoding="utf-8")

    def _sha(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    dcard = {
        "shard_sha256": _sha(data_dir / "train.bin"),
        "train_tokens": int(len(toks)),
        "val_tokens": int(len(toks)),
        "test_tokens": int(len(toks)),
        "train_sha256": _sha(data_dir / "train.bin"),
        "val_sha256": _sha(data_dir / "val.bin"),
        "test_sha256": _sha(data_dir / "test.bin"),
        "test_code_files_sha256": _sha(data_dir / "test_code_files.jsonl"),
    }
    (data_dir / "dataset_card.json").write_text(json.dumps(dcard, indent=2), encoding="utf-8")
    v090_arch = tmp_path / "v090_archive.json"
    v090_arch.write_text(json.dumps({"dataset_card": dcard}), encoding="utf-8")

    # 1. Verify _load_cached_shards signature & SHA-256 verification
    tr_t, va_t, te_t, tf_recs, loaded_card = _load_cached_shards(data_dir, v090_arch)
    assert len(tr_t) == len(toks) and len(tf_recs) == 2 and loaded_card["train_sha256"] == dcard["train_sha256"]

    small_cfg = V094Config(
        variant="v094_pin4_ms_iso_conv",
        vocab_size=128,
        d_model=32,
        n_layers=2,
        n_heads=2,
        d_ff=64,
        n_spin4_heads=2,
        bivector_rank=8,
        use_pin4=True,
    )
    out_dir = tmp_path / "out"

    # 2. Sweep stage (2x2 tiny grid)
    sw = run_v094_stage(
        stage="sweep",
        variant="v094_pin4_ms_iso_conv",
        data_dir=data_dir,
        out_dir=out_dir,
        v090_archive=v090_arch,
        sweep_tokens=2048,
        t_train=16,
        micro_batch=16,
        grad_accum=4,
        n_val_chunks=4,
        lr_grid=(1e-3, 2e-3),
        biv_scales=(0.5,),
        require_clean_git=False,
        cfg_override=small_cfg,
        encode_fn_override=_enc,
        decode_fn_override=_dec,
        device=torch.device("cpu"),
    )
    assert "selected_lr_backbone" in sw and "interior_lr_optimum" in sw and len(sw["rows"]) == 2

    # 3. 3-Seed stage + gate diagnostics + promotion rule + aggregate
    recs = []
    for s in (101, 102, 103):
        rec = run_v094_stage(
            stage="seed",
            variant="v094_pin4_ms_iso_conv",
            data_dir=data_dir,
            out_dir=out_dir,
            v090_archive=v090_arch,
            seed=s,
            total_tokens=2048,
            t_train=16,
            micro_batch=16,
            grad_accum=4,
            n_test_chunks=4,
            require_clean_git=False,
            cfg_override=small_cfg,
            encode_fn_override=_enc,
            decode_fn_override=_dec,
            device=torch.device("cpu"),
        )
        assert rec["gate_diagnostics"]["delim_token_fraction"] > 0.01
        ratio = rec["gate_diagnostics"]["overall"]["gate_delim_vs_filler_ratio"]
        assert math.isfinite(ratio) and ratio > 0.0
        assert "eval_1x_ppl" in rec["eval"] and "4x" in rec["eval"]["horizons"]
        recs.append(rec)

    promo = evaluate_stage1_promotion(recs)
    assert promo["decision"] in ("PROMOTE_TO_N8", "KILL_ON_3SEED_GATE")

    agg = run_v094_stage(
        stage="aggregate",
        variant="v094_pin4_ms_iso_conv",
        data_dir=data_dir,
        out_dir=out_dir,
        v090_archive=v090_arch,
        require_clean_git=False,
        device=torch.device("cpu"),
    )
    assert agg["arms"]["v094_pin4_ms_iso_conv"]["n_seeds"] == 3
    assert agg["arms"]["v094_pin4_ms_iso_conv"]["stage1_gate"]["decision"] == promo["decision"]


def test_v095_uniform_conv_r16_r64_param_parity_causality_and_e2e(tmp_path: Path):
    """Gate A test for v0.9.5: verify r16/r64 exact param parity (< 0.01% vs 29,937,024),
    uniform omega=pi (no pi/32 clock), tanh squash (no isotropic_ball_squash), causal gen_conv,
    v0.9.5 3-condition promotion gate (scope > 37.5, PPL < 4.40, d3 >= 64.5), and E2E pipeline.
    """
    import hashlib
    import json
    import numpy as np

    sys.path.insert(0, str(ROOT / "benchmarks"))
    from bench_v094_so4_pin4_and_s5 import (
        V094Config,
        V094Spin4LM,
        V095_BIV_SCALES,
        V095_PROMOTE_D3_MIN,
        V095_VARIANTS,
        evaluate_stage1_promotion,
        run_v094_stage,
        v094_locked_configs,
    )

    cfgs = v094_locked_configs()
    rope_ref = 29_937_024
    for v in V095_VARIANTS:
        c = cfgs[v]
        assert c.multiscale_omega_min is None
        assert c.isotropic_squash is False
        assert c.use_pin4 is False
        assert c.gen_conv_kernel_size == 4
        m = V094Spin4LM(c)
        rel = abs(m.param_count() - rope_ref) / rope_ref
        assert rel < 1e-4, f"{v} param count {m.param_count()} deviates {rel:.5%}"

    # Verify v0.9.5 3-condition promotion gate rejects d3 < 64.5 even if PPL & scope pass!
    fake_pass = [{"eval": {"eval_1x_ppl": 4.35, "horizons": {"4x": {"delim_d3_acc_pct": 65.2, "scope_acc_pct": 38.5}}}}] * 3
    fake_fail_d3 = [{"eval": {"eval_1x_ppl": 4.35, "horizons": {"4x": {"delim_d3_acc_pct": 61.0, "scope_acc_pct": 38.5}}}}] * 3
    assert evaluate_stage1_promotion(fake_pass, require_d3_min=V095_PROMOTE_D3_MIN)["promote_to_stage2"] is True
    assert evaluate_stage1_promotion(fake_fail_d3, require_d3_min=V095_PROMOTE_D3_MIN)["promote_to_stage2"] is False

    # Fast E2E dry run for v095_so4_uniform_conv_r64
    def _enc(text: str):
        return [min(ord(ch), 127) for ch in text], [(i, i + 1) for i in range(len(text))]

    def _dec(tid: int) -> str:
        return chr(int(tid))

    py_sample = (
        "def calc(x, y):\n"
        "    if x > 0:\n"
        "        z = [(x + y), (x - y)]\n"
        "        return (z[0] * (x + (y + 1)))\n"
        "    return y\n"
    )
    long_py = py_sample * 25
    toks = np.array(_enc(long_py)[0], dtype=np.uint16)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    for split in ("train", "val", "test"):
        (data_dir / f"{split}.bin").write_bytes(toks.tobytes())
    (data_dir / "test_code_files.jsonl").write_text(
        (json.dumps({"repo_name": "syn/r", "path": "a.py", "content": long_py}) + "\n") * 2, encoding="utf-8"
    )
    sha = hashlib.sha256((data_dir / "train.bin").read_bytes()).hexdigest()
    dcard = {"shard_sha256": sha, "train_tokens": int(len(toks))}
    (data_dir / "dataset_card.json").write_text(json.dumps(dcard), encoding="utf-8")
    v090_arch = tmp_path / "v090.json"
    v090_arch.write_text(json.dumps({"dataset_card": dcard}), encoding="utf-8")

    small_r64 = V094Config(
        variant="v095_so4_uniform_conv_r64",
        vocab_size=128,
        d_model=32,
        n_layers=2,
        n_heads=2,
        d_ff=48,
        n_spin4_heads=2,
        bivector_rank=16,
        multiscale_omega_min=None,
        isotropic_squash=False,
        gen_conv_kernel_size=4,
        use_pin4=False,
    )
    out_dir = tmp_path / "out_v095"
    sw = run_v094_stage(
        stage="sweep",
        variant="v095_so4_uniform_conv_r64",
        data_dir=data_dir,
        out_dir=out_dir,
        v090_archive=v090_arch,
        sweep_tokens=1024,
        t_train=16,
        micro_batch=16,
        grad_accum=4,
        n_val_chunks=4,
        lr_grid=(1e-3, 1.5e-3),
        biv_scales=V095_BIV_SCALES[:2],
        require_clean_git=False,
        cfg_override=small_r64,
        encode_fn_override=_enc,
        decode_fn_override=_dec,
        device=torch.device("cpu"),
    )
    assert len(sw["rows"]) == 4
    for s in (101, 102, 103):
        rec = run_v094_stage(
            stage="seed",
            variant="v095_so4_uniform_conv_r64",
            data_dir=data_dir,
            out_dir=out_dir,
            v090_archive=v090_arch,
            seed=s,
            total_tokens=1024,
            t_train=16,
            micro_batch=16,
            grad_accum=4,
            n_test_chunks=4,
            require_clean_git=False,
            cfg_override=small_r64,
            encode_fn_override=_enc,
            decode_fn_override=_dec,
            device=torch.device("cpu"),
        )
        assert rec["gate_diagnostics"]["delim_token_fraction"] > 0.01
    agg = run_v094_stage(
        stage="aggregate",
        variant="v095_so4_uniform_conv_r64",
        data_dir=data_dir,
        out_dir=out_dir,
        v090_archive=v090_arch,
        require_clean_git=False,
        device=torch.device("cpu"),
    )
    assert agg["arms"]["v095_so4_uniform_conv_r64"]["n_seeds"] == 3
    assert agg["arms"]["v095_so4_uniform_conv_r64"]["stage1_gate"]["rule_d3_min"] == V095_PROMOTE_D3_MIN



