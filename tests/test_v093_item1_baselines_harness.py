#!/usr/bin/env python3
"""Unit tests for v0.9.3 Item 1 Missing-Baselines Audit (NoPE, RoPE+YaRN, ALiBi, FLA-PaTH+conv)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from baselines_frontier import apply_yarn_ntk_rope
from bench_v090_code_structure_hybrid import PHASE_A_SEEDS, make_regex_code_tokenizer
from bench_v093_item1_baselines import (
    Item1BaselineConfig,
    Item1BaselineLM,
    V093_VARIANTS,
    evaluate_item1_gate,
    item1_locked_configs,
    run_item1_stage,
    run_preflight,
    run_smoke_test,
)
from spin4_transport import apply_rope_so2, build_alibi_bias


def test_item1_full_scale_parameter_parity_and_body_disclosure():
    cfgs = item1_locked_configs(path_backend="compact_wy")
    counts = {}
    body_counts = {}
    for k, c in cfgs.items():
        m = Item1BaselineLM(c)
        counts[k] = m.param_count()
        body_counts[k] = m.non_embedding_param_count()

    # Exact RoPE parity for NoPE, RoPE+YaRN, ALiBi (29,937,024 total; 10,638,336 non-embedding body)
    assert counts["nope"] == 29_937_024
    assert counts["rope_yarn"] == 29_937_024
    assert counts["alibi"] == 29_937_024
    assert body_counts["nope"] == 29_937_024 - 50_257 * 384

    # All 4 arms within 0.05% of RoPE
    for k, p in counts.items():
        assert abs(p - 29_937_024) / 29_937_024 < 0.0005, f"{k} param spread too wide: {p}"


def test_yarn_matches_rope_at_1x_and_diverges_at_4x():
    torch.manual_seed(7)
    q1 = torch.randn(1, 6, 64, 64, dtype=torch.float64)
    k1 = torch.randn(1, 6, 64, 64, dtype=torch.float64)
    qr_r, kr_r = apply_rope_so2(q1, k1, base=10000.0)
    qr_y, kr_y = apply_yarn_ntk_rope(q1, k1, train_max_len=512, base=10000.0)
    assert float((qr_r - qr_y).abs().max().item()) < 1e-12
    assert float((kr_r - kr_y).abs().max().item()) < 1e-12

    q4 = torch.randn(1, 6, 2048, 64, dtype=torch.float32)
    k4 = torch.randn(1, 6, 2048, 64, dtype=torch.float32)
    qr_r4, _ = apply_rope_so2(q4, k4, base=10000.0)
    qr_y4, _ = apply_yarn_ntk_rope(q4, k4, train_max_len=512, base=10000.0)
    # At s=4, mscale = 0.1*ln(4)+1 = 1.1386 -> norm scales cleanly by mscale!
    ratio = float((qr_y4.norm() / qr_r4.norm()).item())
    assert abs(ratio - (0.1 * torch.log(torch.tensor(4.0)).item() + 1.0)) < 1e-4


def test_all_item1_variants_strictly_causal():
    torch.manual_seed(11)
    for v in V093_VARIANTS:
        cfg = Item1BaselineConfig(
            variant=v, vocab_size=64, d_model=48, n_layers=2, n_heads=6,
            d_ff=96, train_max_len=16, path_backend="compact_wy"
        )
        m = Item1BaselineLM(cfg).eval()
        x1 = torch.randint(0, 64, (1, 32))
        x2 = x1.clone()
        x2[0, 20:] = (x2[0, 20:] + 7) % 64
        with torch.no_grad():
            y1 = m(x1)
            y2 = m(x2)
        err = float((y1[:, :20, :] - y2[:, :20, :]).abs().max().item())
        assert err < 1e-5, f"Future token leak in {v}: {err}"


def test_item1_smoke_and_gate_logic():
    smoke = run_smoke_test(steps=2, t_train=16)
    assert set(smoke["variants"].keys()) == set(V093_VARIANTS)

    def _mk(d3_vals, sc_vals, ce_vals):
        return [
            {"eval": {"eval_1x_ce_nats": ce, "horizons": {"4x": {"delim_d3_acc_pct": d3, "scope_acc_pct": sc}}}}
            for d3, sc, ce in zip(d3_vals, sc_vals, ce_vals)
        ]

    v92_mock = _mk([65.0] * 8, [37.0] * 8, [1.50] * 8)
    nope_weak = _mk([52.0 + 0.1 * i for i in range(8)], [25.0 + 0.1 * i for i in range(8)], [1.52] * 8)
    nope_strong = _mk([64.5 + 0.1 * i for i in range(8)], [36.5 + 0.1 * i for i in range(8)], [1.48] * 8)
    assert evaluate_item1_gate(v092_seeds=v92_mock, nope_seeds=nope_weak)["primary_nope_gate_verdict"] == "PASS_NOPE_GATE"
    assert evaluate_item1_gate(v092_seeds=v92_mock, nope_seeds=nope_strong)["primary_nope_gate_verdict"] == "FAIL_NOPE_GATE"


def test_alibi_bf16_matches_fp32_cast_at_2048():
    """Regression for Lead Monitor Bug #5: BF16 pos > 256 must NOT quantize positions in build_alibi_bias."""
    b_fp32 = build_alibi_bias(2048, 6, causal=True, dtype=torch.float32)
    b_bf16 = build_alibi_bias(2048, 6, causal=True, dtype=torch.bfloat16)
    ref_bf16 = b_fp32.to(dtype=torch.bfloat16)
    # Exact bit-for-bit equality on all finite lower-triangular entries (including pos=2047!)
    finite = torch.isfinite(ref_bf16)
    assert torch.equal(b_bf16[finite], ref_bf16[finite])
    assert torch.equal(torch.isinf(b_bf16), torch.isinf(ref_bf16))


def test_item1_cli_stage_plumbing_memmap_and_sha_check(tmp_path):
    """Regression for Lead Monitor Bugs #1-#4: exercises real train.bin/val.bin/test.bin uint16 memmap,
    test_code_files.jsonl, _verify_dataset_matches_v090(Path, Path), collect_environment_disclosure,
    and lr-sweep / train-seed / aggregate end-to-end!
    """
    import json
    import numpy as np

    sample_code = (
        "def nested_demo(xs):\n"
        "    acc = 0\n"
        "    for i, v in enumerate(xs):\n"
        "        if v > 0:\n"
        "            acc += ((v + i) * (v - 1))\n"
        "    return acc\n"
    )
    tok_fn, vocab_size = make_regex_code_tokenizer([sample_code], max_vocab=128)
    ids, _ = tok_fn(sample_code)
    arr = np.array((ids * 80)[:2048], dtype=np.uint16)

    data_dir = tmp_path / "data"
    work_dir = tmp_path / "work"
    data_dir.mkdir()
    for fname in ("train.bin", "val.bin", "test.bin"):
        arr.tofile(data_dir / fname)
    (data_dir / "test_code_files.jsonl").write_text(
        json.dumps({"repo_name": "test/r", "path": "a.py", "content": sample_code * 4}) + "\n",
        encoding="utf-8",
    )
    fake_sha = "deadbeef" * 8
    (data_dir / "dataset_card.json").write_text(json.dumps({"shard_sha256": fake_sha}), encoding="utf-8")

    # Minimal mock v0.9.0 & v0.9.2 archives with matching shard_sha256
    def _mock_seed(d3, sc, ce):
        return {"eval": {"eval_1x_ce_nats": ce, "horizons": {"4x": {"delim_d3_acc_pct": d3, "scope_acc_pct": sc}}}}

    v090_p = tmp_path / "v090.json"
    v092_p = tmp_path / "v092.json"
    v090_p.write_text(
        json.dumps({
            "dataset_card": {"shard_sha256": fake_sha},
            "models": {"path_noconv": [_mock_seed(66.0, 39.0, 1.48) for _ in PHASE_A_SEEDS]},
        }),
        encoding="utf-8",
    )
    v092_p.write_text(
        json.dumps({"models": {"all6_gated_exp_spin4_zc": [_mock_seed(65.0, 36.7, 1.50) for _ in PHASE_A_SEEDS]}}),
        encoding="utf-8",
    )

    cfg_tiny = Item1BaselineConfig(
        variant="nope", vocab_size=vocab_size, d_model=24, n_layers=1, n_heads=6,
        d_ff=48, train_max_len=16, path_backend="compact_wy"
    )
    sw = run_item1_stage(
        stage="lr-sweep", variant="nope", path_backend="compact_wy",
        data_dir=data_dir, work_dir=work_dir, v090_archive_path=v090_p, v092_archive_path=v092_p,
        micro_batch=16, grad_accum=4, log_every=0, require_clean_git=False,
        sweep_tokens=1024, t_train=16, n_val_chunks=4, lr_grid=(1e-3, 2e-3),
        cfg_override=cfg_tiny, encode_fn_override=tok_fn,
    )
    assert sw["stage"] == "lr_sweep" and "selected_lr_max" in sw and "environment" in sw

    # Run 1 real train-seed + populate remaining 7 seeds from it to exercise aggregate end-to-end
    sd = run_item1_stage(
        stage="train-seed", variant="nope", path_backend="compact_wy",
        data_dir=data_dir, work_dir=work_dir, v090_archive_path=v090_p, v092_archive_path=v092_p,
        seed=101, lr=2e-3, micro_batch=16, grad_accum=4, log_every=0, require_clean_git=False,
        seed_tokens=1024, t_train=16, n_test_chunks=4,
        cfg_override=cfg_tiny, encode_fn_override=tok_fn,
    )
    assert sd["stage"] == "train_seed" and "prefill_2048_tok_per_s" in sd["eval"]
    for s_id in PHASE_A_SEEDS[1:]:
        (work_dir / f"seed_nope_s{s_id}.json").write_text(json.dumps(sd), encoding="utf-8")

    agg = run_item1_stage(
        stage="aggregate", variant="nope", path_backend="compact_wy",
        data_dir=data_dir, work_dir=work_dir, v090_archive_path=v090_p, v092_archive_path=v092_p,
        require_clean_git=False,
    )
    assert agg["gate_evaluation"]["primary_nope_gate_verdict"] in ("PASS_NOPE_GATE", "MARGINAL_OVER_NOPE", "FAIL_NOPE_GATE")

    # Also verify preflight passes on CPU (compact_wy proxy)
    pf = run_preflight(path_backend="compact_wy")
    assert pf["all_passed"] is True
