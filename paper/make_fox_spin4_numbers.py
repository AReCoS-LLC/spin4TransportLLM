#!/usr/bin/env python3
"""Generate ``paper/foxSpin4Numbers.tex`` (LaTeX macros) directly from ``benchmarks/results/*.json``.

Every number quoted in ``paper/FoX_Spin4_Preprint_2027.tex`` is produced here from the raw
benchmark JSONs, so the manuscript carries zero hand-typed values. Units: 1 GiB = 1024 MiB,
1 KiB = 1024 B.

Usage::

    python paper/make_fox_spin4_numbers.py          # writes paper/foxSpin4Numbers.tex
    python paper/make_fox_spin4_numbers.py --print  # also prints every macro
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "benchmarks" / "results"
OUT = Path(__file__).resolve().parent / "foxSpin4Numbers.tex"


def load(name: str) -> dict:
    with open(RES / name, encoding="utf-8") as fh:
        return json.load(fh)


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs)


def paired_t_p(x: Sequence[float], y: Sequence[float]) -> float:
    """Two-sided paired t-test p-value (Student t, n-1 dof)."""
    from scipy import stats

    return float(stats.ttest_rel(list(x), list(y)).pvalue)


def paired_perm_p(x: Sequence[float], y: Sequence[float]) -> float:
    """Exact two-sided sign-flip permutation p-value over all 2^n sign assignments."""
    diff = [a - b for a, b in zip(x, y)]
    obs = abs(sum(diff))
    hits = 0
    total = 0
    for signs in itertools.product((1.0, -1.0), repeat=len(diff)):
        total += 1
        if abs(sum(s * d for s, d in zip(signs, diff))) >= obs - 1e-12:
            hits += 1
    return hits / total


def gib(mib: float) -> str:
    return f"{mib / 1024.0:.2f}"


def ktok(tok_per_s: float) -> str:
    return f"{tok_per_s / 1000.0:.1f}k"


def comma(tok_per_s: float) -> str:
    return f"{tok_per_s:,.0f}"


def pct_gain(a: float, b: float) -> str:
    return f"{100.0 * (a / b - 1.0):.1f}"


def pct_drop(a: float, b: float) -> str:
    """Throughput reduction of ``a`` relative to ``b`` in percent."""
    return f"{100.0 * (1.0 - a / b):.1f}"


def pfmt(p: float) -> str:
    if p < 1e-3:
        mant, expo = f"{p:.1e}".split("e")
        return f"{mant}{{\\times}}10^{{{int(expo)}}}"
    if p < 0.01:
        return f"{p:.5f}"
    return f"{p:.4f}"


def build() -> dict[str, str]:
    m: dict[str, str] = {}

    # ------------------------------------------------------------------
    # Experiment 1: 30M from-scratch 2x2 factorial (n = 8 seeds)
    # ------------------------------------------------------------------
    agg = load("v096_so4_forget_gate_aggregate.json")["arms"]["v096_so4_forget_gate"]
    seeds = agg["seeds"]
    fs = {
        "Ppl": agg["summary"]["eval_1x_ppl"]["values"],
        "Dthree": agg["summary"]["delim_d3_acc_4x_pct"]["values"],
        "Scope": agg["summary"]["scope_acc_4x_pct"]["values"],
    }
    v093 = load("v093_item1_missing_baselines.json")
    v092 = load("v092_gated_decoupled_exp_spin4.json")
    audit = load("v096_paired_stepA_vs_stepB_audit.json")
    assert audit["seeds"] == seeds, "paired audit seeds must match FoX-Spin(4) seeds"

    def arm_vals(records: list[dict]) -> dict[str, list[float]]:
        recs = sorted(records, key=lambda r: r["train"]["seed"])
        assert [r["train"]["seed"] for r in recs] == seeds, "seed order mismatch"
        return {
            "Ppl": [r["eval"]["eval_1x_ppl"] for r in recs],
            "Dthree": [r["eval"]["horizons"]["4x"]["delim_d3_acc_pct"] for r in recs],
            "Scope": [r["eval"]["horizons"]["4x"]["scope_acc_pct"] for r in recs],
        }

    per_seed = {
        "Nope": arm_vals(v093["models"]["nope"]),
        "Yarn": arm_vals(v093["models"]["rope_yarn"]),
        "Alibi": arm_vals(v093["models"]["alibi"]),
        "Path": arm_vals(v093["models"]["fla_path_conv"]),
        "Exps": arm_vals(v092["models"]["all6_gated_exp_spin4_zc"]),
        "Fs": fs,
    }
    means = {arm: {k: mean(v) for k, v in d.items()} for arm, d in per_seed.items()}
    # Pure FoX per-seed values are stored only as paired-audit summaries.
    pf = audit["fox_spin4_vs_pure_fox"]
    means["Fs"] = {
        "Ppl": pf["1x_ppl"]["mean_x"],
        "Dthree": pf["4x_d3"]["mean_x"],
        "Scope": pf["4x_scope"]["mean_x"],
    }
    means["Pfox"] = {
        "Ppl": pf["1x_ppl"]["mean_y"],
        "Dthree": pf["4x_d3"]["mean_y"],
        "Scope": pf["4x_scope"]["mean_y"],
    }

    # cross-check audit against our own recomputation
    for key, arm in (
        ("fox_spin4_vs_fla_path_conv", "Path"),
        ("fox_spin4_vs_alibi", "Alibi"),
    ):
        for mk, ak in (("Ppl", "1x_ppl"), ("Dthree", "4x_d3"), ("Scope", "4x_scope")):
            assert abs(audit[key][ak]["mean_y"] - means[arm][mk]) < 1e-6, (key, ak)
            # aggregate JSON stores per-seed values rounded to 3 decimals; the audit keeps full precision
            assert abs(audit[key][ak]["mean_x"] - mean(fs[mk])) < 5e-4, (key, ak)

    for arm, d in means.items():
        m[f"x{arm}Ppl"] = f"{d['Ppl']:.4f}"
        m[f"x{arm}Dthree"] = f"{d['Dthree']:.2f}"
        m[f"x{arm}Scope"] = f"{d['Scope']:.2f}"

    m["xSeeds"] = str(len(seeds))
    m["xParams"] = f"{v093['models']['nope'][0]['params'] / 1e6:.2f}"
    m["xBodyParams"] = (
        f"{v093['models']['nope'][0]['non_embedding_body_params'] / 1e6:.2f}"
    )
    m["xTrainTok"] = f"{v093['models']['nope'][0]['train']['trained_tokens']:,}"
    m["xSteps"] = f"{v093['models']['nope'][0]['train']['steps']:,}"
    card = v093["dataset_card"]
    m["xTrainRepos"] = f"{card['retained_repos_by_split']['train']:,}"
    m["xTestRepos"] = f"{card['retained_repos_by_split']['test']:,}"
    m["xHeldoutFiles"] = str(card["heldout_long_test_files_count"])

    # paired comparisons of FoX-Spin(4) against every arm with per-seed values
    def paired(tag: str, other: dict[str, list[float]]) -> None:
        for mk in ("Ppl", "Dthree", "Scope"):
            x, y = fs[mk], other[mk]
            wins = sum((a < b) if mk == "Ppl" else (a > b) for a, b in zip(x, y))
            m[f"w{tag}{mk}"] = str(wins)
            m[f"t{tag}{mk}"] = pfmt(paired_t_p(x, y))
            m[f"q{tag}{mk}"] = pfmt(paired_perm_p(x, y))
            d = mean(x) - mean(y)
            m[f"d{tag}{mk}"] = f"{d:+.4f}" if mk == "Ppl" else f"{d:+.2f}"

    # NoPE and RoPE+YaRN are not in the paired audit: recompute from per-seed JSON values.
    for arm in ("Nope", "Yarn"):
        paired(arm, per_seed[arm])
    # Pure FoX, PaTH+conv, ALiBi, Exp-Spin(4): full-precision paired audit (per-seed Pure FoX values not stored).
    audit_keys = {
        "Pfox": "fox_spin4_vs_pure_fox",
        "Path": "fox_spin4_vs_fla_path_conv",
        "Alibi": "fox_spin4_vs_alibi",
        "Exps": "fox_spin4_vs_v092_exp_spin4",
    }
    for tag, key in audit_keys.items():
        for mk, ak in (("Ppl", "1x_ppl"), ("Dthree", "4x_d3"), ("Scope", "4x_scope")):
            rec = audit[key][ak]
            m[f"w{tag}{mk}"] = str(rec["wins"])
            m[f"t{tag}{mk}"] = pfmt(rec["p_t"])
            m[f"q{tag}{mk}"] = pfmt(rec["p_perm_exact"])
            d = rec["mean_diff"]
            m[f"d{tag}{mk}"] = f"{d:+.4f}" if mk == "Ppl" else f"{d:+.2f}"
            if (
                tag != "Pfox"
            ):  # audit must agree with our own recomputation from 3-decimal per-seed values
                x, y = fs[mk], per_seed[tag][mk]
                w = sum((a < b) if mk == "Ppl" else (a > b) for a, b in zip(x, y))
                assert w == rec["wins"], (tag, mk, w, rec["wins"])

    # ------------------------------------------------------------------
    # Experiment 2: Pure-Triton systems (NVIDIA L4, BF16, B = 1)
    # ------------------------------------------------------------------
    stepc = load("stepc_fox_spin4_systems_l4.json")
    item4 = load("item4_longctx_systems_l4.json")
    par = stepc["parity"]
    flash = par["flash_cases"]
    dec = par["decode_t1_cases"]
    m["sFlashPass"] = f"{sum(c['passed'] for c in flash)}/{len(flash)}"
    m["sDecodePass"] = f"{sum(c['passed'] for c in dec)}/{len(dec)}"
    kv_err = par["kv_cache_e2e"]["max_abs_err"]
    mant, expo = f"{kv_err:.1e}".split("e")
    m["sKvErr"] = f"{mant}{{\\times}}10^{{{int(expo)}}}"
    fpmax = max(c["fp32_fwd_max_abs"] for c in flash if "fp32_fwd_max_abs" in c)
    mant, expo = f"{fpmax:.2e}".split("e")
    m["sFpFwdMax"] = f"{mant}{{\\times}}10^{{{int(expo)}}}"
    m["sBfFwdMax"] = f"{max(c['bf16_fwd_max_abs'] for c in flash):.4f}"
    m["sBfBwdMax"] = f"{max(c['bf16_bwd_max_abs'] for c in flash):.4f}"
    m["sGpuMib"] = f"{stepc['environment']['gpu_total_vram_mib']:,.0f}"

    def row(models: dict, arm: str, mode: str, T: int) -> dict:
        for r in models[arm][mode]:
            if r.get("seq_len") == T:
                assert r["status"] == "ok", (arm, mode, T, r["status"])
                return r
        raise KeyError((arm, mode, T))

    s30 = stepc["systems"]["models"]
    i4 = item4["systems"]["models"]
    arms30 = {
        "Rope": ("rope_fa", s30),
        "Pfox": ("pure_fox_fused", s30),
        "Fs": ("fox_spin4_fused", s30),
        "Exps": ("exp_spin4_chunked", s30),
        "Path": ("fla_path_conv", i4),
    }
    for tag, (arm, src) in arms30.items():
        for mode, mtag in (("prefill_fwd", "Pre"), ("prefill_fwd_bwd", "Train")):
            lens = (2048, 8192, 16384, 32768) if src is s30 else (2048, 8192, 32768)
            for T in lens:
                r = row(src, arm, mode, T)
                ttag = {2048: "Two", 8192: "Eight", 16384: "Sixteen", 32768: "Tt"}[T]
                m[f"s{tag}{mtag}{ttag}"] = ktok(r["tok_per_s"])
                m[f"s{tag}{mtag}{ttag}Mem"] = gib(r["peak_vram_mib"])
    fs_pre = row(s30, "fox_spin4_fused", "prefill_fwd", 32768)["tok_per_s"]
    fs_tr = row(s30, "fox_spin4_fused", "prefill_fwd_bwd", 32768)["tok_per_s"]
    pa_pre = row(i4, "fla_path_conv", "prefill_fwd", 32768)["tok_per_s"]
    pa_tr = row(i4, "fla_path_conv", "prefill_fwd_bwd", 32768)["tok_per_s"]
    m["sGainPre"] = pct_gain(fs_pre, pa_pre)
    m["sGainTrain"] = pct_gain(fs_tr, pa_tr)
    r_a = row(s30, "rope_fa", "prefill_fwd", 32768)["tok_per_s"]
    r_b = row(i4, "rope_fa", "prefill_fwd", 32768)["tok_per_s"]
    m["sRopeRunVar"] = f"{100.0 * abs(r_a - r_b) / max(r_a, r_b):.1f}"
    n_ok = sum(
        1
        for src in (s30,)
        for a in src.values()
        for mode in ("prefill_fwd", "prefill_fwd_bwd")
        for r in a[mode]
        if r["status"] == "ok"
    )
    n_all = sum(
        1
        for src in (s30,)
        for a in src.values()
        for mode in ("prefill_fwd", "prefill_fwd_bwd")
        for r in a[mode]
    )
    m["sThirtyOk"] = f"{n_ok}/{n_all}"

    s15 = stepc["systems_1p5b"]
    geo = s15["geometry"]
    m["gLayers"] = str(geo["n_layers"])
    m["gDmodel"] = f"{geo['d_model']:,}"
    m["gHeads"] = str(geo["n_heads"])
    m["gKvHeads"] = str(geo["n_kv_heads"])
    m["gGroup"] = str(geo["gqa_group_size"])
    m["gHeadDim"] = str(geo["head_dim"])
    m15 = s15["models"]
    arms15 = {"Rope": "rope_fa", "Pfox": "pure_fox_fused", "Fs": "fox_spin4_fused"}
    for tag, arm in arms15.items():
        for mode, mtag in (("prefill_fwd", "Pre"), ("prefill_fwd_bwd", "Train")):
            for T in (2048, 8192, 16384, 32768):
                r = row(m15, arm, mode, T)
                ttag = {2048: "Two", 8192: "Eight", 16384: "Sixteen", 32768: "Tt"}[T]
                m[f"b{tag}{mtag}{ttag}"] = comma(r["tok_per_s"])
                m[f"b{tag}{mtag}{ttag}Mem"] = gib(r["peak_vram_mib"])
        tp = m15[arm]["decode_tpot"]
        assert [r["prefill_len"] for r in tp] == [2048, 8192, 32768]
        for r, ttag in zip(tp, ("Two", "Eight", "Tt")):
            m[f"b{tag}Tpot{ttag}"] = f"{r['tpot_ms']:.1f}"
            m[f"b{tag}Dec{ttag}Mem"] = gib(r["peak_vram_mib"])
        m[f"b{tag}StateB"] = f"{tp[0]['total_transport_state_bytes']:,}"
        assert len({r["total_transport_state_bytes"] for r in tp}) == 1, (
            "decode state must be length-independent"
        )
    fs_state = m15["fox_spin4_fused"]["decode_tpot"][0]["total_transport_state_bytes"]
    m["bFsStateKiB"] = f"{fs_state / 1024.0:.1f}"
    # exact decomposition of the FoX-Spin(4) decode state per layer
    L, hkv, nb, d = (
        geo["n_layers"],
        geo["n_kv_heads"],
        geo["head_dim"] // 4,
        geo["d_model"],
    )
    conv_b = (4 - 1) * d * 2  # k = 4 causal depthwise conv window, BF16
    quat_b = hkv * nb * 2 * 4 * 4  # (q_L, q_R) per kv head per 4D block, FP32
    fg_b = geo["n_heads"] * 4  # running A_t per query head, FP32
    assert L * (conv_b + quat_b + fg_b) == fs_state, (
        "decode-state decomposition must be exact"
    )
    assert (
        L * fg_b
        == m15["pure_fox_fused"]["decode_tpot"][0]["total_transport_state_bytes"]
    )
    kv_r = m15["rope_fa"]["decode_tpot"][-1]["total_kv_active_mib"]
    kv_f = m15["fox_spin4_fused"]["decode_tpot"][-1]["total_kv_active_mib"]
    # per-key FP32 A_j cache: n_layers x n_heads x T x 4 B
    a_cache_mib = L * geo["n_heads"] * 32768 * 4 / 2**20
    assert abs((kv_f - kv_r) - a_cache_mib) < 0.1, (
        "KV-cache delta must equal the per-key A_j cache"
    )
    m["bKvRopeTt"] = f"{kv_r:.1f}"
    m["bKvFsTt"] = f"{kv_f:.1f}"
    m["bKvExtraPct"] = f"{100.0 * (kv_f - kv_r) / kv_r:.1f}"
    m["bConvB"] = f"{conv_b:,}"
    m["bQuatB"] = f"{quat_b:,}"
    m["bFgB"] = f"{fg_b:,}"
    m["bPerLayerB"] = f"{conv_b + quat_b + fg_b:,}"

    fpre = row(m15, "fox_spin4_fused", "prefill_fwd", 32768)["tok_per_s"]
    ppre = row(m15, "pure_fox_fused", "prefill_fwd", 32768)["tok_per_s"]
    ftr = row(m15, "fox_spin4_fused", "prefill_fwd_bwd", 32768)["tok_per_s"]
    ptr = row(m15, "pure_fox_fused", "prefill_fwd_bwd", 32768)["tok_per_s"]
    m["bOverPre"] = pct_drop(fpre, ppre)
    m["bOverTrain"] = pct_drop(ftr, ptr)

    # ------------------------------------------------------------------
    # Experiment 3: Qwen2.5-1.5B 100M-token attention-swap uptraining
    # ------------------------------------------------------------------
    dcard = load("qwen1p5b_full_dataset_card.json")
    m["uRepos"] = f"{dcard['train_unique_repos']:,}"
    m["uValRepos"] = f"{dcard['val_unique_repos']:,}"
    m["uOverlap"] = str(dcard["repo_overlap"])
    m["uValFiles"] = str(dcard["val_code_files"])
    up = {
        tag: load(f"qwen1p5b_full_{arm}.json")
        for tag, arm in (
            ("Fs", "fox_spin4"),
            ("Pfox", "pure_fox"),
            ("Rope", "rope_yarn"),
        )
    }
    for tag, d in up.items():
        r = d["result"]
        for T, ttag in (("2048", "Two"), ("8192", "Eight"), ("16384", "Sixteen")):
            m[f"u{tag}Ppl{ttag}"] = f"{r['eval_ppl'][T]['ppl']:.2f}"
            m[f"u{tag}Dthree{ttag}"] = (
                f"{r['eval_python_ast'][T]['delim_d3_acc_pct']:.1f}"
            )
            m[f"u{tag}Scope{ttag}"] = f"{r['eval_python_ast'][T]['scope_acc_pct']:.1f}"
            m[f"u{tag}Niah{ttag}"] = (
                f"{r['eval_multikey_niah'][T]['exact_match_pct']:.0f}"
            )
            m[f"u{tag}NiahTok{ttag}"] = (
                f"{r['eval_multikey_niah'][T]['token_acc_pct']:.1f}"
            )
        m[f"u{tag}Mem"] = gib(r["train"]["peak_vram_mib"])
        m[f"u{tag}Gpu"] = d["environment"]["gpu_name"].replace("NVIDIA ", "")
        m[f"u{tag}Steps"] = f"{r['train']['total_steps']:,}"
        m[f"u{tag}InitLoss"] = f"{r['train']['initial_loss']:.4f}"
        m[f"u{tag}AddedParams"] = f"{r['patch_info']['added_transport_params']:,}"
        m[f"u{tag}TokS"] = f"{r['train']['train_tok_per_s']:,.0f}"
    base_params = up["Rope"]["result"]["patch_info"]["total_params"]
    m["uBaseParams"] = f"{base_params / 1e9:.2f}"
    for tag in ("Fs", "Pfox"):
        m[f"u{tag}AddedPct"] = (
            f"{100.0 * up[tag]['result']['patch_info']['added_transport_params'] / base_params:.2f}"
        )
    cfg = up["Fs"]["result"]["config"]
    m["uTrainTok"] = f"{up['Fs']['result']['train']['trained_tokens']:,}"
    m["uSeqLen"] = f"{cfg['seq_len']:,}"
    m["uMicroBatch"] = str(cfg["micro_batch_size"])
    m["uGradAccum"] = str(cfg["grad_accum_steps"])
    m["uLr"] = f"{cfg['lr_backbone']:.0e}".replace("e-0", "{\\times}10^{-") + "}"
    m["uLrMult"] = f"{cfg['transport_lr_mult']:.0f}"
    m["uWd"] = f"{cfg['weight_decay']}"
    m["uWarm"] = f"{100 * cfg['warmup_frac']:.0f}"
    m["uRank"] = str(cfg["bivector_rank"])
    m["uBoundaryBias"] = f"{cfg['boundary_gate_bias']:.1f}"
    m["uForgetBias"] = f"{cfg['forget_gate_bias']:.1f}"
    m["uConvK"] = str(cfg["gen_conv_kernel_size"])
    fb = cfg["forget_gate_bias"]
    alpha0 = math.log1p(math.exp(fb))  # softplus(b_f) at initialization (w_f = 0)
    m["uAlphaInit"] = f"{alpha0:.1e}".replace("e-03", "{\\times}10^{-3}")
    m["uAInitTt"] = f"{alpha0 * 32768:.0f}"
    m["uForgetBiasInt"] = f"{fb:.0f}"
    mem_fs = up["Fs"]["result"]["train"]["peak_vram_mib"]
    mem_pf = up["Pfox"]["result"]["train"]["peak_vram_mib"]
    m["uFsMemDeltaMib"] = f"{mem_fs - mem_pf:.0f}"
    # ratios / deltas vs Pure FoX and vs the 18T reference ceiling
    rf, rp, rr = (up[t]["result"] for t in ("Fs", "Pfox", "Rope"))
    for T, ttag in (("8192", "Eight"), ("16384", "Sixteen")):
        m[f"uRatio{ttag}"] = (
            f"{rp['eval_ppl'][T]['ppl'] / rf['eval_ppl'][T]['ppl']:.2f}"
        )
        m[f"uDthreeGain{ttag}"] = (
            f"{rf['eval_python_ast'][T]['delim_d3_acc_pct'] - rp['eval_python_ast'][T]['delim_d3_acc_pct']:.1f}"
        )
        m[f"uScopeGain{ttag}"] = (
            f"{rf['eval_python_ast'][T]['scope_acc_pct'] - rp['eval_python_ast'][T]['scope_acc_pct']:.1f}"
        )
        m[f"uNiahTokGain{ttag}"] = (
            f"{rf['eval_multikey_niah'][T]['token_acc_pct'] - rp['eval_multikey_niah'][T]['token_acc_pct']:.1f}"
        )
    gaps = [
        rr["eval_python_ast"][T]["delim_d3_acc_pct"]
        - rf["eval_python_ast"][T]["delim_d3_acc_pct"]
        for T in ("2048", "8192", "16384")
    ]
    m["uCeilGapMin"] = f"{min(gaps):.1f}"
    m["uCeilGapMax"] = f"{max(gaps):.1f}"
    m["uBudgetPct"] = f"{100.0 * rf['train']['trained_tokens'] / 18e12:.5f}"
    ppl_fs = [rf["eval_ppl"][T]["ppl"] for T in ("2048", "8192", "16384")]
    m["uFsPplSpread"] = f"{max(ppl_fs) - min(ppl_fs):.2f}"
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--print", action="store_true", help="print every macro")
    args = ap.parse_args()
    macros = build()
    for name in macros:
        assert name.isalpha(), f"LaTeX macro names must be letters only: {name}"
    lines = [
        "% AUTO-GENERATED by paper/make_fox_spin4_numbers.py from benchmarks/results/*.json -- DO NOT EDIT.",
        "% Units: 1 GiB = 1024 MiB, 1 KiB = 1024 B.",
    ]
    # "{,}" keeps thousands separators unspaced in math mode and is harmless in text mode
    lines += [
        f"\\newcommand{{\\{k}}}{{{v.replace(',', '{,}')}}}"
        for k, v in sorted(macros.items())
    ]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if args.print:
        for k, v in sorted(macros.items()):
            print(f"{k:24s} {v}")
    print(f"wrote {len(macros)} macros -> {OUT}")


if __name__ == "__main__":
    main()
