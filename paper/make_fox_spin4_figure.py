#!/usr/bin/env python3
"""Regenerate ``paper/figures/fox_spin4_scaling_figure.pdf`` directly from ``benchmarks/results/*.json``.

Panel A: 30M from-scratch 2x2 factorial, 4x Python AST scope accuracy (n = 8 seeds).
Panel B: Qwen2.5-1.5B 100M-token zero-RoPE uptraining, held-out Python perplexity vs. context length.
Panel C: Qwen2.5-1.5B-geometry Pure-Triton prefill throughput on one NVIDIA L4 (BF16, B = 1).

Units: 1 GiB = 1024 MiB.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "benchmarks" / "results"
OUT = Path(__file__).resolve().parent / "figures" / "fox_spin4_scaling_figure.pdf"

NAVY = "#14212A"
TEAL = "#0F766E"
RED = "#C62828"
SLATE = "#6B7A88"
GREY = "#94A3B8"
BLUE = "#1F4E9E"
AMBER = "#B45309"


def load(name: str) -> dict:
    with open(RES / name, encoding="utf-8") as fh:
        return json.load(fh)


def mean(xs):
    return sum(xs) / len(xs)


def scope_mean(records) -> float:
    return mean([r["eval"]["horizons"]["4x"]["scope_acc_pct"] for r in records])


def main() -> None:
    v093 = load("v093_item1_missing_baselines.json")["models"]
    v092 = load("v092_gated_decoupled_exp_spin4.json")["models"]
    audit = load("v096_paired_stepA_vs_stepB_audit.json")
    pf = audit["fox_spin4_vs_pure_fox"]["4x_scope"]
    pa = audit["fox_spin4_vs_fla_path_conv"]["4x_scope"]
    bars = [
        ("NoPE", scope_mean(v093["nope"]), GREY),
        ("RoPE\n+YaRN", scope_mean(v093["rope_yarn"]), GREY),
        ("ALiBi", scope_mean(v093["alibi"]), SLATE),
        ("Spin(4)\nonly", scope_mean(v092["all6_gated_exp_spin4_zc"]), "#60A5FA"),
        ("FoX\nonly", pf["mean_y"], RED),
        ("PaTH\n+conv", pa["mean_y"], AMBER),
        ("FoX-\nSpin(4)", pf["mean_x"], TEAL),
    ]

    up = {
        a: load(f"qwen1p5b_full_{a}.json")["result"]
        for a in ("pure_fox", "fox_spin4", "rope_yarn")
    }
    lens = ["2048", "8192", "16384"]

    sysm = load("stepc_fox_spin4_systems_l4.json")["systems_1p5b"]["models"]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.edgecolor": "#4E5E69",
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlesize": 10,
            "axes.titlecolor": NAVY,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.9))

    # ---------------- Panel A ----------------
    ax = axes[0]
    xs = range(len(bars))
    ax.bar(
        xs,
        [b[1] for b in bars],
        color=[b[2] for b in bars],
        width=0.66,
        edgecolor="#1F2937",
        linewidth=0.4,
    )
    for x, (_, v, _) in zip(xs, bars):
        ax.text(
            x,
            v + 0.8,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold" if x == len(bars) - 1 else "normal",
            color=NAVY,
        )
    ax.set_xticks(list(xs))
    ax.set_xticklabels([b[0] for b in bars], fontsize=8)
    ax.set_ylabel(r"4$\times$ AST scope accuracy (%)")
    ax.set_ylim(0, 52)
    ax.grid(axis="y", ls="--", lw=0.4, alpha=0.6)
    ax.set_title("A. 30M from scratch, n = 8 seeds")
    ax.text(
        0.03,
        0.97,
        f"vs. Pure FoX: {audit['fox_spin4_vs_pure_fox']['4x_scope']['wins']}/8 seeds, $p_{{perm}}$ = {pf['p_perm_exact']:.4f}\n"
        f"vs. PaTH+conv: {pa['wins']}/8 seeds, $p_{{perm}}$ = {pa['p_perm_exact']:.4f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        color=TEAL,
        bbox={
            "boxstyle": "square,pad=0.35",
            "fc": "#F6FBF8",
            "ec": "#2E8B57",
            "lw": 0.5,
        },
    )

    # ---------------- Panel B ----------------
    ax = axes[1]
    xpos = [0, 1, 2]
    styles = [
        ("pure_fox", "Pure FoX (zero RoPE)", RED, "o", "--"),
        ("fox_spin4", "FoX-Spin(4) (zero RoPE)", TEAL, "s", "-"),
        ("rope_yarn", "Native RoPE (18T ceiling)", SLATE, "^", ":"),
    ]
    for arm, label, col, mk, ls in styles:
        ys = [up[arm]["eval_ppl"][t]["ppl"] for t in lens]
        ax.plot(
            xpos,
            ys,
            ls=ls,
            marker=mk,
            color=col,
            lw=2.0 if arm != "rope_yarn" else 1.6,
            ms=6,
            label=label,
        )
        for x, y in zip(xpos, ys):
            if x == 0:
                dy = {"pure_fox": 0.05, "fox_spin4": 0.08, "rope_yarn": -0.22}[arm]
                ax.text(
                    x - 0.07,
                    y + dy,
                    f"{y:.2f}",
                    ha="right",
                    va="center",
                    fontsize=8,
                    color=col,
                    fontweight="bold" if arm != "rope_yarn" else "normal",
                )
                continue
            dy = {"pure_fox": 0.22, "rope_yarn": -0.34, "fox_spin4": 0.17}[arm]
            if arm == "pure_fox" and x == 1:
                dy = -0.5
            ax.text(
                x + (0.12 if arm == "pure_fox" and x == 1 else 0),
                y + dy,
                f"{y:.2f}",
                ha="center",
                fontsize=8,
                color=col,
                fontweight="bold" if arm != "rope_yarn" else "normal",
            )
    ax.set_xticks(xpos)
    ax.set_xticklabels(
        [r"2K (1$\times$)", r"8K (4$\times$)", r"16K (8$\times$)"], fontsize=9
    )
    ax.set_xlim(-0.45, 2.25)
    ax.set_ylim(1.6, 8.0)
    ax.set_ylabel("Held-out Python perplexity")
    ax.grid(ls="--", lw=0.4, alpha=0.6)
    ax.legend(loc="upper left", fontsize=8, frameon=True, edgecolor="#B9C6CC")
    ax.set_title("B. Qwen2.5-1.5B, 100M-token uptraining")
    r8 = (
        up["pure_fox"]["eval_ppl"]["8192"]["ppl"]
        / up["fox_spin4"]["eval_ppl"]["8192"]["ppl"]
    )
    r16 = (
        up["pure_fox"]["eval_ppl"]["16384"]["ppl"]
        / up["fox_spin4"]["eval_ppl"]["16384"]["ppl"]
    )
    ax.text(
        0.98,
        4.25,
        f"Pure FoX / FoX-Spin(4):\n{r8:.2f}$\\times$ at 8K, {r16:.2f}$\\times$ at 16K",
        fontsize=8,
        color=NAVY,
        ha="left",
        bbox={
            "boxstyle": "square,pad=0.35",
            "fc": "#EEF4FB",
            "ec": "#2F6DB0",
            "lw": 0.5,
        },
    )

    # ---------------- Panel C ----------------
    ax = axes[2]
    Ts = [2048, 8192, 16384, 32768]
    cstyles = [
        ("rope_fa", "RoPE + FA2 (SDPA)", SLATE, "^", ":"),
        ("pure_fox_fused", "Pure FoX (Triton)", RED, "o", "--"),
        ("fox_spin4_fused", "FoX-Spin(4) (Triton)", TEAL, "s", "-"),
    ]
    last = {}
    for arm, label, col, mk, ls in cstyles:
        rows = {r["seq_len"]: r for r in sysm[arm]["prefill_fwd"]}
        ys = [rows[T]["tok_per_s"] / 1000.0 for T in Ts]
        ax.plot(
            range(4),
            ys,
            ls=ls,
            marker=mk,
            color=col,
            lw=2.0 if arm != "rope_fa" else 1.6,
            ms=6,
            label=label,
        )
        last[arm] = rows[32768]
    ax.set_xticks(range(4))
    ax.set_xticklabels(["2K", "8K", "16K", "32K"])
    ax.set_xlim(-0.3, 3.55)
    ax.set_ylim(0, 18)
    ax.set_ylabel("Prefill throughput (k tokens/s)")
    ax.grid(ls="--", lw=0.4, alpha=0.6)
    ax.legend(loc="upper right", fontsize=8, frameon=True, edgecolor="#B9C6CC")
    ax.set_title("C. Qwen2.5-1.5B geometry, prefill")
    fr, pr, rr = last["fox_spin4_fused"], last["pure_fox_fused"], last["rope_fa"]
    ax.text(
        3.05,
        rr["tok_per_s"] / 1000.0 + 0.7,
        f"{rr['tok_per_s'] / 1000:.2f}k\n{rr['peak_vram_mib'] / 1024:.2f} GiB",
        fontsize=8,
        color=SLATE,
        ha="center",
    )
    ax.text(
        3.1,
        fr["tok_per_s"] / 1000.0 - 2.35,
        f"{fr['tok_per_s'] / 1000:.2f}k\n{fr['peak_vram_mib'] / 1024:.2f} GiB",
        fontsize=8,
        color=TEAL,
        ha="center",
        fontweight="bold",
    )
    ax.text(
        0.03,
        0.05,
        f"T = 32K: {100 * (1 - fr['tok_per_s'] / pr['tok_per_s']):.1f}% below Pure FoX,\n"
        f"{fr['peak_vram_mib'] / 1024:.2f} vs. {rr['peak_vram_mib'] / 1024:.2f} GiB (RoPE), 0 OOM",
        transform=ax.transAxes,
        fontsize=8,
        color=NAVY,
        ha="left",
        va="bottom",
        bbox={
            "boxstyle": "square,pad=0.35",
            "fc": "#F6FBF8",
            "ec": "#2E8B57",
            "lw": 0.5,
        },
    )

    fig.tight_layout(w_pad=1.6)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
