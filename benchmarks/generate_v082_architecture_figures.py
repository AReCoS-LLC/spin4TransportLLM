#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Generate clean, reproducible 300-DPI architecture & roadmap figures:
  - fig6_closed_loop_and_research_map.png:
      Production Open-Loop LLMs vs. Active 2025-2026 Research vs. Proposed Closed-Loop Stack
  - fig7_staged_learning_roadmap.png:
      Proposed Closed-Loop Runtime Architecture & 4-Stage Continual-Learning Roadmap

Exports to:
  - paper/
  - docs/assets/
  - docs_local/source/ (if present, kept local/untracked)
"""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent

# Exact AReCoS Unified Role-Color Palette
INK = "#14212A"
MUTED = "#5A6B77"
BORDER = "#9AAAB5"
GREY_BG = "#F2F4F6"
BLUE_TINT = "#EEF4FB"
BLUE_FILL = "#D3E6F8"
BLUE_LINE = "#1F4E9E"
BLUE_DEEP = "#153875"
GREEN_TINT = "#F2FAF5"
GREEN_LINE = "#2E8B57"
GREEN_DARK = "#175636"
RES_BG = "#FFF8E6"
RES_LINE = "#C27803"
RES_TEXT = "#7C4A03"
FAULT_LINE = "#DC2626"
FAULT_SOFT = "#FEE2E2"
FAULT_DARK = "#991B1B"


def _arrow(ax, x1: float, y1: float, x2: float, y2: float, color: str = INK, lw: float = 1.8, ls: str = "-") -> None:
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>,head_length=6.4,head_width=3.7",
            color=color,
            linewidth=lw,
            linestyle=ls,
            zorder=5,
        )
    )


def _ortho(ax, pts, color: str = INK, lw: float = 1.8, ls: str = "-") -> None:
    ax.plot(
        [p[0] for p in pts[:-1]],
        [p[1] for p in pts[:-1]],
        color=color,
        linewidth=lw,
        linestyle=ls,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=5,
    )
    _arrow(ax, pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], color=color, lw=lw, ls=ls)


def _pill(ax, x: float, y: float, text: str, color: str, bg: str = "white", ec: str | None = None, fs: float = 7.2) -> None:
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight="bold",
        color=color,
        family="DejaVu Sans",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=bg, edgecolor=ec or color, linewidth=0.85),
        zorder=8,
    )


def _box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    sub: str,
    fc: str,
    ec: str,
    title_c: str = INK,
    sub_c: str = MUTED,
    lw: float = 1.7,
    r: float = 0.85,
    tag: str | None = None,
    tag_fc: str | None = None,
    fs_t: float = 9.5,
    fs_s: float = 7.9,
    linespacing: float = 1.26,
    y_t_frac: float | None = None,
    y_s_frac: float | None = None,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0.20,rounding_size={r}",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            zorder=3,
        )
    )
    if y_t_frac is None:
        y_t = y + h * (0.64 if not tag else 0.74)
    else:
        y_t = y + h * y_t_frac
    if y_s_frac is None:
        y_s = y + h * (0.29 if not tag else 0.43)
    else:
        y_s = y + h * y_s_frac

    ax.text(
        x + w / 2,
        y_t,
        title,
        ha="center",
        va="center",
        fontsize=fs_t,
        fontweight="bold",
        color=title_c,
        family="DejaVu Sans",
        zorder=4,
    )
    if sub:
        ax.text(
            x + w / 2,
            y_s,
            sub,
            ha="center",
            va="center",
            fontsize=fs_s,
            color=sub_c,
            family="DejaVu Sans",
            linespacing=linespacing,
            zorder=4,
        )
    if tag:
        bw = max(len(tag) * 0.54 + 2.2, 9.6)
        bh = 1.72
        bx = x + (w - bw) / 2
        by = y + 0.44
        ax.add_patch(
            FancyBboxPatch(
                (bx, by),
                bw,
                bh,
                boxstyle="round,pad=0.06,rounding_size=0.38",
                facecolor=tag_fc or BLUE_LINE,
                edgecolor="none",
                zorder=6,
            )
        )
        ax.text(
            bx + bw / 2,
            by + bh / 2,
            tag,
            ha="center",
            va="center",
            fontsize=6.9,
            fontweight="bold",
            color="white",
            family="DejaVu Sans",
            zorder=7,
        )


def build_fig6(out_paths: list[Path]) -> None:
    fig, ax = plt.subplots(figsize=(14.4, 9.4), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 71)
    ax.axis("off")

    def res_note(x: float, y: float, w: float, h: float, text: str) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.10,rounding_size=0.4",
                facecolor=RES_BG,
                edgecolor=RES_LINE,
                linewidth=1.1,
                linestyle="--",
                zorder=5,
            )
        )
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=6.9,
            fontweight="bold",
            color=RES_TEXT,
            family="DejaVu Sans",
            linespacing=1.18,
            zorder=6,
        )

    ax.text(
        2.2,
        68.5,
        "LLM Architecture Map: Production Today  vs.  Active Research  vs.  Proposed Closed-Loop Stack",
        fontsize=14.0,
        fontweight="bold",
        color=INK,
        family="DejaVu Sans",
    )
    ax.text(
        2.2,
        66.0,
        "GREY = Production LLMs Today   |   AMBER DASHED = Active 2025–2026 Research   |   BLUE = Proposed Closed-Loop Architecture (AReCoS)",
        fontsize=8.6,
        fontweight="bold",
        color=BLUE_LINE,
        family="DejaVu Sans",
    )
    ax.plot([2.2, 97.8], [64.6, 64.6], color=BORDER, linewidth=1.0)

    # PANEL A
    ax.add_patch(
        FancyBboxPatch(
            (2.2, 52.0),
            95.6,
            11.2,
            boxstyle="round,pad=0.22,rounding_size=0.9",
            facecolor=GREY_BG,
            edgecolor=BORDER,
            linewidth=1.0,
            zorder=1,
        )
    )
    ax.text(
        3.8,
        61.8,
        "A. PRODUCTION LLMs TODAY  (Open-Loop Feedforward Only — No Closed-Loop Supervisor)",
        fontsize=9.6,
        fontweight="bold",
        color=MUTED,
        family="DejaVu Sans",
        zorder=2,
    )
    _box(ax, 4.2, 53.5, 15.0, 6.2, "User Prompt", "App Input", "white", BORDER, MUTED, MUTED, lw=1.3)
    _box(
        ax,
        25.2,
        53.5,
        35.0,
        6.2,
        "Existing Base LLM (Frozen)",
        "Gemini / Llama / Qwen  •  All Domains Mixed",
        "white",
        BORDER,
        MUTED,
        MUTED,
        lw=1.3,
    )
    _box(ax, 66.2, 53.5, 13.5, 6.2, "Sampler", "Next Token", "white", BORDER, MUTED, MUTED, lw=1.3)
    _box(ax, 84.2, 53.5, 11.6, 6.2, "Output", "Unverified", FAULT_SOFT, FAULT_LINE, FAULT_DARK, FAULT_DARK, lw=1.4)
    _arrow(ax, 19.5, 56.6, 24.9, 56.6, MUTED)
    _arrow(ax, 60.5, 56.6, 65.9, 56.6, MUTED)
    _arrow(ax, 80.0, 56.6, 83.9, 56.6, FAULT_LINE)

    # PANEL B
    ax.add_patch(
        FancyBboxPatch(
            (2.2, 6.6),
            95.6,
            43.6,
            boxstyle="round,pad=0.22,rounding_size=0.9",
            facecolor="white",
            edgecolor=BLUE_LINE,
            linewidth=1.5,
            zorder=1,
        )
    )
    ax.text(
        3.8,
        48.7,
        "B. PROPOSED CLOSED-LOOP ARCHITECTURE  (Blue = AReCoS Modules, Amber Dashed = Ongoing Research; Future LM-Scale Direction)",
        fontsize=9.1,
        fontweight="bold",
        color=BLUE_DEEP,
        family="DejaVu Sans",
        zorder=2,
    )

    _box(ax, 3.8, 34.4, 11.4, 9.6, "User\nPrompt", "Existing\nApp Input", GREY_BG, BORDER, MUTED, MUTED, lw=1.3)
    _box(ax, 84.6, 34.4, 11.6, 9.6, "Verified\nOutput", "Audited &\nSafe", BLUE_FILL, BLUE_LINE, BLUE_DEEP, INK, lw=1.9)

    # FAST INNER LOOP
    ax.add_patch(
        FancyBboxPatch(
            (17.8, 31.2),
            64.2,
            15.8,
            boxstyle="round,pad=0.2,rounding_size=0.85",
            facecolor="#FAFBFC",
            edgecolor=BORDER,
            linewidth=1.1,
            linestyle="--",
            zorder=2,
        )
    )
    ax.text(
        19.2,
        45.8,
        "FAST INNER LOOP  (Existing Grey LLM + Lightweight Blue Geometric Modules)",
        fontsize=8.4,
        fontweight="bold",
        color=INK,
        family="DejaVu Sans",
        zorder=3,
    )

    _box(
        ax,
        19.4,
        34.6,
        17.6,
        9.6,
        "Existing Base LLM",
        "Frozen Backbone\n(Gemini / Qwen / Llama)",
        GREY_BG,
        BORDER,
        MUTED,
        MUTED,
        lw=1.4,
        tag="PRODUCTION (GREY)",
        tag_fc=MUTED,
    )
    _box(
        ax,
        39.4,
        34.6,
        19.6,
        9.6,
        "SO(4) + 1-Pole EMA",
        "Exp-Spin(4) State Tracking\n(1.05x RoPE, 96.7% Dyck-3, 100% MQAR)",
        BLUE_FILL,
        BLUE_LINE,
        BLUE_DEEP,
        INK,
        lw=1.85,
        tag="AReCoS: ROW-2 ENGINE",
        tag_fc=BLUE_LINE,
        fs_s=7.2,
    )
    _box(
        ax,
        61.4,
        34.6,
        19.0,
        9.6,
        "Isolated Leaves",
        "Locked Domains (0% Forget)\n+ Passive A_ij Bridges (Proposed)",
        BLUE_FILL,
        BLUE_LINE,
        BLUE_DEEP,
        INK,
        lw=1.85,
        tag="AReCoS: ZERO-DRIFT BANK",
        tag_fc=BLUE_LINE,
        fs_s=7.3,
    )

    res_note(39.4, 31.5, 19.6, 2.45, "Research Ongoing:\nPaTH / DeltaProduct (Householder)")
    res_note(61.4, 31.5, 19.0, 2.45, "Research Ongoing:\nBTM / LoRA-Hub (No Lyapunov Proof)")

    # WISE OUTER SUPERVISOR
    ax.add_patch(
        FancyBboxPatch(
            (17.8, 8.6),
            64.2,
            16.4,
            boxstyle="round,pad=0.2,rounding_size=0.85",
            facecolor=BLUE_TINT,
            edgecolor=BLUE_LINE,
            linewidth=1.35,
            zorder=2,
        )
    )
    ax.text(
        19.2,
        23.8,
        "WISE OUTER SUPERVISOR  (Closes the Open Loop)",
        fontsize=8.3,
        fontweight="bold",
        color=BLUE_DEEP,
        family="DejaVu Sans",
        bbox=dict(boxstyle="round,pad=0.14", facecolor=BLUE_TINT, edgecolor="none"),
        zorder=7,
    )

    _box(
        ax,
        19.4,
        12.4,
        29.5,
        9.8,
        "Wise Verifier & Orthogonal Router",
        "Thin-SVD Domain Router  +  Deterministic Verifier\n(Orthog-PhysGuard + Path-A Fisher-Rao Filter)",
        BLUE_FILL,
        BLUE_LINE,
        BLUE_DEEP,
        INK,
        lw=1.95,
        tag="AReCoS: COMMERCIAL ENTRY (START HERE)",
        tag_fc=BLUE_DEEP,
    )
    _box(
        ax,
        51.4,
        12.4,
        29.0,
        9.8,
        "Slow Observer Memory Governor",
        "Gain-Scheduled Luenberger or Subspace Kalman\n(Proposed: Noise Filtering & Fact Consolidation)",
        BLUE_FILL,
        BLUE_LINE,
        BLUE_DEEP,
        INK,
        lw=1.85,
        tag="AReCoS: PROPOSED MEMORY",
        tag_fc=BLUE_LINE,
    )

    res_note(19.4, 9.0, 29.5, 2.65, "Research Ongoing: System-2 / Dyve\n(Probabilistic LLM-as-a-Judge Only)")
    res_note(
        51.4,
        9.0,
        29.0,
        2.65,
        "Research Ongoing: Google Titans / Nested Learning / Sleep\n(Heuristic Replay — No Lyapunov Stability Proof)",
    )

    # Clean Arrows
    _arrow(ax, 15.5, 39.4, 19.1, 39.4, MUTED)
    _arrow(ax, 37.3, 39.4, 39.1, 39.4, BLUE_LINE)
    _arrow(ax, 59.3, 39.4, 61.1, 39.4, BLUE_LINE)
    _arrow(ax, 80.7, 39.4, 84.3, 39.4, BLUE_DEEP, lw=2.0)

    _ortho(ax, [(9.5, 34.1), (9.5, 17.3), (19.1, 17.3)], BLUE_LINE, lw=1.7)
    _pill(ax, 9.5, 26.2, "Prompt\nContext", BLUE_DEEP, BLUE_TINT, BLUE_LINE, fs=7.3)

    _ortho(ax, [(34.0, 22.5), (34.0, 28.2), (49.2, 28.2), (49.2, 31.0)], BLUE_DEEP, lw=1.9)
    _pill(ax, 34.0, 28.2, "Feedback: Guide / Select Leaf / Fix", BLUE_DEEP, BLUE_TINT, BLUE_LINE, fs=7.3)

    _arrow(ax, 65.5, 22.5, 65.5, 31.0, BLUE_LINE, lw=1.75, ls=":")
    _pill(ax, 60.5, 28.2, "Safe Update", BLUE_DEEP, "white", BLUE_LINE, fs=7.2)

    _arrow(ax, 76.0, 31.0, 76.0, 22.5, BLUE_LINE, lw=1.75, ls="--")
    _pill(ax, 76.0, 28.2, "Draft + Error e_t", BLUE_DEEP, BLUE_TINT, BLUE_LINE, fs=7.2)

    _arrow(ax, 49.2, 17.3, 51.1, 17.3, BLUE_LINE, lw=1.6)
    _ortho(ax, [(34.0, 8.4), (34.0, 7.4), (90.4, 7.4), (90.4, 34.1)], BLUE_DEEP, lw=1.9)
    _pill(ax, 90.4, 21.0, "Verified\nApproval\nGate", BLUE_DEEP, BLUE_TINT, BLUE_LINE, fs=7.3)

    # 3-COLOR KEY
    ax.add_patch(
        FancyBboxPatch(
            (2.2, 0.8),
            95.6,
            4.6,
            boxstyle="round,pad=0.15,rounding_size=0.6",
            facecolor="#F8FAFC",
            edgecolor=BORDER,
            linewidth=1.0,
        )
    )
    ax.text(
        3.6,
        4.1,
        "3-COLOR KEY  —  PRODUCTION TODAY  vs.  ONGOING RESEARCH  vs.  PROPOSED CLOSED-LOOP STACK:",
        fontsize=8.1,
        fontweight="bold",
        color=INK,
        family="DejaVu Sans",
    )
    for kx, fc, ec, ls, txt in [
        (3.6, GREY_BG, BORDER, "-", "GREY = Production LLM Today"),
        (31.2, RES_BG, RES_LINE, "--", "AMBER DASHED = Ongoing 2025–2026 Research"),
        (66.8, BLUE_FILL, BLUE_LINE, "-", "BLUE = Proposed Closed-Loop Stack (AReCoS)"),
    ]:
        ax.add_patch(
            FancyBboxPatch(
                (kx, 1.55),
                2.1,
                1.30,
                boxstyle="round,pad=0.04,rounding_size=0.25",
                facecolor=fc,
                edgecolor=ec,
                linewidth=1.5,
                linestyle=ls,
            )
        )
        ax.text(kx + 2.7, 2.20, txt, va="center", fontsize=7.6, fontweight="bold", color=INK, family="DejaVu Sans")

    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def build_fig7(out_paths: list[Path]) -> None:
    fig, ax = plt.subplots(figsize=(14.6, 10.3), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 77)
    ax.axis("off")

    # Header
    ax.text(
        2.2,
        74.5,
        "Proposed Closed-Loop LLM Architecture  &  4-Stage Learning Roadmap (Future Direction)",
        fontsize=14.2,
        fontweight="bold",
        color=INK,
        family="DejaVu Sans",
    )
    ax.text(
        2.2,
        72.0,
        "Post-v0.8.3 Row-2 Design: Fast Inner Loop (No 4x4 Inner Riccati)  +  Outer Supervisory Feedback  +  4-Stage Roadmap (Not Yet Validated at LM Scale)",
        fontsize=8.3,
        fontweight="bold",
        color=BLUE_LINE,
        family="DejaVu Sans",
    )
    ax.plot([2.2, 97.8], [70.6, 70.6], color=BORDER, linewidth=1.0)

    # TOP PANEL: RUNTIME ARCHITECTURE
    ax.add_patch(
        FancyBboxPatch(
            (2.2, 41.2),
            95.6,
            28.0,
            boxstyle="round,pad=0.22,rounding_size=0.9",
            facecolor="white",
            edgecolor=BLUE_LINE,
            linewidth=1.4,
            zorder=1,
        )
    )
    ax.text(
        3.6,
        67.7,
        "1. PROPOSED RUNTIME ARCHITECTURE  —  GREY = Existing LLM Today   |   BLUE = Three Modular Additions",
        fontsize=9.5,
        fontweight="bold",
        color=BLUE_DEEP,
        family="DejaVu Sans",
        zorder=2,
    )

    # Fast Inner Row
    _box(ax, 3.8, 56.2, 11.2, 9.2, "User\nPrompt", "Input", GREY_BG, BORDER, MUTED, MUTED, lw=1.3, fs_t=9.0)
    _box(
        ax,
        18.0,
        56.2,
        17.5,
        9.2,
        "Existing Base LLM",
        "Frozen Backbone\n(Gemini / Qwen / Llama)",
        GREY_BG,
        BORDER,
        MUTED,
        MUTED,
        lw=1.3,
        tag="EXISTING (GREY)",
        tag_fc=MUTED,
        fs_t=8.9,
        fs_s=7.4,
    )
    _box(
        ax,
        38.5,
        56.2,
        20.0,
        9.2,
        "Module A: Fast Inner Engine",
        "SO(4) Exp-Spin(4) + 1-Pole EMA\n(1.05x RoPE • 96.7% Dyck-3 • 100% MQAR)",
        BLUE_FILL,
        BLUE_LINE,
        BLUE_DEEP,
        INK,
        lw=1.8,
        tag="NO SLOW 4x4 RICCATI",
        tag_fc=BLUE_LINE,
        fs_t=8.6,
        fs_s=7.0,
    )
    _box(
        ax,
        61.5,
        56.2,
        20.0,
        9.2,
        "Module B: Domain Plant Bank",
        "Locked Diagonal Leaves (0% Forget)\n+ Passive Bridges P_i A_ij = -A_ji^T P_j",
        BLUE_FILL,
        BLUE_LINE,
        BLUE_DEEP,
        INK,
        lw=1.8,
        tag="STAGED MEMORY",
        tag_fc=BLUE_LINE,
        fs_t=8.6,
        fs_s=7.1,
    )
    _box(ax, 84.6, 56.2, 11.6, 9.2, "Verified\nOutput", "Audited &\nSafe", BLUE_FILL, BLUE_LINE, BLUE_DEEP, INK, lw=1.8, fs_t=9.0)

    # Wise Outer Supervisor Row — FIXED 2-line subtitle wrapping on C1 & C2 with generous margins!
    ax.add_patch(
        FancyBboxPatch(
            (18.0, 42.6),
            63.5,
            9.3,
            boxstyle="round,pad=0.18,rounding_size=0.75",
            facecolor=BLUE_TINT,
            edgecolor=BLUE_LINE,
            linewidth=1.3,
            zorder=2,
        )
    )
    _box(
        ax,
        19.2,
        43.4,
        29.6,
        7.7,
        "Module C1: Wise Outer Feedback Supervisor",
        "Thin-SVD Domain Router + Deterministic Verifier\n(Orthog-PhysGuard + Path-A Fisher-Rao Filter)",
        BLUE_FILL,
        BLUE_LINE,
        BLUE_DEEP,
        INK,
        lw=1.8,
        fs_t=8.3,
        fs_s=7.0,
        linespacing=1.24,
        y_t_frac=0.73,
        y_s_frac=0.31,
    )
    _box(
        ax,
        51.2,
        43.4,
        29.2,
        7.7,
        "Module C2: Slow Observer Memory Governor",
        "Gain-Scheduled Luenberger / Subspace Kalman\n(Proposed: Noise Filtering & Fact Consolidation)",
        BLUE_FILL,
        BLUE_LINE,
        BLUE_DEEP,
        INK,
        lw=1.7,
        fs_t=8.3,
        fs_s=7.0,
        linespacing=1.24,
        y_t_frac=0.73,
        y_s_frac=0.31,
    )

    # Clean Arrows in Top Panel
    _arrow(ax, 15.2, 60.8, 17.8, 60.8, MUTED)
    _arrow(ax, 35.8, 60.8, 38.3, 60.8, BLUE_LINE)
    _arrow(ax, 58.8, 60.8, 61.3, 60.8, BLUE_LINE)
    _arrow(ax, 81.8, 60.8, 84.4, 60.8, BLUE_DEEP, lw=2.0)

    _ortho(ax, [(9.4, 55.9), (9.4, 47.25), (18.9, 47.25)], BLUE_LINE, lw=1.65)
    _pill(ax, 9.4, 52.0, "Context", BLUE_DEEP, BLUE_TINT, BLUE_LINE, fs=7.1)

    _arrow(ax, 34.0, 51.4, 34.0, 55.9, BLUE_DEEP, lw=1.8)
    _pill(ax, 34.0, 53.7, "Feedback: Guide / Select Leaf / Fix", BLUE_DEEP, BLUE_TINT, BLUE_LINE, fs=7.0)

    _arrow(ax, 65.0, 51.4, 65.0, 55.9, BLUE_LINE, lw=1.65, ls=":")
    _pill(ax, 62.6, 53.7, "Safe Update", BLUE_DEEP, "white", BLUE_LINE, fs=6.9)

    _arrow(ax, 75.5, 55.9, 75.5, 51.4, BLUE_LINE, lw=1.65, ls="--")
    _pill(ax, 75.5, 53.7, "Draft + Error e_t", BLUE_DEEP, BLUE_TINT, BLUE_LINE, fs=6.9)

    _arrow(ax, 49.1, 47.25, 50.9, 47.25, BLUE_LINE, lw=1.5)
    _ortho(ax, [(34.0, 43.1), (34.0, 41.8), (90.4, 41.8), (90.4, 55.9)], BLUE_DEEP, lw=1.8)
    _pill(ax, 90.4, 48.8, "Approval\nGate", BLUE_DEEP, BLUE_TINT, BLUE_LINE, fs=7.1)

    # BOTTOM PANEL: 4-STAGE LEARNING PIPELINE
    ax.add_patch(
        FancyBboxPatch(
            (2.2, 10.2),
            95.6,
            29.0,
            boxstyle="round,pad=0.22,rounding_size=0.9",
            facecolor="#FAFBFC",
            edgecolor=BLUE_LINE,
            linewidth=1.35,
            zorder=1,
        )
    )
    ax.text(
        3.6,
        37.7,
        "2. PROPOSED FOUR-STAGE TRAINING PIPELINE  —  From Orthogonal Domain Portions to Modular Continual Learning",
        fontsize=9.4,
        fontweight="bold",
        color=BLUE_DEEP,
        family="DejaVu Sans",
        zorder=2,
    )

    st_w = 21.6
    st_y = 20.6
    st_h = 15.6
    xs = [3.6, 27.2, 50.8, 74.4]

    _box(
        ax,
        xs[0],
        st_y,
        st_w,
        st_h,
        "STAGE 1\nOrthogonal Data Split",
        "• Split corpus into K domains\n  (Code, Physics, Bio, Finance...)\n• Extract shared syntax base U_0\n• Thin-SVD + Gram-Schmidt:\n  U_i orthogonal to U_0",
        BLUE_TINT,
        BLUE_LINE,
        BLUE_DEEP,
        INK,
        lw=1.6,
        tag="SMALL PORTIONS",
        tag_fc=BLUE_LINE,
        fs_t=8.9,
        fs_s=7.2,
    )
    _box(
        ax,
        xs[1],
        st_y,
        st_w,
        st_h,
        "STAGE 2\nDomain Learners (A_ii)",
        "• Train each domain independently\n  on 1/K corpus portion (1 GPU)\n• Certify Hurwitz stability P_i > 0\n• LOCK (A_ii, B_ii) after training\n• Result: EXACT 0.00% forgetting",
        BLUE_FILL,
        BLUE_LINE,
        BLUE_DEEP,
        INK,
        lw=1.7,
        tag="LOCKED DIAGONALS",
        tag_fc=BLUE_DEEP,
        fs_t=8.9,
        fs_s=7.2,
    )
    _box(
        ax,
        xs[2],
        st_y,
        st_w,
        st_h,
        "STAGE 3\nRecursive Subdomains",
        "• Branch inside each domain:\n  HVAC -> RTU / Chiller / HP\n  Code -> Python / C++ / SQL\n• Residual orthogonal leaf A_{i,s}\n• Zero interference with parent",
        BLUE_TINT,
        BLUE_LINE,
        BLUE_DEEP,
        INK,
        lw=1.6,
        tag="HIERARCHICAL TREE",
        tag_fc=BLUE_LINE,
        fs_t=8.9,
        fs_s=7.2,
    )
    _box(
        ax,
        xs[3],
        st_y,
        st_w,
        st_h,
        "STAGE 4\nCross-Domain Assembly",
        "• Connect co-occurring pairs ONLY\n  via passive A_ij = P_i^{-1} G_ij\n  and A_ji = -P_j^{-1} G_ij^T\n• Guaranteed global Vdot < 0\n• Outer supervisor audits updates",
        BLUE_FILL,
        BLUE_LINE,
        BLUE_DEEP,
        INK,
        lw=1.75,
        tag="ASSEMBLED SYSTEM",
        tag_fc=BLUE_DEEP,
        fs_t=8.9,
        fs_s=7.2,
    )

    _arrow(ax, xs[0] + st_w + 0.2, st_y + st_h / 2, xs[1] - 0.2, st_y + st_h / 2, BLUE_DEEP, lw=2.0)
    _arrow(ax, xs[1] + st_w + 0.2, st_y + st_h / 2, xs[2] - 0.2, st_y + st_h / 2, BLUE_DEEP, lw=2.0)
    _arrow(ax, xs[2] + st_w + 0.2, st_y + st_h / 2, xs[3] - 0.2, st_y + st_h / 2, BLUE_DEEP, lw=2.0)

    # Gated Scale Ladder inside bottom of Panel 2
    ax.add_patch(
        FancyBboxPatch(
            (3.6, 11.4),
            92.4,
            7.6,
            boxstyle="round,pad=0.14,rounding_size=0.6",
            facecolor="white",
            edgecolor=BORDER,
            linewidth=1.0,
            zorder=2,
        )
    )
    ax.text(
        5.0,
        17.5,
        "GATED VALIDATION LADDER  (Zero Paid Cloud Spend Until Each Gate Passes Head-to-Head vs. Bulk Training, BTM/BTX, LoRA & RAG):",
        fontsize=7.9,
        fontweight="bold",
        color=INK,
        family="DejaVu Sans",
        zorder=3,
    )

    _box(
        ax,
        5.0,
        12.1,
        27.8,
        4.3,
        "GATE 0 — SMALL-SCALE VERIFIED (v0.8.1–v0.8.3)",
        "Dyck-3 96.7% (20s, Row 2) • MQAR 100% (1-Pole EMA)\n0% Forget (Isolated Leaves) • Inner 4x4 LQR Retired",
        GREEN_TINT,
        GREEN_LINE,
        GREEN_DARK,
        INK,
        lw=1.35,
        fs_t=7.2,
        fs_s=6.6,
    )
    _box(
        ax,
        36.2,
        12.1,
        28.4,
        4.3,
        "GATE 1 — PROPOSED: REAL-TEXT PILOT (Free L4)",
        "4 Real Domains (Code/SciQ/PubMed/WT2) x 2 Sub\nTest vs. Bulk / BTM / LoRA / RAG on Cross-Domain + Edit",
        BLUE_TINT,
        BLUE_LINE,
        BLUE_DEEP,
        INK,
        lw=1.35,
        fs_t=7.2,
        fs_s=6.6,
    )
    _box(
        ax,
        68.0,
        12.1,
        26.6,
        4.3,
        "GATE 2 — FUTURE: 1B-TOKEN SCALE (Compute Grant)",
        "1B Tokens Split Into 4–8 Orthogonal Domains\nHead-to-Head vs. Monolithic 1B at Equal GPU-Hrs",
        RES_BG,
        RES_LINE,
        RES_TEXT,
        INK,
        lw=1.25,
        fs_t=7.2,
        fs_s=6.6,
    )

    _arrow(ax, 33.1, 14.25, 35.9, 14.25, GREEN_DARK, lw=1.6)
    _arrow(ax, 64.9, 14.25, 67.7, 14.25, BLUE_DEEP, lw=1.6)

    # Bottom Summary Key
    ax.add_patch(
        FancyBboxPatch(
            (2.2, 1.4),
            95.6,
            7.2,
            boxstyle="round,pad=0.16,rounding_size=0.6",
            facecolor="#F8FAFC",
            edgecolor=BORDER,
            linewidth=1.0,
        )
    )
    ax.text(
        3.6,
        7.2,
        "MOTIVATION FOR STAGED MODULAR ARCHITECTURE (FUTURE RESEARCH DIRECTION — NOT YET VALIDATED AT LM SCALE):",
        fontsize=8.1,
        fontweight="bold",
        color=INK,
        family="DejaVu Sans",
    )
    ax.text(
        3.6,
        4.8,
        "1. Add a new customer/domain in hours on 1 GPU with EXACT 0.00% forgetting on isolated leaves — avoiding full historical corpus replay.",
        fontsize=7.7,
        color=INK,
        family="DejaVu Sans",
    )
    ax.text(
        3.6,
        2.7,
        "2. Close the open loop externally via deterministic verification (Orthog-PhysGuard) + Path-A Fisher-Rao filtering — deployable today on frozen LLMs.",
        fontsize=7.7,
        color=INK,
        family="DejaVu Sans",
    )

    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def main() -> int:
    fig6_targets = [
        ROOT / "paper" / "fig6_closed_loop_and_research_map.pdf",
        ROOT / "docs" / "assets" / "fig6_closed_loop_and_research_map.png",
    ]
    fig7_targets = [
        ROOT / "paper" / "fig7_staged_learning_roadmap.pdf",
        ROOT / "docs" / "assets" / "fig7_staged_learning_roadmap.png",
    ]
    local_src = ROOT / "docs_local" / "source"
    if local_src.exists():
        fig6_targets.append(local_src / "fig6_closed_loop_and_research_map.pdf")
        fig7_targets.append(local_src / "fig7_staged_learning_roadmap.pdf")

    build_fig6(fig6_targets)
    build_fig7(fig7_targets)
    print("Generated vector PDFs & PNGs for fig6 & fig7:")
    for p in fig6_targets + fig7_targets:
        print(f"  - {p.relative_to(ROOT)} ({p.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
