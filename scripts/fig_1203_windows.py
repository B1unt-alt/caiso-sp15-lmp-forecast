#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Plot 2026-12-03 forecasts: current window vs three long windows."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "outputs" / "catboost_rolling" / "训练窗口对比_2026-12-03.csv"
OUT = ROOT / "outputs" / "feature_analysis"
STEM = OUT / "fig_1203_windows"

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "svg.fonttype": "none", "pdf.fonttype": 42,
    "font.size": 8.5, "axes.labelsize": 9.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.right": False, "axes.spines.top": False,
    "axes.linewidth": 0.8, "legend.frameon": False,
})

LABELS = {
    "current_2026-09-01": ("Current window (2026-09-01)", "#4C72B0", "-", 1.6),
    "year_2025-12-01": ("1-year window (2025-12-01)", "#DD8452", "--", 1.2),
    "year_2025-12-03": ("1-year window (2025-12-03)", "#55A868", "-.", 1.2),
    "all_2024-01-01": ("All history (2024-01-01)", "#8172B3", ":", 1.4),
}


def main() -> int:
    d = pd.read_csv(SRC, encoding="utf-8-sig")
    d = d[d.variant.isin(LABELS)].copy()
    piv = d.pivot(index="hour_ending", columns="variant", values="pred_cal").sort_index()

    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.88, bottom=0.17)

    # block shading (morning / midday / evening)
    ax.axvspan(0.5, 8.5, color="#F2F2F2", zorder=0)
    ax.axvspan(16.5, 24.5, color="#F2F2F2", zorder=0)
    ax.axvline(8.5, color="#BBBBBB", lw=0.6, ls=(0, (2, 3)), zorder=1)
    ax.axvline(16.5, color="#BBBBBB", lw=0.6, ls=(0, (2, 3)), zorder=1)
    ax.text(4.5, 0.985, "morning", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=7.5, color="#777777")
    ax.text(12.5, 0.985, "midday", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=7.5, color="#777777")
    ax.text(20.5, 0.985, "evening", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=7.5, color="#777777")

    for v, (lab, col, ls, lw) in LABELS.items():
        s = piv[v]
        mean = float(s.mean())
        ax.plot(s.index, s.values, color=col, ls=ls, lw=lw, marker="o", ms=2.8,
                label=f"{lab}  (mean {mean:.2f})", zorder=3)

    ax.set_xlim(0.5, 24.5)
    ax.set_xticks(range(1, 25, 2))
    ax.set_xlabel("Hour ending (PT)")
    ax.set_ylabel("DA LMP forecast (USD/MWh)")
    ax.set_title("SP15 DA LMP forecast for 2026-12-03\nby training window", fontsize=10)
    ax.grid(axis="y", color="#E6E6E6", lw=0.6, zorder=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2,
              handlelength=2.4, columnspacing=1.6)

    STEM.parent.mkdir(parents=True, exist_ok=True)
    for ext, kw in (("png", {"dpi": 600}), ("pdf", {}), ("svg", {})):
        fig.savefig(f"{STEM}.{ext}", bbox_inches="tight", **kw)
    print(f"written {STEM}.png/.pdf/.svg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
