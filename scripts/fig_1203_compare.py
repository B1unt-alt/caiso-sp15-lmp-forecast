#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Compare 2026-12-03 forecasts: ours (shadow+cal) vs pred_1203."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "feature_analysis"
OURS = ROOT / "outputs" / "catboost_rolling" / "影子校准预测_2026-12-03.csv"
OTHER = ROOT / "outputs" / "catboost_rolling" / "pred_1203.csv"
STEM = OUT / "fig_1203_compare"

BLUE, ORANGE = "#4C72B0", "#DD8452"
GREY = "#8C8C8C"

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "svg.fonttype": "none", "pdf.fonttype": 42,
    "font.size": 8, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.right": False, "axes.spines.top": False,
    "axes.linewidth": 0.8, "legend.frameon": False,
})


def panel(ax, letter):
    ax.text(-0.02, 1.015, letter, transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="bottom", ha="left", clip_on=False)


def main() -> int:
    a = pd.read_csv(OURS, encoding="utf-8-sig")[["hour_ending", "pred_cal"]]
    a = a.rename(columns={"pred_cal": "ours"})
    b = pd.read_csv(OTHER, encoding="utf-8-sig")[["hour_ending", "forecast"]]
    b = b.rename(columns={"forecast": "pred1203"})
    d = a.merge(b, on="hour_ending").sort_values("hour_ending").reset_index(drop=True)
    d["diff"] = d.ours - d.pred1203
    d["blk"] = pd.cut(d.hour_ending, [0, 8, 16, 24],
                      labels=["HE1-8", "HE9-16", "HE17-24"])
    r = float(np.corrcoef(d.ours, d.pred1203)[0, 1])

    fig = plt.figure(figsize=(7.00, 2.78))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.65, 1.0], wspace=0.28,
                          left=0.075, right=0.985, top=0.88, bottom=0.24)
    ax, bx = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    # (a) hourly curves
    ax.plot(d.hour_ending, d.ours, color=BLUE, lw=1.3, ls="-", marker="o",
            ms=3.2, label="Ours (shadow+cal)")
    ax.plot(d.hour_ending, d.pred1203, color=ORANGE, lw=1.2, ls="--",
            marker="s", ms=3.0, label="pred_1203")
    ax.set_xlim(0.5, 24.5)
    ax.set_xticks([1, 4, 8, 12, 16, 20, 24])
    ax.set_xlabel("Hour ending")
    ax.set_ylabel("DA LMP (USD/MWh)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2,
              handlelength=2.0, columnspacing=1.2)
    ax.text(0.02, 0.05,
            f"daily mean  {d.ours.mean():.2f}  vs  {d.pred1203.mean():.2f}\n"
            f"r = {r:.3f}   max |diff| = {d['diff'].abs().max():.2f}",
            transform=ax.transAxes, fontsize=8, va="bottom", ha="left",
            color="#333333")
    panel(ax, "a")

    # (b) block means
    blk = d.groupby("blk", observed=True)[["ours", "pred1203"]].mean()
    x = np.arange(len(blk))
    w = 0.34
    bars1 = bx.bar(x - w / 2, blk.ours, w, color=BLUE, edgecolor="#4d4d4d",
                   linewidth=0.5, label="Ours")
    bars2 = bx.bar(x + w / 2, blk.pred1203, w, color=ORANGE, edgecolor="#4d4d4d",
                   linewidth=0.5, hatch="///", label="pred_1203")
    for bars in (bars1, bars2):
        for bar in bars:
            bx.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
                    f"{bar.get_height():.1f}", ha="center", va="bottom",
                    fontsize=8)
    for i, (_, row) in enumerate(blk.iterrows()):
        delta = row.ours - row.pred1203
        bx.text(i, max(row.ours, row.pred1203) + 4.2, f"{delta:+.1f}",
                ha="center", va="bottom", fontsize=8, color="#333333")
    bx.set_xticks(x)
    bx.set_xticklabels(blk.index, fontsize=8)
    bx.set_ylim(0, 58)
    bx.set_ylabel("Mean DA LMP (USD/MWh)")
    bx.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2,
              handlelength=1.8, columnspacing=1.2, fontsize=8)
    panel(bx, "b")

    plt.rcParams["savefig.pad_inches"] = 0.02
    fig.savefig(STEM.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(STEM.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(STEM.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(STEM.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    print("written", STEM)
    print(d.groupby("blk", observed=True)[["ours", "pred1203", "diff"]].mean().round(2))
    print("means", round(d.ours.mean(), 3), round(d.pred1203.mean(), 3),
          "r", round(r, 3), "maxdiff", round(d["diff"].abs().max(), 2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
