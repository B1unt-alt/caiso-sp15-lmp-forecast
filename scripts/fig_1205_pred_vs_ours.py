#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""2026-12-05：新主 / 旧主 / pred_1205，以及新主+pred 50/50 参考。"""
from pathlib import Path

import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "catboost_rolling"

mpl.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "font.family": "sans-serif",
    "axes.unicode_minus": False,
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.spines.right": False,
    "axes.spines.top": False,
})

new = pd.read_csv(OUT / "候选校准预测_2026-12-05.csv", encoding="utf-8-sig") \
    .set_index("hour_ending").sort_index()
old = pd.read_csv(OUT / "影子校准预测_2026-12-05.csv", encoding="utf-8-sig") \
    .set_index("hour_ending").sort_index()
pred = pd.read_csv(OUT / "pred_1205.csv", encoding="utf-8-sig") \
    .set_index("hour_ending").sort_index()
blend = 0.5 * new.pred_cal + 0.5 * pred.forecast

fig, ax = plt.subplots(figsize=(10, 5.2))
fig.subplots_adjust(left=0.08, right=0.98, top=0.9, bottom=0.13)
ax.axvspan(8.5, 16.5, color="#FFF3E0", zorder=0)
ax.text(12.5, 0.97, "午间 HE9–16", transform=ax.get_xaxis_transform(),
        ha="center", va="top", fontsize=10, color="#B26A00")

ax.plot(new.index, new.pred_cal, color="#C44E52", lw=2.1, marker="o", ms=3.5,
        label=f"新主（候选+校准）  均值 {new.pred_cal.mean():.2f}", zorder=4)
ax.plot(old.index, old.pred_cal, color="#4C72B0", ls="--", lw=1.3, marker="o", ms=3,
        label=f"旧主（影子+校准）  均值 {old.pred_cal.mean():.2f}", zorder=3)
ax.plot(pred.index, pred.forecast, color="#55A868", lw=1.8, marker="s", ms=3.5,
        label=f"pred_1205  均值 {pred.forecast.mean():.2f}", zorder=3)
ax.plot(blend.index, blend.values, color="#777777", ls=":", lw=1.6,
        label=f"新主+pred 50/50 参考  均值 {blend.mean():.2f}", zorder=2)

ax.annotate("HE16：19.33 / 20.76 / 24.62", xy=(16, 24.62),
            xytext=(10.2, 30.5), fontsize=8.5, color="#333333",
            arrowprops=dict(arrowstyle="->", color="#888888", lw=0.8))
ax.annotate("晚峰：45.0 / 44.0 / 47.1", xy=(21, 47.57),
            xytext=(17.0, 34.5), fontsize=8.5, color="#333333",
            arrowprops=dict(arrowstyle="->", color="#888888", lw=0.8))

ax.set_xlim(0.5, 24.5)
ax.set_xticks(range(1, 25))
ax.set_xlabel("时段（hour ending，PT）")
ax.set_ylabel("DA LMP（USD/MWh）")
ax.set_title("2026-12-05 SP15 日前电价预测：新主 / 旧主 / pred_1205", fontsize=13)
ax.grid(axis="y", color="#E5E5E5", lw=0.7, zorder=0)
ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.5)

for ext in ("png", "pdf", "svg"):
    fig.savefig(OUT / f"fig_1205_pred_vs_ours.{ext}", dpi=200, bbox_inches="tight")
print("written", OUT / "fig_1205_pred_vs_ours.png", "blend mean", round(blend.mean(), 2))
