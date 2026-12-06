#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""2026-12-05：新主模型（候选+校准）日前电价预测。"""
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

p = pd.read_csv(OUT / "候选校准预测_2026-12-05.csv", encoding="utf-8-sig") \
    .set_index("hour_ending").sort_index()

fig, ax = plt.subplots(figsize=(10, 5.2))
fig.subplots_adjust(left=0.08, right=0.98, top=0.9, bottom=0.13)
ax.axvspan(8.5, 16.5, color="#FFF3E0", zorder=0)
ax.text(12.5, 0.97, "午间 HE9–16", transform=ax.get_xaxis_transform(),
        ha="center", va="top", fontsize=10, color="#B26A00")

ax.plot(p.index, p["pred"], color="#4C72B0", ls=":", lw=1.4,
        label=f"原版  均值 {p['pred'].mean():.2f}", zorder=3)
ax.plot(p.index, p["pred_cal"], color="#C44E52", lw=2.2, marker="o", ms=4,
        label=f"校准版（提交）  均值 {p['pred_cal'].mean():.2f}", zorder=4)

for lab, s, e in [("早 HE1–8", 1, 8), ("午 HE9–16", 9, 16), ("晚 HE17–24", 17, 24)]:
    v = p.loc[s:e, "pred_cal"].mean()
    ax.hlines(v, s - 0.4, e + 0.4, color="#888888", ls="--", lw=0.8, zorder=2)
    ax.text((s + e) / 2, v + 1.2, f"{lab} 均 {v:.2f}", ha="center",
            fontsize=8.5, color="#555555")

ax.annotate(f"HE15 {p.loc[15,'pred_cal']:+.2f}", xy=(15, p.loc[15, "pred_cal"]),
            xytext=(12.3, 9), fontsize=9, color="#C44E52",
            arrowprops=dict(arrowstyle="->", color="#C44E52", lw=0.8))
ax.annotate(f"HE16 {p.loc[16,'pred_cal']:.2f}", xy=(16, p.loc[16, "pred_cal"]),
            xytext=(16.8, 26), fontsize=9, color="#C44E52",
            arrowprops=dict(arrowstyle="->", color="#C44E52", lw=0.8))

ax.set_xlim(0.5, 24.5)
ax.set_xticks(range(1, 25))
ax.set_xlabel("时段（hour ending，PT）")
ax.set_ylabel("DA LMP（USD/MWh）")
ax.set_title("2026-12-05 SP15 日前电价预测：候选 + HE15–16 校准", fontsize=13)
ax.grid(axis="y", color="#E5E5E5", lw=0.7, zorder=0)
ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=9)

for ext in ("png", "pdf", "svg"):
    fig.savefig(OUT / f"fig_1205_forecast.{ext}", dpi=200, bbox_inches="tight")
print("written", OUT / "fig_1205_forecast.png")
