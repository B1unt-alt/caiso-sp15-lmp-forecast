#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""2026-12-04：实际 vs 提交（新主）/ 旧主 / pred_1204(3) / pred_1204(1)。"""
from pathlib import Path

import numpy as np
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

w = pd.read_csv(ROOT / "data_raw" / "combined" / "master_wide_hourly.csv.gz",
                usecols=["operating_day", "hour_ending", "da_lmp"])
a = w[w.operating_day == "2026-12-04"].set_index("hour_ending").da_lmp.sort_index()

main = pd.read_csv(OUT / "候选校准预测_2026-12-04.csv", encoding="utf-8-sig") \
    .set_index("hour_ending").pred_cal
old = pd.read_csv(OUT / "影子校准预测_2026-12-04.csv", encoding="utf-8-sig") \
    .set_index("hour_ending").pred_cal
v3 = pd.read_csv(OUT / "pred_1204(3).csv", encoding="utf-8-sig") \
    .set_index("hour_ending").forecast
v1 = pd.read_csv(OUT / "pred_1204(1).csv", encoding="utf-8-sig") \
    .set_index("hour_ending").forecast

series = {
    "实际": (a, "black", "-", None, 2.8, 5),
    "新主（提交）": (main, "#C44E52", "-", "o", 1.8, 3),
    "旧主": (old, "#4C72B0", "--", "o", 1.2, 3),
    "pred_1204(3)": (v3, "#55A868", "-", "s", 1.5, 3),
    "pred_1204(1)": (v1, "#999999", ":", "s", 1.2, 3),
}

fig, ax = plt.subplots(figsize=(10, 5.2))
fig.subplots_adjust(left=0.08, right=0.98, top=0.9, bottom=0.13)
ax.axvspan(8.5, 16.5, color="#FFF3E0", zorder=0)
ax.text(12.5, 0.97, "午间 HE9–16", transform=ax.get_xaxis_transform(),
        ha="center", va="top", fontsize=10, color="#B26A00")

for name, (s, c, ls, mk, lw, z) in series.items():
    s = s.reindex(a.index)
    if name == "实际":
        label = f"实际  均值 {s.mean():.2f}"
    else:
        rmse = float(np.sqrt(((s - a) ** 2).mean()))
        label = f"{name}  RMSE {rmse:.2f}"
    ax.plot(a.index, s.values, color=c, ls=ls, lw=lw, marker=mk, ms=3,
            label=label, zorder=z)

# 早/晚偏差提示
ax.annotate("早间整体高 +4.2", xy=(4, 39.5), xytext=(2.2, 55),
            fontsize=9, color="#444444",
            arrowprops=dict(arrowstyle="->", color="#888888", lw=0.8))
ax.annotate("晚峰整体高 +6.2", xy=(21, 46.5), xytext=(18.0, 55),
            fontsize=9, color="#444444",
            arrowprops=dict(arrowstyle="->", color="#888888", lw=0.8))
ax.annotate("午间 8.20 vs 实际 8.65", xy=(12.5, 8.2), xytext=(9.0, 22),
            fontsize=9, color="#B26A00",
            arrowprops=dict(arrowstyle="->", color="#B26A00", lw=0.8))

ax.set_xlim(0.5, 24.5)
ax.set_xticks(range(1, 25))
ax.set_xlabel("时段（hour ending，PT）")
ax.set_ylabel("DA LMP（USD/MWh）")
ax.set_title("2026-12-04 SP15 日前电价：实际 vs 各版本预测", fontsize=13)
ax.grid(axis="y", color="#E5E5E5", lw=0.7, zorder=0)
ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=8.5)

for ext in ("png", "pdf", "svg"):
    fig.savefig(OUT / f"fig_1204_actual_vs_preds.{ext}", dpi=200, bbox_inches="tight")
print("written", OUT / "fig_1204_actual_vs_preds.png")
