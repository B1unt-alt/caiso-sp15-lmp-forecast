#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""2026-12-04：pred_1204(3) vs 新/旧主模型（pred_1204(1) 作旧版参考）。"""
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

v3 = pd.read_csv(OUT / "pred_1204(3).csv", encoding="utf-8-sig").set_index("hour_ending")
v1 = pd.read_csv(OUT / "pred_1204(1).csv", encoding="utf-8-sig").set_index("hour_ending")
main = pd.read_csv(OUT / "候选校准预测_2026-12-04.csv", encoding="utf-8-sig").set_index("hour_ending")
old = pd.read_csv(OUT / "影子校准预测_2026-12-04.csv", encoding="utf-8-sig").set_index("hour_ending")

fig, ax = plt.subplots(figsize=(10, 5.2))
fig.subplots_adjust(left=0.08, right=0.98, top=0.9, bottom=0.13)
ax.axvspan(8.5, 16.5, color="#FFF3E0", zorder=0)
ax.text(12.5, 0.97, "午间 HE9–16", transform=ax.get_xaxis_transform(),
        ha="center", va="top", fontsize=10, color="#B26A00")

# 旧版作灰色参考
ax.plot(v1.index, v1.forecast, color="#AAAAAA", ls=":", lw=1.2,
        label=f"pred_1204(1) 旧版  均值 {v1.forecast.mean():.2f}", zorder=2)
ax.plot(v3.index, v3.forecast, color="#55A868", lw=2.2, marker="s", ms=4,
        label=f"pred_1204(3)  均值 {v3.forecast.mean():.2f}", zorder=4)
ax.plot(main.index, main.pred_cal, color="#C44E52", lw=2.0, marker="o", ms=4,
        label=f"新主模型（候选+校准）  均值 {main.pred_cal.mean():.2f}", zorder=3)
ax.plot(old.index, old.pred_cal, color="#4C72B0", ls="--", lw=1.4, marker="o", ms=4,
        label=f"旧主模型（影子+校准）  均值 {old.pred_cal.mean():.2f}", zorder=3)

d = v3.forecast - main.pred_cal
he = d.abs().idxmax()
ax.annotate(f"v3 − 新主 最大差 {d.loc[he]:+.1f}（HE{he}）",
            xy=(he, v3.forecast.loc[he]), xytext=(he - 3.5, v3.forecast.loc[he] + 2.5),
            fontsize=9, color="#333333",
            arrowprops=dict(arrowstyle="->", color="#666666", lw=0.8))

ax.set_xlim(0.5, 24.5)
ax.set_xticks(range(1, 25))
ax.set_xlabel("时段（hour ending，PT）")
ax.set_ylabel("DA LMP（USD/MWh）")
ax.set_title("2026-12-04 SP15 日前电价预测：pred_1204(3) vs 我们的模型", fontsize=13)
ax.grid(axis="y", color="#E5E5E5", lw=0.7, zorder=0)
ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=9)

for ext in ("png", "pdf", "svg"):
    fig.savefig(OUT / f"fig_1204_pred3_vs_ours.{ext}", dpi=200, bbox_inches="tight")
print("written", OUT / "fig_1204_pred3_vs_ours.png")
print("max diff HE%d %.2f" % (he, d.loc[he]))
