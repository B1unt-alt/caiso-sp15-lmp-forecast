#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""2026-12-04：新主模型（候选+校准）vs 旧主模型（影子+校准）。"""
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

main = pd.read_csv(OUT / "候选校准预测_2026-12-04.csv", encoding="utf-8-sig") \
    .set_index("hour_ending")
old = pd.read_csv(OUT / "影子校准预测_2026-12-04.csv", encoding="utf-8-sig") \
    .set_index("hour_ending")

series = {
    "新主模型（候选+校准）": main.pred_cal,
    "旧主模型（影子+校准）": old.pred_cal,
}
colors = {"新主模型（候选+校准）": "#C44E52", "旧主模型（影子+校准）": "#4C72B0"}

fig, ax = plt.subplots(figsize=(10, 5.2))
fig.subplots_adjust(left=0.08, right=0.98, top=0.9, bottom=0.13)

ax.axvspan(8.5, 16.5, color="#FFF3E0", zorder=0)
ax.text(12.5, 0.97, "午间 HE9–16", transform=ax.get_xaxis_transform(),
        ha="center", va="top", fontsize=10, color="#B26A00")

for name, s in series.items():
    ax.plot(s.index, s.values, color=colors[name], lw=2.0, marker="o", ms=4,
            label=f"{name}  均值 {s.mean():.2f}", zorder=3)

# 标注差异最大的小时
diff = (main.pred_cal - old.pred_cal)
for he in diff.abs().nlargest(3).index:
    ax.annotate(f"Δ {diff.loc[he]:+.2f}",
                xy=(he, main.pred_cal.loc[he]),
                xytext=(he, main.pred_cal.loc[he] + 3.2),
                ha="center", fontsize=8, color="#555555",
                arrowprops=dict(arrowstyle="-", color="#999999", lw=0.7))

ax.set_xlim(0.5, 24.5)
ax.set_xticks(range(1, 25))
ax.set_xlabel("时段（hour ending，PT）")
ax.set_ylabel("DA LMP（USD/MWh）")
ax.set_title("2026-12-04 SP15 日前电价预测：新主模型 vs 旧主模型", fontsize=13)
ax.grid(axis="y", color="#E5E5E5", lw=0.7, zorder=0)
ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=9)

for ext in ("png", "pdf", "svg"):
    fig.savefig(OUT / f"fig_1204_main_vs_shadow.{ext}", dpi=200, bbox_inches="tight")
print("written", OUT / "fig_1204_main_vs_shadow.png")
print("最大差异：", {int(k): round(float(v), 2) for k, v in diff.abs().nlargest(3).items()})
