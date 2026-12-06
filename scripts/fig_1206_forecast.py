#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""2026-12-06（周日）：新主校准 / 新主原版 / 旧主校准，附 12-05 实际参考。

图例放在坐标区上方，不遮挡晚峰。
"""
import sys
from pathlib import Path

import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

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


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(OUT / path, encoding="utf-8-sig")
    df["hour_ending"] = df["hour_ending"].astype(int)
    return df.set_index("hour_ending").sort_index()


main = load("候选校准预测_2026-12-06.csv")
shadow = load("影子校准预测_2026-12-06.csv")
pred = pd.read_csv(OUT / "pred_1206(1).csv", encoding="utf-8-sig")
pred["hour_ending"] = pred["hour_ending"].astype(int)
pred = pred.set_index("hour_ending").sort_index()["forecast"]

wide = pd.read_csv(ROOT / "data_raw/combined/master_wide_hourly.csv.gz")
wide["operating_day"] = pd.to_datetime(wide["operating_day"])
d5 = wide[wide.operating_day == "2026-12-05"].set_index("hour_ending").sort_index()["da_lmp"]

fig, ax = plt.subplots(figsize=(10.6, 5.6))
fig.subplots_adjust(left=0.08, right=0.98, top=0.82, bottom=0.14)

ax.axvspan(8.5, 16.5, color="#FFF3E0", zorder=0)
ax.text(12.5, 0.965, "午间 HE9–16", transform=ax.get_xaxis_transform(),
        ha="center", va="top", fontsize=9.5, color="#B26A00")

ax.plot(main.index, main.pred_cal, color="#C44E52", lw=2.3, marker="o", ms=4.2,
        label=f"新主（校准）  均值 {main.pred_cal.mean():.2f}", zorder=5)
ax.plot(main.index, main.pred, color="#DD8452", lw=1.4, ls=":", marker="o", ms=2.8,
        label=f"新主原版  均值 {main.pred.mean():.2f}", zorder=4)
ax.plot(shadow.index, shadow.pred_cal, color="#4C72B0", lw=1.7, ls="--", marker="D", ms=3.0,
        label=f"旧主（校准）  均值 {shadow.pred_cal.mean():.2f}", zorder=3)
ax.plot(pred.index, pred.values, color="#55A868", lw=1.8, marker="^", ms=3.6,
        label=f"pred_1206(1)  均值 {pred.mean():.2f}", zorder=4)
ax.plot(d5.index, d5.values, color="#8A8A8A", lw=1.4, ls="-", alpha=0.75,
        label=f"12-05 实际（参考）  均值 {d5.mean():.2f}", zorder=2)

# 标注 HE15/16 校准与谷底
ax.annotate("HE15 3.23 → 2.15", xy=(15, 2.15), xytext=(10.0, 14.0), fontsize=8.5,
            color="#333333", arrowprops=dict(arrowstyle="->", color="#888888", lw=0.8))
ax.annotate("HE16 23.28 → 22.88", xy=(16, 22.88), xytext=(17.0, 30.5), fontsize=8.5,
            color="#333333", arrowprops=dict(arrowstyle="->", color="#888888", lw=0.8))
ax.annotate("晚峰均值 46.2", xy=(21, 46.68), xytext=(18.6, 36.0), fontsize=8.5,
            color="#333333", arrowprops=dict(arrowstyle="->", color="#888888", lw=0.8))
ax.annotate("HE8：26.7 vs pred 37.2", xy=(8, 37.2), xytext=(9.4, 31.0), fontsize=8.0,
            color="#2E7D32", arrowprops=dict(arrowstyle="->", color="#66BB6A", lw=0.8))

ax.set_xlim(0.5, 24.5)
ax.set_xticks(range(1, 25))
ax.set_xlabel("时段（hour ending，PT）")
ax.set_ylabel("DA LMP（USD/MWh）")
ax.set_title("2026-12-06 SP15 日前电价预测（周日）", fontsize=13, pad=34)
ax.grid(axis="y", color="#E5E5E5", lw=0.7, zorder=0)

# 图例在坐标区上方，避免遮挡数据（尤其晚峰 HE17–24）
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=3,
          frameon=False, fontsize=8.2, handlelength=2.2, columnspacing=1.3)

for ext in ("png", "pdf", "svg"):
    fig.savefig(OUT / f"fig_1206_forecast.{ext}", dpi=220, bbox_inches="tight")

print("written", OUT / "fig_1206_forecast.png")
print("main mean", round(main.pred_cal.mean(), 3),
      "early", round(main.pred_cal.loc[1:8].mean(), 2),
      "mid", round(main.pred_cal.loc[9:16].mean(), 2),
      "eve", round(main.pred_cal.loc[17:24].mean(), 2))
print("shadow mean", round(shadow.pred_cal.mean(), 3),
      "pred_1206 mean", round(pred.mean(), 3),
      "12-05 actual mean", round(d5.mean(), 3))
