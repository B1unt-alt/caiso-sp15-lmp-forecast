#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""2026-12-06：实际 / 提交（早-1晚-2）/ 新主 / 旧主 / pred_1206，含事后最优“仅晚-2”。

图例放在坐标区上方，不遮挡晚峰。
"""
import csv
import glob
import sys
from pathlib import Path

import numpy as np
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


def load_pred(path: str, col: str) -> pd.Series:
    df = pd.read_csv(OUT / path, encoding="utf-8-sig")
    df["hour_ending"] = df["hour_ending"].astype(int)
    return df.set_index("hour_ending").sort_index()[col]


def load_submission() -> pd.Series:
    f = glob.glob(str(OUT / "*2026_12_06*结果提交.csv"))[0]
    rows = list(csv.reader(open(f, encoding="utf-8-sig", newline="")))
    body = pd.DataFrame(rows[2:26], columns=rows[1][:6])
    body["hour_ending"] = body["OPR_HR"].astype(int)
    body["pred"] = body["pred_da_price"].astype(float)
    return body.set_index("hour_ending").sort_index()["pred"]


wide = pd.read_csv(ROOT / "data_raw/combined/master_wide_hourly.csv.gz")
wide["operating_day"] = pd.to_datetime(wide["operating_day"])
actual = (wide[wide.operating_day == "2026-12-06"]
          .set_index("hour_ending").sort_index()["da_lmp"])

main = load_pred("候选校准预测_2026-12-06.csv", "pred_cal")
shadow = load_pred("影子校准预测_2026-12-06.csv", "pred_cal")
pred = load_pred("pred_1206(1).csv", "forecast")
sub = load_submission()
main_eve2 = main.copy()
main_eve2.loc[17:24] -= 2.0

series = {
    "实际": actual,
    "提交（早−1 晚−2）": sub,
    "新主原版": main,
    "旧主（影子+校准）": shadow,
    "pred_1206(1)": pred,
    "新主+仅晚−2（事后最优）": main_eve2,
}
styles = {
    "实际": dict(color="#111111", lw=2.7, marker="o", ms=4.6, zorder=7),
    "提交（早−1 晚−2）": dict(color="#C44E52", lw=2.3, marker="s", ms=3.8, zorder=6),
    "新主原版": dict(color="#DD8452", lw=1.6, marker="o", ms=3.2, zorder=4),
    "旧主（影子+校准）": dict(color="#4C72B0", lw=1.6, ls="--", marker="D", ms=3.0, zorder=4),
    "pred_1206(1)": dict(color="#55A868", lw=1.7, marker="^", ms=3.5, zorder=3),
    "新主+仅晚−2（事后最优）": dict(color="#7F7F7F", lw=1.2, ls=":", marker=None, zorder=2),
}

fig, ax = plt.subplots(figsize=(10.8, 5.8))
fig.subplots_adjust(left=0.08, right=0.98, top=0.80, bottom=0.14)

ax.axvspan(8.5, 16.5, color="#FFF3E0", zorder=0)
ax.text(12.5, 0.965, "午间 HE9–16", transform=ax.get_xaxis_transform(),
        ha="center", va="top", fontsize=9.5, color="#B26A00")

for name, s in series.items():
    if name == "实际":
        label = name
    else:
        a = actual.loc[s.index]
        rmse = float(np.sqrt(((s - a) ** 2).mean()))
        label = f"{name}  RMSE {rmse:.2f}"
    ax.plot(s.index, s.values, label=label, **styles[name])

ax.annotate("早间实际 42.5 vs 提交 36.6（−5.9）", xy=(4, 42.1),
            xytext=(2.2, 51.0), fontsize=8.3, color="#B71C1C",
            arrowprops=dict(arrowstyle="->", color="#B71C1C", lw=0.8))
ax.annotate("晚峰实际 43.7 vs 提交 44.2（+0.5）", xy=(21, 43.4),
            xytext=(16.8, 51.0), fontsize=8.3, color="#1B5E20",
            arrowprops=dict(arrowstyle="->", color="#1B5E20", lw=0.8))

ax.set_xlim(0.5, 24.5)
ax.set_ylim(-8, 53)
ax.set_xticks(range(1, 25))
ax.set_xlabel("时段（hour ending，PT）")
ax.set_ylabel("DA LMP（USD/MWh）")
ax.set_title("2026-12-06 SP15 日前电价：实际 vs 各版本（赛后复盘）", fontsize=13, pad=34)
ax.grid(axis="y", color="#E5E5E5", lw=0.7, zorder=0)

ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=3,
          frameon=False, fontsize=8.0, handlelength=2.2, columnspacing=1.2)

for ext in ("png", "pdf", "svg"):
    fig.savefig(OUT / f"fig_1206_final_compare.{ext}", dpi=220, bbox_inches="tight")

print("written", OUT / "fig_1206_final_compare.png")
for name, s in series.items():
    if name != "实际":
        a = actual.loc[s.index]
        e = s - a
        print(f"{name}: mean={s.mean():.2f} RMSE={np.sqrt((e**2).mean()):.4f} "
              f"bias={e.mean():+.4f} max={e.abs().max():.2f}")