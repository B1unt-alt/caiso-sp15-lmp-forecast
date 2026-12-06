#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""2026-12-05：实际 / 提交版 / pred_1205 / 新主 / 旧主 同图对比。

图例放在坐标区上方，避免遮挡晚峰 HE17–24。
"""
import csv
import glob
import sys
from pathlib import Path

try:  # Windows 控制台默认 GBK，避免打印“−”等字符时报错
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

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


def load_pred(path: str, col: str) -> pd.Series:
    df = pd.read_csv(OUT / path, encoding="utf-8-sig")
    df["hour_ending"] = df["hour_ending"].astype(int)
    return df.set_index("hour_ending").sort_index()[col]


def load_submission() -> pd.Series:
    f = glob.glob(str(OUT / "*2026_12_05*结果提交.csv"))[0]
    with open(f, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.reader(fh))
    hdr = rows[1]
    body = pd.DataFrame(rows[2:26], columns=hdr[:6])
    body["hour_ending"] = body["OPR_HR"].astype(int)
    body["pred"] = body["pred_da_price"].astype(float)
    return body.set_index("hour_ending").sort_index()["pred"]


wide = pd.read_csv(ROOT / "data_raw/combined/master_wide_hourly.csv.gz")
wide["operating_day"] = pd.to_datetime(wide["operating_day"])
actual = (wide[wide.operating_day == "2026-12-05"]
          .set_index("hour_ending").sort_index()["da_lmp"])

series = {
    "实际": actual,
    "提交（五五融合 晚间−1）": load_submission(),
    "pred_1205": load_pred("pred_1205.csv", "forecast"),
    "新主（候选+校准）": load_pred("主模型_候选校准_2026-12-05.csv", "forecast_main"),
    "旧主（影子+校准）": load_pred("影子校准预测_2026-12-05.csv", "pred_cal"),
}
styles = {
    "实际": dict(color="#111111", lw=2.6, marker="o", ms=4.6, zorder=6),
    "提交（五五融合 晚间−1）": dict(color="#C44E52", lw=2.2, marker="s", ms=3.8, zorder=5),
    "pred_1205": dict(color="#55A868", lw=1.7, marker="^", ms=3.8, zorder=4),
    "新主（候选+校准）": dict(color="#DD8452", lw=1.7, marker="o", ms=3.4, zorder=3),
    "旧主（影子+校准）": dict(color="#4C72B0", lw=1.7, ls="--", marker="D", ms=3.2, zorder=3),
}

fig, ax = plt.subplots(figsize=(10.6, 5.6))
fig.subplots_adjust(left=0.08, right=0.98, top=0.82, bottom=0.14)

ax.axvspan(8.5, 16.5, color="#FFF3E0", zorder=0)
ax.text(12.5, 0.965, "午间 HE9–16", transform=ax.get_xaxis_transform(),
        ha="center", va="top", fontsize=9.5, color="#B26A00")

for name, s in series.items():
    if name == "实际":
        label = name
    else:
        rmse = float(np.sqrt(((s - actual.loc[s.index]) ** 2).mean()))
        label = f"{name}  RMSE {rmse:.2f}"
    kw = dict(styles[name])
    ax.plot(s.index, s.values, label=label, **kw)

ax.set_xlim(0.5, 24.5)
ax.set_xticks(range(1, 25))
ax.set_xlabel("时段（hour ending，PT）")
ax.set_ylabel("DA LMP（USD/MWh）")
ax.set_title("2026-12-05 SP15 日前电价：实际 vs 各版本", fontsize=13, pad=34)
ax.grid(axis="y", color="#E5E5E5", lw=0.7, zorder=0)

# 图例放在坐标区上方，不进入数据区（尤其不碰晚峰 HE17–24）
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=3,
          frameon=False, fontsize=8.8, handlelength=2.4, columnspacing=1.6)

for ext in ("png", "pdf", "svg"):
    fig.savefig(OUT / f"fig_1205_final_compare.{ext}", dpi=220, bbox_inches="tight")

print("written", OUT / "fig_1205_final_compare.png")
for name, s in series.items():
    if name == "实际":
        print(name, "mean", round(s.mean(), 2), "min", round(s.min(), 2), "max", round(s.max(), 2))
    else:
        a = actual.loc[s.index]
        print(name, "mean", round(s.mean(), 2),
              "RMSE", round(float(np.sqrt(((s - a) ** 2).mean())), 3))
