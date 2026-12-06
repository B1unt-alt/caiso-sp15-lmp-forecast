#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""2026-12-03：实际 vs 原版 / 五五融合 / pred_1203。"""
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
a = w[w.operating_day == "2026-12-03"][["hour_ending", "da_lmp"]] \
    .rename(columns={"da_lmp": "actual"}).set_index("hour_ending")

series = {
    "原版 (38.29)": pd.read_csv(OUT / "影子校准预测_2026-12-03.csv")
        .set_index("hour_ending").pred_cal,
    "五五融合 (38.84)": pd.read_csv(OUT / "五五融合_现行+一年窗2025-12-01_2026-12-03.csv")
        .set_index("hour_ending").forecast,
    "pred_1203 (40.07)": pd.read_csv(OUT / "pred_1203.csv")
        .set_index("hour_ending").forecast,
}

fig, ax = plt.subplots(figsize=(10, 5.2))
fig.subplots_adjust(left=0.08, right=0.98, top=0.9, bottom=0.13)

ax.axvspan(8.5, 16.5, color="#FFF3E0", zorder=0)
ax.text(12.5, 0.97, "午间 HE9–16", transform=ax.get_xaxis_transform(),
        ha="center", va="top", fontsize=10, color="#B26A00")

ax.plot(a.index, a.actual, color="black", lw=2.6, marker="o", ms=5, label="实际", zorder=5)

colors = {"原版 (38.29)": "#4C72B0", "五五融合 (38.84)": "#DD8452",
          "pred_1203 (40.07)": "#55A868"}
styles = {"原版 (38.29)": "-", "五五融合 (38.84)": "-", "pred_1203 (40.07)": "--"}
for name, s in series.items():
    m = a.join(s.rename("p"))
    rmse = float(np.sqrt(((m.p - m.actual) ** 2).mean()))
    ax.plot(m.index, m.p, color=colors[name], ls=styles[name], lw=1.8,
            marker="s" if "pred" in name else "o", ms=4,
            label=f"{name}  RMSE {rmse:.2f}", zorder=3)

ax.set_xlim(0.5, 24.5)
ax.set_xticks(range(1, 25))
ax.set_xlabel("时段（hour ending，PT）")
ax.set_ylabel("DA LMP（USD/MWh）")
ax.set_title("2026-12-03 SP15 日前电价：预测 vs 实际", fontsize=13)
ax.grid(axis="y", color="#E5E5E5", lw=0.7, zorder=0)
ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=9)

fig.savefig(OUT / "fig_1203_actual_vs_preds.png", dpi=200, bbox_inches="tight")
print("written", OUT / "fig_1203_actual_vs_preds.png")
