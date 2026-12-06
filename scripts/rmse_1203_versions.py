#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""2026-12-03 各版本预测的 RMSE 汇总。"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "catboost_rolling"

w = pd.read_csv(ROOT / "data_raw" / "combined" / "master_wide_hourly.csv.gz",
                usecols=["operating_day", "hour_ending", "da_lmp"])
a = w[w.operating_day == "2026-12-03"][["hour_ending", "da_lmp"]] \
    .rename(columns={"da_lmp": "actual"}).set_index("hour_ending")

win = pd.read_csv(OUT / "训练窗口对比_2026-12-03.csv")

cands = {}
cands["午间+4_39.63"] = pd.read_csv(OUT / "影子校准预测_2026-12-03_午间+4.csv") \
    .set_index("hour_ending").forecast
cands["一年窗平均_39.66"] = pd.read_csv(OUT / "影子_一年窗口平均_2026-12-03.csv") \
    .set_index("hour_ending").forecast
for v, lab in (("all_2024-01-01", "全历史_39.68"),
               ("year_2025-12-03", "一年窗2025-12-03_39.92"),
               ("year_2025-12-01", "一年窗2025-12-01_39.39"),
               ("current_2026-09-01", "原版_38.29")):
    cands[lab] = win[win.variant == v].set_index("hour_ending").pred_cal
cands["五五融合_提交_38.84"] = pd.read_csv(
    OUT / "五五融合_现行+一年窗2025-12-01_2026-12-03.csv").set_index("hour_ending").forecast
cands["pred_1203_40.06"] = pd.read_csv(OUT / "pred_1203.csv").set_index("hour_ending").forecast

rows = []
for k, p in cands.items():
    m = a.join(p.rename("pred"))
    e = m.pred - m.actual
    rows.append({"version": k, "mean_pred": round(float(m.pred.mean()), 3),
                 "rmse": round(float(np.sqrt((e ** 2).mean())), 4),
                 "mae": round(float(e.abs().mean()), 4),
                 "bias": round(float(e.mean()), 4),
                 "maxabs": round(float(e.abs().max()), 3),
                 "worst_he": int(e.abs().idxmax())})
r = pd.DataFrame(rows).sort_values("rmse")
r.to_csv(OUT / "rmse_2026-12-03_versions.csv", index=False, encoding="utf-8-sig")
print(r.to_string(index=False))

# block bias
for lab, s, e in (("morning", 1, 8), ("midday", 9, 16), ("evening", 17, 24)):
    sub = a.loc[s:e]
    out = {}
    for k in ("原版_38.29", "五五融合_提交_38.84", "午间+4_39.63",
              "一年窗平均_39.66", "pred_1203_40.06"):
        out[k] = round(float((cands[k].loc[s:e] - sub.actual).mean()), 2)
    print(lab, "actual %.2f" % sub.actual.mean(), out)
