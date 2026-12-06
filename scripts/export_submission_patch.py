#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""导出与 patch_short_2026-10-20_to_2026-11-18_with_dst.csv 同格式的预测值。

格式：两列 timestamp, prediction
  timestamp = 加州本地 interval start，ISO 带偏移（回拨日两个 01:00 用 -07:00/-08:00 区分）
  prediction = CatBoost MAE 校准后的日前电价预测（USD/MWh）

输出：
  patch_catboost_mae_cal_2026-10-20_to_2026-11-18_with_dst.csv   （主文件，两列）
  patch_catboost_mae_raw_2026-10-20_to_2026-11-18_with_dst.csv   （未校准，纯外生）
  patch_catboost_mae_cal_details.csv                              （含实际值/原始/融合，便于核对）
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data_raw" / "panel" / "panel_exogenous_da_2024_2026_processed.csv"
REF = ROOT / "data_raw" / "panel" / "patch_short_2026-10-20_to_2026-11-18_with_dst.csv"
OUT = ROOT / "outputs" / "catboost_rolling"
XGB = ROOT / "outputs" / "xgboost_reference" / "predictions_xgboost_reference.csv"
TARGET = "lmp_dam_usd_mwh"
START, END = "2026-10-20", "2026-11-18"


def main() -> None:
    p = pd.read_csv(PANEL, usecols=["hour_ending", "interval_start_local"])
    t = pd.to_datetime(p["interval_start_local"], utc=True)
    p["utc"] = t
    p["operating_day"] = t.dt.tz_convert("America/Los_Angeles").dt.date
    p = p[(p["operating_day"] >= pd.Timestamp(START).date()) &
          (p["operating_day"] <= pd.Timestamp(END).date())].copy()
    p["timestamp"] = p["interval_start_local"].str.replace(" ", "T", n=1)

    pred = pd.read_csv(OUT / "predictions_calibrated.csv")
    pred["operating_day"] = pd.to_datetime(pred["operating_day"]).dt.date
    xgb = pd.read_csv(XGB)
    xgb["operating_day"] = pd.to_datetime(xgb["operating_day"]).dt.date

    m = p.merge(pred[["operating_day", "hour_ending", TARGET, "pred_mae", "pred_mae_cal"]],
                on=["operating_day", "hour_ending"], how="left", validate="one_to_one")
    m = m.merge(xgb[["operating_day", "hour_ending", "pred_xgb_cal"]],
                on=["operating_day", "hour_ending"], how="left", validate="one_to_one")
    m["fusion"] = 0.5 * m["pred_mae_cal"] + 0.5 * m["pred_xgb_cal"]
    m = m.sort_values("utc").reset_index(drop=True)

    assert len(m) == 721, f"行数 {len(m)} != 721"
    assert m["timestamp"].is_unique, "timestamp 不唯一"
    assert m["pred_mae_cal"].notna().all(), "存在缺失预测"

    ref = pd.read_csv(REF)
    assert set(m["timestamp"]) == set(ref["timestamp"]), "timestamp 与参考文件不一致"

    main = pd.DataFrame({"timestamp": m["timestamp"], "prediction": m["pred_mae_cal"]})
    main["prediction"] = main["prediction"].round(6)
    main.to_csv(OUT / "patch_catboost_mae_cal_2026-10-20_to_2026-11-18_with_dst.csv",
                index=False, encoding="utf-8-sig")

    raw = pd.DataFrame({"timestamp": m["timestamp"], "prediction": m["pred_mae"].round(6)})
    raw.to_csv(OUT / "patch_catboost_mae_raw_2026-10-20_to_2026-11-18_with_dst.csv",
               index=False, encoding="utf-8-sig")

    details = m[["timestamp", "operating_day", "hour_ending", TARGET,
                 "pred_mae", "pred_mae_cal", "pred_xgb_cal", "fusion"]].copy()
    details.to_csv(OUT / "patch_catboost_mae_cal_details.csv", index=False, encoding="utf-8-sig")

    print("主文件行数:", len(main), "| 时间范围:", main.timestamp.iloc[0], "~", main.timestamp.iloc[-1])
    print("与参考文件 timestamp 完全一致:", set(main.timestamp) == set(ref.timestamp))
    print("prediction 均值/最小/最大:",
          round(main.prediction.mean(), 3), round(main.prediction.min(), 3), round(main.prediction.max(), 3))
    print("首 3 行:")
    print(main.head(3).to_string(index=False))


if __name__ == "__main__":
    main()
