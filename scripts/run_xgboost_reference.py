#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""复现 XGBoost 笔记本的配置，并叠加我们的 7 日残差校准。

参照：scripts/电价XGBoost_逐日滚动分步可视化.ipynb
- 特征：除目标外的全部 13 列，时间列换成 Unix 秒
- 清洗：任意列缺失整行删除
- 参数：笔记本在首测日前三折选出的固定参数
- 滚动：扩展窗口、逐日重训、只测当天

输出 outputs/xgboost_reference/
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_catboost_rolling import TARGET  # noqa: E402

PANEL = ROOT / "data_raw" / "panel" / "panel_exogenous_da_2024_2026_processed.csv"
OUT = ROOT / "outputs" / "xgboost_reference"
TEST_START, TEST_END = "2026-10-20", "2026-11-18"
TZ = "America/Los_Angeles"

PARAMS = dict(
    objective="reg:squarederror", tree_method="hist", eval_metric="rmse",
    random_state=42, n_jobs=4, subsample=0.9, colsample_bytree=0.9,
    max_bin=256, reg_alpha=0.1, max_depth=5, learning_rate=0.06,
    reg_lambda=15.0, min_child_weight=5, n_estimators=44,
)


def main() -> None:
    from xgboost import XGBRegressor

    raw = pd.read_csv(PANEL)
    cols = raw.columns.tolist()
    assert cols[-1] == TARGET, "最后一列必须是电价"
    local = pd.to_datetime(raw["interval_start_local"], utc=True).dt.tz_convert(TZ)
    df = raw.copy()
    df["timestamp_unix_s"] = local.map(lambda t: int(t.timestamp()))
    df["operating_day"] = local.dt.date
    df["local_hour"] = local.dt.hour

    # 笔记本的整行删除口径
    keep = ~df.drop(columns=["interval_start_local"]).isna().any(axis=1)
    dropped = int((~keep).sum())
    df = df[keep].sort_values("timestamp_unix_s").reset_index(drop=True)
    print(f"整行删除 {dropped} 行，保留 {len(df)} 行")

    features = ["timestamp_unix_s" if c == "interval_start_local" else c for c in cols[:-1]]

    days = sorted(d for d in df["operating_day"].unique()
                  if pd.Timestamp(TEST_START).date() <= d <= pd.Timestamp(TEST_END).date())
    frames = []
    for day in days:
        tr = df[df["operating_day"] < day]
        te = df[df["operating_day"] == day]
        model = XGBRegressor(**PARAMS)
        model.fit(tr[features], tr[TARGET], verbose=False)
        part = te[["operating_day", "hour_ending", "local_hour", TARGET, "timestamp_unix_s"]].copy()
        part["pred_xgb"] = model.predict(te[features]).astype(float)
        frames.append(part)
    preds = pd.concat(frames, ignore_index=True)
    preds["day"] = pd.to_datetime(preds["operating_day"])

    # 同一套 7 日残差校准（D-1 及更早，min_lag=1）
    days_sorted = sorted(preds["day"].unique())
    daily_res = preds.groupby("day").apply(
        lambda d: float(np.mean(d[TARGET] - d["pred_xgb"])), include_groups=False
    )
    corr = {}
    for D in days_sorted:
        hist = [daily_res[d] for d in days_sorted if d < D][-7:]
        corr[D] = float(np.mean(hist)) if hist else 0.0
    preds["pred_xgb_cal"] = preds["pred_xgb"] + preds["day"].map(corr)

    rows = []
    for col in ["pred_xgb", "pred_xgb_cal"]:
        dr = preds.groupby("day").apply(
            lambda d: float(np.sqrt(np.mean((d[col] - d[TARGET]) ** 2))), include_groups=False
        )
        rows.append({
            "model": col.replace("pred_", ""), "n_days": len(dr),
            "mean_daily_rmse": dr.mean(), "median_daily_rmse": dr.median(),
            "pooled_rmse": float(np.sqrt(np.mean((preds[col] - preds[TARGET]) ** 2))),
            "mean_bias": float(np.mean(preds[col] - preds[TARGET])),
        })
    summary = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    preds.drop(columns=["day"]).to_csv(OUT / "predictions_xgboost_reference.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(OUT / "metrics_xgboost_reference.csv", index=False, encoding="utf-8-sig")
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
