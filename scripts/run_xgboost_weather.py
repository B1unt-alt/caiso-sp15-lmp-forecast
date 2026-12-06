#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""XGBoost 滚动回测：原笔记本 13 特征 + 14 个天气特征（追加，不替换）。

- 参数：笔记本在首测日前选出的固定参数（reg:squarederror, depth 5, lr 0.06, 44 棵 ...）
- 清洗：任意列缺失整行删除（与笔记本一致）
- 滚动：扩展窗口、逐日重训、只测当天
- 校准：7 日滚动残差（D-1 及更早）
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_catboost_rolling import TARGET, WEATHER_SETS  # noqa: E402

PANEL = ROOT / "data_raw" / "panel" / "panel_exogenous_da_2024_2026_processed.csv"
OUT = ROOT / "outputs" / "xgboost_weather_reference"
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
    local = pd.to_datetime(raw["interval_start_local"], utc=True).dt.tz_convert(TZ)
    df = raw.copy()
    df["timestamp_unix_s"] = local.map(lambda t: int(t.timestamp()))
    df["operating_day"] = local.dt.date
    df["local_hour"] = local.dt.hour

    # 笔记本的 13 个基础特征（显式白名单，避免面板扩列后误把其他列当特征）
    base = ["timestamp_unix_s", "hour_ending", "month", "day", "weekday",
            "is_weekend", "is_holiday", "load_2da_mw", "load_7da_mw",
            "solar_dam_mw", "wind_dam_mw", "renewable_dam_mw",
            "residual_load_2da_mw"]
    weather = WEATHER_SETS["final14"]
    features = base + weather
    print(f"base {len(base)} + weather {len(weather)} = {len(features)} features")

    keep = df[features + [TARGET]].notna().all(axis=1)
    dropped = int((~keep).sum())
    df = df[keep].sort_values("timestamp_unix_s").reset_index(drop=True)
    print(f"整行删除 {dropped} 行，保留 {len(df)} 行")

    days = sorted(d for d in df["operating_day"].unique()
                  if pd.Timestamp(TEST_START).date() <= d <= pd.Timestamp(TEST_END).date())
    frames = []
    for day in days:
        tr = df[df["operating_day"] < day]
        te = df[df["operating_day"] == day]
        model = XGBRegressor(**PARAMS)
        model.fit(tr[features], tr[TARGET], verbose=False)
        part = te[["operating_day", "hour_ending", "local_hour", TARGET]].copy()
        part["pred_xgb_weather"] = model.predict(te[features]).astype(float)
        frames.append(part)
    preds = pd.concat(frames, ignore_index=True)
    preds["day"] = pd.to_datetime(preds["operating_day"])

    # 7 日滚动残差校准
    days_sorted = sorted(preds["day"].unique())
    res = preds.groupby("day").apply(
        lambda d: float(np.mean(d[TARGET] - d["pred_xgb_weather"])), include_groups=False
    )
    corr = {D: (float(np.mean([res[d] for d in days_sorted if d < D][-7:]))
                if any(d < D for d in days_sorted) else 0.0) for D in days_sorted}
    preds["pred_xgb_weather_cal"] = preds["pred_xgb_weather"] + preds["day"].map(corr)

    rows = []
    for col in ["pred_xgb_weather", "pred_xgb_weather_cal"]:
        dr = preds.groupby("day").apply(
            lambda d: float(np.sqrt(np.mean((d[col] - d[TARGET]) ** 2))), include_groups=False
        )
        rows.append({
            "model": col.replace("pred_", ""), "n_days": len(dr),
            "mean_daily_rmse": dr.mean(), "median_daily_rmse": dr.median(),
            "pooled_rmse": float(np.sqrt(np.mean((preds[col] - preds[TARGET]) ** 2))),
            "mean_daily_mae": float(preds.groupby("day").apply(
                lambda d: np.mean(np.abs(d[col] - d[TARGET])), include_groups=False).mean()),
            "bias_mean": float(np.mean(preds[col] - preds[TARGET])),
        })
    summary = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    preds.drop(columns=["day"]).to_csv(OUT / "predictions_xgboost_weather.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(OUT / "metrics_xgboost_weather.csv", index=False, encoding="utf-8-sig")
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
