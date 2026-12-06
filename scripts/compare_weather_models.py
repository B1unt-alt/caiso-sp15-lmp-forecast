#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""合并 CatBoost / XGBoost 的 +14 天气滚动结果，做同口径校准与比较。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from calibrate_predictions import calibrate  # noqa: E402
from train_catboost_rolling import TARGET  # noqa: E402

CAT = ROOT / "outputs" / "catboost_rolling_weather14" / "predictions_backtest.csv"
XGB = ROOT / "outputs" / "xgboost_weather_reference" / "predictions_xgboost_weather.csv"
OUT = ROOT / "outputs" / "catboost_rolling"


def main() -> None:
    cat = pd.read_csv(CAT)
    cat["operating_day"] = pd.to_datetime(cat["operating_day"]).dt.date
    cat, _ = calibrate(cat[["operating_day", "hour_ending", "local_hour", TARGET, "pred_mae"]])

    xgb = pd.read_csv(XGB)
    xgb["operating_day"] = pd.to_datetime(xgb["operating_day"]).dt.date
    m = cat.merge(xgb[["operating_day", "hour_ending", "pred_xgb_weather", "pred_xgb_weather_cal"]],
                  on=["operating_day", "hour_ending"], how="inner", validate="one_to_one")
    m["fusion_weather"] = 0.5 * m["pred_mae_cal"] + 0.5 * m["pred_xgb_weather_cal"]

    cols = {
        "cat_weather_raw": "pred_mae",
        "cat_weather_cal": "pred_mae_cal",
        "xgb_weather_raw": "pred_xgb_weather",
        "xgb_weather_cal": "pred_xgb_weather_cal",
        "fusion_weather": "fusion_weather",
    }
    rows, daily = [], pd.DataFrame({"operating_day": sorted(m["operating_day"].unique())})
    for name, col in cols.items():
        d = m.groupby("operating_day").apply(
            lambda x: float(np.sqrt(np.mean((x[col] - x[TARGET]) ** 2))), include_groups=False
        )
        daily[name] = d.reindex(daily["operating_day"]).values
        rows.append({
            "model": name, "n_days": len(d),
            "mean_daily_rmse": d.mean(), "median_daily_rmse": d.median(),
            "pooled_rmse": float(np.sqrt(np.mean((m[col] - m[TARGET]) ** 2))),
            "mean_daily_mae": float(m.groupby("operating_day").apply(
                lambda x: np.mean(np.abs(x[col] - x[TARGET])), include_groups=False).mean()),
            "bias_mean": float(np.mean(m[col] - m[TARGET])),
        })
    summary = pd.DataFrame(rows).sort_values("mean_daily_rmse")
    summary.to_csv(OUT / "weather14_comparison.csv", index=False, encoding="utf-8-sig")
    daily.to_csv(OUT / "weather14_daily.csv", index=False, encoding="utf-8-sig")

    main3 = ["cat_weather_cal", "xgb_weather_cal", "fusion_weather"]
    daily["winner"] = daily[main3].idxmin(axis=1)
    wins = pd.DataFrame([
        {"model": n, "wins": int((daily["winner"] == n).sum()), "mean_daily_rmse": daily[n].mean()}
        for n in main3
    ]).sort_values("wins", ascending=False)
    wins.to_csv(OUT / "weather14_win_counts.csv", index=False, encoding="utf-8-sig")

    base = pd.read_csv(OUT / "metrics_summary_all.csv").set_index("model")["mean_daily_rmse"]
    xbase = pd.read_csv(ROOT / "outputs" / "xgboost_reference" / "metrics_xgboost_reference.csv").set_index("model")["mean_daily_rmse"]
    print("=== +14 天气 vs 无天气（日均 RMSE） ===")
    print(f"CatBoost MAE: 无天气 {base['mae_cal']:.3f} -> +14 {summary.set_index('model').loc['cat_weather_cal','mean_daily_rmse']:.3f}")
    print(f"XGBoost:      无天气 {xbase['xgb_cal']:.3f} -> +14 {summary.set_index('model').loc['xgb_weather_cal','mean_daily_rmse']:.3f}")
    print("\n=== 全表 ===")
    print(summary.round(4).to_string(index=False))
    print("\n=== 胜出天数 ===")
    print(wins.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
