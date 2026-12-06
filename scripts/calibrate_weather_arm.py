#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""对天气消融臂做同一套 7 日滚动校准，和 6.13 基线同口径比较。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from calibrate_predictions import calibrate  # noqa: E402
from train_catboost_rolling import TARGET  # noqa: E402

import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--arm", default="catboost_rolling_weather14")
_args, _ = _ap.parse_known_args()
ARM = ROOT / "outputs" / _args.arm
OUT = ROOT / "outputs" / "catboost_rolling"


def main() -> None:
    p = pd.read_csv(ARM / "predictions_backtest.csv")
    p["operating_day"] = pd.to_datetime(p["operating_day"]).dt.date
    p, _ = calibrate(p)
    rows = []
    for col in ["pred_mae", "pred_mae_cal"]:
        d = p.groupby("operating_day").apply(
            lambda x: float(np.sqrt(np.mean((x[col] - x[TARGET]) ** 2))), include_groups=False
        )
        rows.append({
            "model": _args.arm + ("_cal" if col.endswith("_cal") else ""),
            "n_days": len(d), "mean_daily_rmse": d.mean(), "median_daily_rmse": d.median(),
            "pooled_rmse": float(np.sqrt(np.mean((p[col] - p[TARGET]) ** 2))),
            "mean_daily_mae": float(p.groupby("operating_day").apply(
                lambda x: np.mean(np.abs(x[col] - x[TARGET])), include_groups=False).mean()),
            "bias_mean": float(np.mean(p[col] - p[TARGET])),
        })
    res = pd.DataFrame(rows)
    res.to_csv(OUT / f"metrics_{_args.arm}.csv", index=False, encoding="utf-8-sig")
    print(res.round(4).to_string(index=False))
    print("\nbaseline for reference:")
    print(pd.read_csv(OUT / "metrics_summary_all.csv")[
        ["model", "mean_daily_rmse", "median_daily_rmse", "pooled_rmse", "bias_mean"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
