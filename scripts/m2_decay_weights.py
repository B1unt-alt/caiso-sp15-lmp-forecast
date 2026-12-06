#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""M2：指数衰减样本权重（近因加权）。

对影子模型的训练样本赋权 w = 0.5 ** (年龄天数 / 半衰期)：
  uniform（基线）、hl15、hl30、hl60、hl90、hl180
其余（特征、3 种子、70/30 融合、扩展窗口）保持不变。

用法：
  python scripts/m2_decay_weights.py --seeds 42
  python scripts/m2_decay_weights.py --seeds 42,7,2024 --halflives 30,60
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data_raw" / "panel" / "面板回归-最终确定版本 (2)(2).csv"
OUT = ROOT / "outputs" / "feature_analysis"
TIME = "interval_start_local"
TARGET = "lmp_dam_usd_mwh"
LA = ZoneInfo("America/Los_Angeles")
TRAIN_START = "2026-09-01"

CAT = dict(iterations=600, depth=4, learning_rate=0.08, l2_leaf_reg=3, rsm=1.0,
           loss_function="RMSE", random_seed=42, verbose=0, thread_count=2,
           allow_writing_files=False)
LGB = dict(objective="regression", n_estimators=200, learning_rate=0.05, max_depth=3,
           num_leaves=8, min_child_samples=20, random_state=42, n_jobs=2,
           deterministic=True, force_col_wise=True, verbosity=-1)
FEATS = ["hour_ending", "month", "day", "weekday", "is_weekend", "is_holiday",
         "load_2da_mw", "load_7da_mw", "solar_dam_mw", "wind_dam_mw",
         "renewable_dam_mw", "residual_load_2da_mw", "timestamp_unix_s"]
W_CAT = 0.7


def load_frame() -> pd.DataFrame:
    panel = pd.read_csv(PANEL, encoding="utf-8-sig")
    local = pd.to_datetime(panel[TIME], utc=True).dt.tz_convert(LA)
    df = panel.drop(columns=[TIME]).apply(pd.to_numeric, errors="coerce")
    df["timestamp_unix_s"] = local.map(lambda t: np.nan if pd.isna(t) else int(t.timestamp()))
    df["operating_day"] = local.dt.strftime("%Y-%m-%d")
    df["day_dt"] = pd.to_datetime(df["operating_day"])
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-start", default="2026-11-03")
    ap.add_argument("--test-end", default="2026-12-02")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--halflives", default="15,30,60,90,180")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    hls = [int(x) for x in args.halflives.split(",")]
    arms = ["uniform"] + [f"hl{h}" for h in hls]
    OUT.mkdir(parents=True, exist_ok=True)

    df = load_frame()
    days = df["operating_day"].to_numpy()
    test_days = sorted(d for d in pd.unique(days) if args.test_start <= d <= args.test_end)
    print(f"test days {len(test_days)}  seeds {seeds}  arms {arms}")

    rows = []
    for di, D in enumerate(test_days, 1):
        Ddt = pd.Timestamp(D)
        tr = (days >= TRAIN_START) & (days < D) & np.isfinite(df[TARGET])
        te = days == D
        train, test = df[tr].copy(), df[te].copy()
        med = train[FEATS].median()
        train[FEATS] = train[FEATS].fillna(med).fillna(0.0)
        test[FEATS] = test[FEATS].fillna(med).fillna(0.0)
        age = (Ddt - train["day_dt"]).dt.days.to_numpy(dtype=float)
        for arm in arms:
            if arm == "uniform":
                w = np.ones(len(train))
            else:
                hl = float(arm[2:])
                w = 0.5 ** (age / hl)
            with threadpool_limits(limits=1, user_api="blas"):
                cats = [CatBoostRegressor(**{**CAT, "random_seed": s})
                        .fit(train[FEATS], train[TARGET], sample_weight=w).predict(test[FEATS])
                        for s in seeds]
                lgbs = [LGBMRegressor(**{**LGB, "random_state": s})
                        .fit(train[FEATS], train[TARGET], sample_weight=w).predict(test[FEATS])
                        for s in seeds]
            pred = W_CAT * np.mean(cats, axis=0) + (1 - W_CAT) * np.mean(lgbs, axis=0)
            for he, a, p in zip(test["hour_ending"], test[TARGET], pred):
                rows.append({"operating_day": D, "hour_ending": int(he), "arm": arm,
                             "actual": float(a), "pred": float(p)})
        print(f"  [{di}/{len(test_days)}] {D}")

    h = pd.DataFrame(rows)
    h["err"] = h.pred - h.actual
    daily = (h.groupby(["arm", "operating_day"])
             .apply(lambda g: pd.Series({"rmse": float(np.sqrt((g.err ** 2).mean())),
                                         "mae": float(g.err.abs().mean()),
                                         "bias": float(g.err.mean())}), include_groups=False)
             .reset_index())
    summ = []
    base_d = daily[daily.arm == "uniform"].set_index("operating_day").rmse.sort_index()
    for arm in arms:
        g = h[h.arm == arm]
        d = daily[daily.arm == arm].set_index("operating_day").rmse.sort_index()
        summ.append({"arm": arm, "mean": d.mean(), "median": d.median(), "worst": d.max(),
                     "last10": d.iloc[-10:].mean(), "last5": d.iloc[-5:].mean(),
                     "mae": float(g.err.abs().mean()), "bias": float(g.err.mean()),
                     "vs_base": d.reindex(base_d.index).mean() - base_d.mean(),
                     "wins": int((d.reindex(base_d.index) < base_d).sum())})
    summ = pd.DataFrame(summ).sort_values("mean")
    tag = f"{args.test_start}_to_{args.test_end}_s{len(seeds)}"
    h.to_csv(OUT / f"m2_hourly_{tag}.csv", index=False, encoding="utf-8-sig")
    daily.to_csv(OUT / f"m2_daily_{tag}.csv", index=False, encoding="utf-8-sig")
    summ.round(4).to_csv(OUT / f"m2_summary_{tag}.csv", index=False, encoding="utf-8-sig")
    print("\n[M2 近因加权] 日均 RMSE")
    print(summ.round(3).to_string(index=False))
    print(f"\nwritten {OUT}/m2_*_{tag}.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
