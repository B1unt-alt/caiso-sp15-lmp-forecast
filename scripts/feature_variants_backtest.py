#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""F1/F2 特征变体滚动回测（影子模型口径，3 种子）。

F1  精简表示：
  f1a = 去掉 load_7da、renewable，保留 solar+wind（11 特征）
  f1b = 去掉 load_7da、solar、wind，只留 renewable（10 特征）
F2  按小时标准化（在 f1a 上）：
  f2a = f1a + zh(load_2da, solar, residual)   （原值保留，14 特征）
  f2b = f1a 中 load_2da/solar/residual 换成 zh 版本（11 特征）

z 分数的均值/标准差只用「D 之前、>=2026-09-01」的训练行按 hour_ending 计算。

用法：
  python scripts/feature_variants_backtest.py --test-start 2026-11-03 --test-end 2026-12-02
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

CAT_MAIN = dict(iterations=600, depth=4, learning_rate=0.08, l2_leaf_reg=3, rsm=1.0,
                loss_function="RMSE", random_seed=42, verbose=0, thread_count=2,
                allow_writing_files=False)
LGB_MAIN = dict(objective="regression", n_estimators=200, learning_rate=0.05, max_depth=3,
                num_leaves=8, min_child_samples=20, random_state=42, n_jobs=2,
                deterministic=True, force_col_wise=True, verbosity=-1)
SEEDS = [42, 7, 2024]
W_CAT = 0.7

BASE = ["hour_ending", "month", "day", "weekday", "is_weekend", "is_holiday",
        "load_2da_mw", "load_7da_mw", "solar_dam_mw", "wind_dam_mw",
        "renewable_dam_mw", "residual_load_2da_mw", "timestamp_unix_s"]
Z_COLS = ["load_2da_mw", "solar_dam_mw", "residual_load_2da_mw"]

ARMS = {
    "base13": dict(feats=BASE, z=[], z_only=False),
    "f1a_drop7da_renewable": dict(feats=[f for f in BASE if f not in ("load_7da_mw", "renewable_dam_mw")],
                                  z=[], z_only=False),
    "f1b_drop7da_solarwind": dict(feats=[f for f in BASE if f not in ("load_7da_mw", "solar_dam_mw", "wind_dam_mw")],
                                  z=[], z_only=False),
    "f2a_f1a_plus_z": dict(feats=[f for f in BASE if f not in ("load_7da_mw", "renewable_dam_mw")],
                           z=Z_COLS, z_only=False),
    "f2b_f1a_z_only": dict(feats=[f for f in BASE if f not in ("load_7da_mw", "renewable_dam_mw", *Z_COLS)],
                           z=Z_COLS, z_only=True),
}


def load_frame():
    panel = pd.read_csv(PANEL, encoding="utf-8-sig")
    local = pd.to_datetime(panel[TIME], utc=True).dt.tz_convert(LA)
    df = panel.drop(columns=[TIME]).apply(pd.to_numeric, errors="coerce")
    df["timestamp_unix_s"] = local.map(lambda t: np.nan if pd.isna(t) else int(t.timestamp()))
    df["operating_day"] = local.dt.strftime("%Y-%m-%d")
    df["hour_ending"] = df["hour_ending"].astype(int)
    return df


def add_z(train: pd.DataFrame, test: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    train, test = train.copy(), test.copy()
    names = []
    for c in cols:
        g = train.groupby("hour_ending")[c]
        mu, sd = g.transform("mean"), g.transform("std")
        train[c + "_zh"] = (train[c] - mu) / sd.replace(0, np.nan)
        train[c + "_zh"] = train[c + "_zh"].fillna(0.0)
        agg = train.groupby("hour_ending")[c].agg(["mean", "std"])
        mu_t = test["hour_ending"].map(agg["mean"])
        sd_t = test["hour_ending"].map(agg["std"]).replace(0, np.nan)
        test[c + "_zh"] = ((test[c] - mu_t) / sd_t).fillna(0.0)
        names.append(c + "_zh")
    return train, test, names


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-start", default="2026-11-03")
    ap.add_argument("--test-end", default="2026-12-02")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    df = load_frame()
    days = df["operating_day"].to_numpy()
    test_days = sorted(d for d in pd.unique(days) if args.test_start <= d <= args.test_end)
    print(f"test days {len(test_days)} ({test_days[0]} ~ {test_days[-1]})  seeds {SEEDS}")

    rows = []
    for di, D in enumerate(test_days, 1):
        test_mask = days == D
        for arm, cfg in ARMS.items():
            z = cfg["z"]
            raw = [f for f in cfg["feats"] if not (cfg["z_only"] and f in z)]
            need = raw + z + [TARGET]
            train_mask = (days >= TRAIN_START) & (days < D) & np.isfinite(df[need]).all(axis=1)
            test_ok = test_mask & np.isfinite(df[raw + z]).all(axis=1)
            train, test = df[train_mask].copy(), df[test_ok].copy()
            feats = raw + z
            if z:
                train, test, zn = add_z(train, test, z)
                feats = raw + zn
            with threadpool_limits(limits=1, user_api="blas"):
                cats = [CatBoostRegressor(**{**CAT_MAIN, "random_seed": s})
                        .fit(train[feats], train[TARGET]).predict(test[feats]) for s in SEEDS]
                lgbs = [LGBMRegressor(**{**LGB_MAIN, "random_state": s})
                        .fit(train[feats], train[TARGET]).predict(test[feats]) for s in SEEDS]
            pred = W_CAT * np.mean(cats, axis=0) + (1 - W_CAT) * np.mean(lgbs, axis=0)
            for he, a, p in zip(test["hour_ending"], test[TARGET], pred):
                rows.append({"operating_day": D, "hour_ending": int(he), "arm": arm,
                             "n_features": len(feats), "actual": float(a), "pred": float(p)})
        print(f"  [{di}/{len(test_days)}] {D}")

    h = pd.DataFrame(rows)
    h["err"] = h.pred - h.actual
    daily = (h.groupby(["arm", "operating_day"])
             .apply(lambda g: pd.Series({"rmse": float(np.sqrt((g.err ** 2).mean())),
                                         "mae": float(g.err.abs().mean()),
                                         "bias": float(g.err.mean())}), include_groups=False)
             .reset_index())
    summ = []
    for arm in ARMS:
        g = h[h.arm == arm]
        d = daily[daily.arm == arm]
        summ.append({"arm": arm, "n_features": int(g.n_features.iloc[0]),
                     "daily_rmse_mean": d.rmse.mean(), "daily_rmse_median": d.rmse.median(),
                     "daily_rmse_worst": d.rmse.max(),
                     "pooled_rmse": float(np.sqrt((g.err ** 2).mean())),
                     "mae": float(g.err.abs().mean()), "bias": float(g.err.mean())})
    summ = pd.DataFrame(summ).sort_values("daily_rmse_mean")
    base_daily = daily[daily.arm == "base13"].set_index("operating_day").rmse
    summ["vs_base"] = summ.daily_rmse_mean - float(base_daily.mean())
    summ["wins_vs_base"] = [int((daily[daily.arm == a].set_index("operating_day").rmse < base_daily).sum())
                            for a in summ.arm]

    tag = f"{args.test_start}_to_{args.test_end}"
    h.to_csv(OUT / f"variant_hourly_{tag}.csv", index=False, encoding="utf-8-sig")
    daily.to_csv(OUT / f"variant_daily_{tag}.csv", index=False, encoding="utf-8-sig")
    summ.round(4).to_csv(OUT / f"variant_summary_{tag}.csv", index=False, encoding="utf-8-sig")

    piv = daily.pivot(index="operating_day", columns="arm", values="rmse")
    print("\n=== 逐日 RMSE ===")
    print(piv.round(3).to_string())
    print("\n=== 汇总（3 种子，日均 RMSE）===")
    print(summ.round(4).to_string(index=False))
    for a in ARMS:
        if a == "base13":
            continue
        diff = piv[a] - piv["base13"]
        print(f"  {a:>24}: 更好 {(diff < 0).sum()}/{diff.notna().sum()}, 平均差 {diff.mean():+.3f}")
    print(f"\nwritten {OUT}/variant_*_{tag}.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
