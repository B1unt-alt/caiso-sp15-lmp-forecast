#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Day-level feature backtest (30 days, 3 seeds) — independent experiment.

Arms
  base13 : current shadow features (13 + timestamp)
  day8   : base13 + 8 day-level / within-day-shape features

Day features are computed per operating day from that day's panel feature
rows only (load_2da/7da, solar/wind/renewable, residual), so they are
available at the D-1 10:00 cutoff.  No target, no future data.

Usage
  python scripts/dayfeat_backtest.py --test-start 2026-11-03 --test-end 2026-12-02
"""
from __future__ import annotations

import argparse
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
SEEDS = [42, 7, 2024]
W_CAT = 0.7

CAT = dict(iterations=600, depth=4, learning_rate=0.08, l2_leaf_reg=3, rsm=1.0,
           loss_function="RMSE", verbose=0, thread_count=2, allow_writing_files=False)
LGB = dict(objective="regression", n_estimators=200, learning_rate=0.05,
           max_depth=3, num_leaves=8, min_child_samples=20, n_jobs=2,
           deterministic=True, force_col_wise=True, verbosity=-1)

BASE = ["hour_ending", "month", "day", "weekday", "is_weekend", "is_holiday",
        "load_2da_mw", "load_7da_mw", "solar_dam_mw", "wind_dam_mw",
        "renewable_dam_mw", "residual_load_2da_mw", "timestamp_unix_s"]
DAY8 = ["mid_res_min", "mid_res_mean", "day_res_mean", "eve_load_max",
        "wind_mean", "load_rev", "res_dev", "load_dev"]


def load_frame() -> pd.DataFrame:
    panel = pd.read_csv(PANEL, encoding="utf-8-sig")
    local = pd.to_datetime(panel[TIME], utc=True).dt.tz_convert(LA)
    df = panel.drop(columns=[TIME]).apply(pd.to_numeric, errors="coerce")
    df["timestamp_unix_s"] = local.map(lambda t: np.nan if pd.isna(t) else int(t.timestamp()))
    df["operating_day"] = local.dt.strftime("%Y-%m-%d")
    df["hour_ending"] = df["hour_ending"].astype(int)
    df["load_rev_h"] = df["load_2da_mw"] - df["load_7da_mw"]

    g = df.groupby("operating_day")
    day = g.agg(day_res_mean=("residual_load_2da_mw", "mean"),
                day_load_mean=("load_2da_mw", "mean"),
                wind_mean=("wind_dam_mw", "mean"),
                load_rev=("load_rev_h", "mean"))
    mid = (df[df.hour_ending.between(9, 16)].groupby("operating_day")
           .agg(mid_res_min=("residual_load_2da_mw", "min"),
                mid_res_mean=("residual_load_2da_mw", "mean")))
    eve = (df[df.hour_ending.between(17, 24)].groupby("operating_day")
           .agg(eve_load_max=("load_2da_mw", "max")))
    day = day.join(mid).join(eve)
    df = df.merge(day, on="operating_day", how="left")
    df["res_dev"] = df["residual_load_2da_mw"] - df["day_res_mean"]
    df["load_dev"] = df["load_2da_mw"] - df["day_load_mean"]
    return df


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, feats: list[str]) -> np.ndarray:
    with threadpool_limits(limits=1, user_api="blas"):
        cats = [CatBoostRegressor(**{**CAT, "random_seed": s})
                .fit(train[feats], train[TARGET]).predict(test[feats]) for s in SEEDS]
        lgbs = [LGBMRegressor(**{**LGB, "random_state": s})
                .fit(train[feats], train[TARGET]).predict(test[feats]) for s in SEEDS]
    return W_CAT * np.mean(cats, axis=0) + (1 - W_CAT) * np.mean(lgbs, axis=0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-start", default="2026-11-03")
    ap.add_argument("--test-end", default="2026-12-02")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    df = load_frame()
    days = df["operating_day"].to_numpy()
    test_days = sorted(d for d in pd.unique(days) if args.test_start <= d <= args.test_end)
    arms = {"base13": BASE, "day8": BASE + DAY8}
    print(f"test days {len(test_days)} ({test_days[0]} ~ {test_days[-1]})  seeds {SEEDS}")

    rows = []
    for di, D in enumerate(test_days, 1):
        for arm, feats in arms.items():
            need = feats + [TARGET]
            train_mask = ((days >= TRAIN_START) & (days < D)
                          & np.isfinite(df[need]).all(axis=1).to_numpy())
            test_mask = (days == D) & np.isfinite(df[feats]).all(axis=1).to_numpy()
            train, test = df[train_mask].copy(), df[test_mask].copy()
            pred = fit_predict(train, test, feats)
            for he, a, p in zip(test["hour_ending"], test[TARGET], pred):
                rows.append({"operating_day": D, "hour_ending": int(he), "arm": arm,
                             "n_features": len(feats), "actual": float(a), "pred": float(p)})
        print(f"  [{di}/{len(test_days)}] {D}")

    h = pd.DataFrame(rows)
    h["err"] = h.pred - h.actual
    daily = h.groupby(["arm", "operating_day"]).apply(
        lambda g: pd.Series({"rmse": float(np.sqrt((g.err ** 2).mean())),
                             "mae": float(g.err.abs().mean()),
                             "bias": float(g.err.mean())}), include_groups=False).reset_index()

    base = daily[daily.arm == "base13"].set_index("operating_day")
    summ = []
    for arm in arms:
        d = daily[daily.arm == arm].set_index("operating_day")
        diff = d.rmse - base.rmse
        summ.append({"arm": arm, "n_features": len(arms[arm]),
                     "daily_rmse_mean": d.rmse.mean(), "daily_rmse_median": d.rmse.median(),
                     "daily_rmse_worst": d.rmse.max(), "bias": h[h.arm == arm].err.mean(),
                     "wins_vs_base": int((diff < 0).sum()), "losses_vs_base": int((diff > 0).sum()),
                     "mean_delta_vs_base": float(diff.mean())})
    summ = pd.DataFrame(summ).sort_values("daily_rmse_mean")

    # block diagnostics
    h["blk"] = pd.cut(h.hour_ending, [0, 8, 16, 24], labels=["HE1-8", "HE9-16", "HE17-24"])
    blk = (h.groupby(["arm", "blk"], observed=True)
           .apply(lambda g: pd.Series({"rmse": float(np.sqrt((g.err ** 2).mean())),
                                       "bias": float(g.err.mean())}), include_groups=False)
           .reset_index())

    tag = f"{args.test_start}_to_{args.test_end}"
    h.to_csv(OUT / f"dayfeat_hourly_{tag}.csv", index=False, encoding="utf-8-sig")
    daily.to_csv(OUT / f"dayfeat_daily_{tag}.csv", index=False, encoding="utf-8-sig")
    summ.round(4).to_csv(OUT / f"dayfeat_summary_{tag}.csv", index=False, encoding="utf-8-sig")
    blk.round(4).to_csv(OUT / f"dayfeat_block_{tag}.csv", index=False, encoding="utf-8-sig")

    print("\nSUMMARY")
    print(summ.round(4).to_string(index=False))
    print("\nBLOCK RMSE / BIAS")
    print(blk.pivot(index="blk", columns="arm", values=["rmse", "bias"]).round(3).to_string())
    print("\nDAILY PAIRED (day8 - base13)")
    j = daily.pivot(index="operating_day", columns="arm", values="rmse")
    d = (j["day8"] - j["base13"]).sort_values()
    print(f"mean {d.mean():+.4f}  median {d.median():+.4f}  "
          f"wins {(d < 0).sum()}/{len(d)}  worst {d.max():+.3f}  best {d.min():+.3f}")
    print("worst 5 days:\n", d.tail(5).round(3).to_string())
    print("best 5 days:\n", d.head(5).round(3).to_string())
    print(f"\nwritten {OUT}/dayfeat_*_{tag}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
