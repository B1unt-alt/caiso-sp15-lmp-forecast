#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""固定训练窗口滚动回测：每天只用 D 之前固定 N 天数据训练。

模型口径与生产影子模型一致（3 种子 70% CatBoost + 30% LightGBM，
特征=除时间外全部列 + timestamp_unix_s），只改变训练窗口长度。

用法：
  python scripts/window_backtest.py --test-start 2026-11-03 --test-end 2026-12-02 \
      --windows 7,15,24,exp

窗口说明：
  N        = 训练集只含 [D-N, D-1] 的运行日
  exp      = 扩张窗口，含 2026-09-01 起至 D-1 的全部运行日（= 现生产口径）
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
OUTDIR = ROOT / "outputs" / "catboost_rolling"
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


def prep(panel: pd.DataFrame):
    local = pd.to_datetime(panel[TIME], utc=True).dt.tz_convert(LA)
    numeric = panel.drop(columns=[TIME]).apply(pd.to_numeric, errors="coerce")
    numeric["timestamp_unix_s"] = local.map(lambda t: np.nan if pd.isna(t) else int(t.timestamp()))
    feats = [c for c in numeric.columns if c != TARGET]
    days = local.dt.strftime("%Y-%m-%d").to_numpy()
    return numeric, feats, days


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, feats: list[str]) -> np.ndarray:
    with threadpool_limits(limits=1, user_api="blas"):
        cats = [CatBoostRegressor(**{**CAT_MAIN, "random_seed": s})
                .fit(train[feats], train[TARGET]).predict(test[feats]) for s in SEEDS]
        lgbs = [LGBMRegressor(**{**LGB_MAIN, "random_state": s})
                .fit(train[feats], train[TARGET]).predict(test[feats]) for s in SEEDS]
    return W_CAT * np.mean(cats, axis=0) + (1 - W_CAT) * np.mean(lgbs, axis=0)


def window_label(spec: str) -> str:
    return "exp" if spec == "exp" else f"{spec}d"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-start", default="2026-11-03")
    ap.add_argument("--test-end", default="2026-12-02")
    ap.add_argument("--windows", default="7,15,24,exp")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    specs = [s.strip() for s in args.windows.split(",") if s.strip()]
    panel = pd.read_csv(PANEL, encoding="utf-8-sig")
    dfn, feats, days = prep(panel)
    finite = np.isfinite(dfn[feats + [TARGET]]).all(axis=1)

    day_set = sorted(pd.unique(days))
    all_days = [d for d in day_set if args.test_start <= d <= args.test_end]
    if not all_days:
        raise SystemExit(f"测试区间 {args.test_start}~{args.test_end} 在面板中没有数据")

    print(f"panel {panel.shape}  test days {len(all_days)}  ({all_days[0]} ~ {all_days[-1]})")
    print(f"windows: {specs}   features: {len(feats)}   模型: 3种子 70%Cat + 30%LGB")

    hourly_rows = []
    for di, D in enumerate(all_days, 1):
        test_mask = (days == D) & np.isfinite(dfn[feats]).all(axis=1)
        if test_mask.sum() == 0:
            continue
        test = dfn[test_mask]
        he = pd.to_numeric(panel.loc[test_mask, "hour_ending"], errors="coerce").astype(int).to_numpy()
        actual = test[TARGET].to_numpy(dtype=float)
        for spec in specs:
            if spec == "exp":
                start = TRAIN_START
            else:
                start = (pd.Timestamp(D) - pd.Timedelta(days=int(spec))).strftime("%Y-%m-%d")
            train_mask = (days >= start) & (days < D) & finite
            train = dfn[train_mask]
            n_days = len(pd.unique(days[train_mask]))
            pred = fit_predict(train, test, feats)
            for h, a, p in zip(he, actual, pred):
                hourly_rows.append({"operating_day": D, "hour_ending": int(h),
                                    "window": window_label(spec), "n_train_days": n_days,
                                    "actual": float(a), "pred": float(p)})
        print(f"  [{di}/{len(all_days)}] {D} done")

    hourly = pd.DataFrame(hourly_rows)
    hourly["err"] = hourly.pred - hourly.actual
    daily = (hourly.groupby(["window", "operating_day"])
             .apply(lambda g: pd.Series({
                 "rmse": float(np.sqrt((g.err ** 2).mean())),
                 "mae": float(g.err.abs().mean()),
                 "bias": float(g.err.mean()),
                 "n": len(g),
                 "n_train_days": int(g.n_train_days.iloc[0])}), include_groups=False)
             .reset_index())

    order = [window_label(s) for s in specs]
    daily["window"] = pd.Categorical(daily.window, categories=order, ordered=True)
    daily = daily.sort_values(["operating_day", "window"])

    summ = []
    for w in order:
        g = hourly[hourly.window == w]
        d = daily[daily.window == w]
        summ.append({
            "window": w,
            "days": d.operating_day.nunique(),
            "daily_rmse_mean": d.rmse.mean(),
            "daily_rmse_median": d.rmse.median(),
            "daily_rmse_worst": d.rmse.max(),
            "pooled_rmse": float(np.sqrt((g.err ** 2).mean())),
            "mae": float(g.err.abs().mean()),
            "bias": float(g.err.mean()),
            "mean_train_days": g.n_train_days.mean(),
        })
    summ = pd.DataFrame(summ)

    tag = args.tag or f"{args.test_start}_to_{args.test_end}"
    hourly.to_csv(OUTDIR / f"window_backtest_hourly_{tag}.csv", index=False, encoding="utf-8-sig")
    daily.to_csv(OUTDIR / f"window_backtest_daily_{tag}.csv", index=False, encoding="utf-8-sig")
    summ.to_csv(OUTDIR / f"window_backtest_summary_{tag}.csv", index=False, encoding="utf-8-sig")

    # 每日 RMSE 横向表（行=日，列=窗口）
    piv = daily.pivot(index="operating_day", columns="window", values="rmse")
    piv = piv[[w for w in order if w in piv.columns]]
    print("\n=== 逐日 RMSE ===")
    print(piv.round(3).to_string())
    print("\n=== 汇总（赛题口径：日均 RMSE）===")
    print(summ.round(4).to_string(index=False))
    if "exp" in order:
        print("\n=== 各窗口 vs exp 逐日胜负 ===")
        base = piv["exp"]
        for w in order:
            if w == "exp":
                continue
            diff = piv[w] - base
            print(f"  {w:>4}: 更好 {(diff < 0).sum()}/{diff.notna().sum()} 天, "
                  f"平均差 {diff.mean():+.3f}, 中位差 {diff.median():+.3f}")
    print(f"\nwritten {OUTDIR.name}/window_backtest_*_{tag}.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
