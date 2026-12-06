#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""融合权重优化：CatBoost（3 种子）与 LightGBM（3 种子）的加权。

只训练一次两路模型，保存逐日两路预测，再离线扫权重：
  - 固定权重曲线 w = Cat 权重（0.00 ~ 1.00，步长 0.05）
  - 滚动选权：用过去 K 天 RMSE 最小的 w 预测当天（可部署，无未来信息）
  - 对照：现生产 w=0.70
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
SEEDS = [42, 7, 2024]
FEATS = ["hour_ending", "month", "day", "weekday", "is_weekend", "is_holiday",
         "load_2da_mw", "load_7da_mw", "solar_dam_mw", "wind_dam_mw",
         "renewable_dam_mw", "residual_load_2da_mw", "timestamp_unix_s"]


def load_frame() -> pd.DataFrame:
    panel = pd.read_csv(PANEL, encoding="utf-8-sig")
    local = pd.to_datetime(panel[TIME], utc=True).dt.tz_convert(LA)
    df = panel.drop(columns=[TIME]).apply(pd.to_numeric, errors="coerce")
    df["timestamp_unix_s"] = local.map(lambda t: np.nan if pd.isna(t) else int(t.timestamp()))
    df["operating_day"] = local.dt.strftime("%Y-%m-%d")
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-start", default="2026-11-03")
    ap.add_argument("--test-end", default="2026-12-02")
    ap.add_argument("--ks", default="7,10,14")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    df = load_frame()
    days = df["operating_day"].to_numpy()
    test_days = sorted(d for d in pd.unique(days) if args.test_start <= d <= args.test_end)
    print(f"test days {len(test_days)}  seeds {SEEDS}")

    rows = []
    for di, D in enumerate(test_days, 1):
        tr = (days >= TRAIN_START) & (days < D) & np.isfinite(df[TARGET])
        te = days == D
        train, test = df[tr].copy(), df[te].copy()
        med = train[FEATS].median()
        train[FEATS] = train[FEATS].fillna(med).fillna(0.0)
        test[FEATS] = test[FEATS].fillna(med).fillna(0.0)
        with threadpool_limits(limits=1, user_api="blas"):
            cats = [CatBoostRegressor(**{**CAT, "random_seed": s})
                    .fit(train[FEATS], train[TARGET]).predict(test[FEATS]) for s in SEEDS]
            lgbs = [LGBMRegressor(**{**LGB, "random_state": s})
                    .fit(train[FEATS], train[TARGET]).predict(test[FEATS]) for s in SEEDS]
        pc, pl = np.mean(cats, axis=0), np.mean(lgbs, axis=0)
        for he, a, c, l in zip(test["hour_ending"], test[TARGET], pc, pl):
            rows.append({"operating_day": D, "hour_ending": int(he),
                         "actual": float(a), "pred_cat": float(c), "pred_lgb": float(l)})
        print(f"  [{di}/{len(test_days)}] {D}")

    h = pd.DataFrame(rows)
    tag = f"{args.test_start}_to_{args.test_end}"
    h.to_csv(OUT / f"fusion_hourly_{tag}.csv", index=False, encoding="utf-8-sig")

    ws = np.round(np.arange(0.0, 1.0001, 0.05), 2)
    curve = []
    daily_rmse = {}
    for w in ws:
        h["pred"] = w * h.pred_cat + (1 - w) * h.pred_lgb
        h["err"] = h.pred - h.actual
        d = (h.groupby("operating_day")
             .apply(lambda g: float(np.sqrt((g.err ** 2).mean())), include_groups=False))
        daily_rmse[w] = d
        curve.append({"w_cat": w, "daily_rmse_mean": d.mean(), "median": d.median(),
                      "worst": d.max(), "pooled": float(np.sqrt((h.err ** 2).mean())),
                      "last10": d.iloc[-10:].mean(), "last5": d.iloc[-5:].mean()})
    curve = pd.DataFrame(curve)
    curve.round(4).to_csv(OUT / f"fusion_weight_curve_{tag}.csv", index=False, encoding="utf-8-sig")
    print("\n[固定权重曲线]")
    print(curve.round(3).to_string(index=False))

    Dpiv = pd.DataFrame(daily_rmse)  # index=day, columns=w
    dates = list(Dpiv.index)
    # 滚动选权：用过去 K 天平均 RMSE 选择 w
    roll_rows = []
    for K in [int(x) for x in args.ks.split(",")]:
        chosen = []
        for i in range(len(dates)):
            if i < K:
                w_sel = 0.70  # 热身期用生产权重
            else:
                past = Dpiv.iloc[i - K:i].mean(axis=0)
                w_sel = float(past.idxmin())
            chosen.append(w_sel)
        rmse = [float(Dpiv.iloc[i][chosen[i]]) for i in range(len(dates))]
        roll_rows.append({"policy": f"roll{K}", "mean": float(np.mean(rmse)),
                          "median": float(np.median(rmse)), "worst": float(np.max(rmse)),
                          "last10": float(np.mean(rmse[-10:])), "last5": float(np.mean(rmse[-5:])),
                          "weights": ",".join(f"{x:.2f}" for x in chosen)})
    fixed = []
    for w in (0.0, 0.3, 0.5, 0.7, 1.0):
        r = Dpiv[w]
        fixed.append({"policy": f"fixed{w:.2f}", "mean": float(r.mean()), "median": float(r.median()),
                      "worst": float(r.max()), "last10": float(r.iloc[-10:].mean()),
                      "last5": float(r.iloc[-5:].mean()), "weights": ""})
    oracle = Dpiv.min(axis=1)
    fixed.append({"policy": "oracle_daily", "mean": float(oracle.mean()), "median": float(oracle.median()),
                  "worst": float(oracle.max()), "last10": float(oracle.iloc[-10:].mean()),
                  "last5": float(oracle.iloc[-5:].mean()), "weights": ""})
    pol = pd.DataFrame(roll_rows + fixed)
    pol.round(4).to_csv(OUT / f"fusion_policies_{tag}.csv", index=False, encoding="utf-8-sig")
    print("\n[固定 vs 滚动选权]")
    print(pol.drop(columns=["weights"]).round(3).to_string(index=False))
    for r in roll_rows:
        print(f"  {r['policy']} 选权: {r['weights']}")
    print(f"\nwritten {OUT}/fusion_*_{tag}.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
