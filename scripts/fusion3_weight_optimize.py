#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""三维融合权重：CatBoost + LightGBM + GBDT（各 3 种子平均）。

先逐日重训并保存三路预测，再离线评估：
  - 单纯形网格（步长 0.05，231 组）的固定权重
  - 滚动选权：用过去 K 天平均 RMSE 选组合（可部署）
  - 对照：现生产 0.70 Cat + 0.30 LGB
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
from sklearn.ensemble import GradientBoostingRegressor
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
GBDT = dict(n_estimators=200, learning_rate=0.05, max_depth=3, min_samples_leaf=20,
            subsample=1.0, loss="squared_error", random_state=42)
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
            gbds = [GradientBoostingRegressor(**{**GBDT, "random_state": s})
                    .fit(train[FEATS], train[TARGET]).predict(test[FEATS]) for s in SEEDS]
        pc, pl, pg = np.mean(cats, axis=0), np.mean(lgbs, axis=0), np.mean(gbds, axis=0)
        for he, a, c, l, g in zip(test["hour_ending"], test[TARGET], pc, pl, pg):
            rows.append({"operating_day": D, "hour_ending": int(he), "actual": float(a),
                         "pred_cat": float(c), "pred_lgb": float(l), "pred_gbdt": float(g)})
        print(f"  [{di}/{len(test_days)}] {D}")

    h = pd.DataFrame(rows)
    tag = f"{args.test_start}_to_{args.test_end}"
    h.to_csv(OUT / f"fusion3_hourly_{tag}.csv", index=False, encoding="utf-8-sig")

    # 单纯形网格
    combos = [(i / 20, j / 20, (20 - i - j) / 20)
              for i in range(21) for j in range(21 - i)]
    dates = sorted(h.operating_day.unique())
    Dpiv = pd.DataFrame(index=dates, columns=range(len(combos)), dtype=float)
    for ci, (w1, w2, w3) in enumerate(combos):
        e = w1 * h.pred_cat + w2 * h.pred_lgb + w3 * h.pred_gbdt - h.actual
        d = (h.assign(e2=e ** 2).groupby("operating_day").e2.mean() ** 0.5)
        Dpiv[ci] = d.reindex(dates).values

    tab = []
    for ci, (w1, w2, w3) in enumerate(combos):
        r = Dpiv[ci]
        tab.append({"w_cat": w1, "w_lgb": w2, "w_gbdt": w3,
                    "mean": r.mean(), "median": r.median(), "worst": r.max(),
                    "last10": r.iloc[-10:].mean(), "last5": r.iloc[-5:].mean()})
    tab = pd.DataFrame(tab).sort_values("mean")
    tab.round(4).to_csv(OUT / f"fusion3_grid_{tag}.csv", index=False, encoding="utf-8-sig")
    print("\n[三维网格] 固定权重前 12（按日均 RMSE）")
    print(tab.head(12).round(3).to_string(index=False))

    # 对照策略
    def row_for(combo, name):
        ci = combos.index(combo)
        r = Dpiv[ci]
        return {"policy": name, "mean": float(r.mean()), "median": float(r.median()),
                "worst": float(r.max()), "last10": float(r.iloc[-10:].mean()),
                "last5": float(r.iloc[-5:].mean())}

    rows_pol = [row_for((0.7, 0.3, 0.0), "cat70_lgb30"),
                row_for((1.0, 0.0, 0.0), "cat100"),
                row_for((0.6, 0.3, 0.1), "cat60_lgb30_gbdt10"),
                row_for((0.5, 0.3, 0.2), "cat50_lgb30_gbdt20"),
                row_for((0.4, 0.3, 0.3), "cat40_lgb30_gbdt30")]
    best_i = int(tab.iloc[0].name) if False else int(tab.index[0])
    best_combo = combos[best_i]
    rows_pol.append(row_for(best_combo, "grid_best(insample)"))

    # 滚动选权
    for K in [int(x) for x in args.ks.split(",")]:
        chosen = []
        for i in range(len(dates)):
            if i < K:
                ci = combos.index((0.7, 0.3, 0.0))
            else:
                ci = int(Dpiv.iloc[i - K:i].mean(axis=0).idxmin())
            chosen.append(ci)
        rmse = [float(Dpiv.iloc[i, chosen[i]]) for i in range(len(dates))]
        w_used = [combos[c] for c in chosen]
        rows_pol.append({"policy": f"roll{K}", "mean": float(np.mean(rmse)),
                         "median": float(np.median(rmse)), "worst": float(np.max(rmse)),
                         "last10": float(np.mean(rmse[-10:])), "last5": float(np.mean(rmse[-5:]))})
        print(f"  roll{K} 权重: " + ",".join(f"{w[0]:.2f}/{w[1]:.2f}/{w[2]:.2f}" for w in w_used))

    oracle = Dpiv.min(axis=1)
    rows_pol.append({"policy": "oracle_daily", "mean": float(oracle.mean()),
                     "median": float(oracle.median()), "worst": float(oracle.max()),
                     "last10": float(oracle.iloc[-10:].mean()), "last5": float(oracle.iloc[-5:].mean())})
    pol = pd.DataFrame(rows_pol)
    pol.round(4).to_csv(OUT / f"fusion3_policies_{tag}.csv", index=False, encoding="utf-8-sig")
    print("\n[策略对比]")
    print(pol.round(3).to_string(index=False))
    print(f"\nwritten {OUT}/fusion3_*_{tag}.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
