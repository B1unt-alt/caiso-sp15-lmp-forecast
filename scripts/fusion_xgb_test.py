#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""融合测试：在 CatBoost / LightGBM / GBDT 之外加入 XGBoost。

逐日重训 4 个组件（各 3 种子），保存预测后离线评估：
  - 单模型、等权、固定权重
  - Cat/LGB/XGB 三维网格（步长 0.05，231 组）
  - 4 维网格（步长 0.1，286 组）
  - 滚动选权（过去 7/10/14 天）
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
from xgboost import XGBRegressor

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
XGB = dict(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.9,
           colsample_bytree=0.9, reg_lambda=3.0, min_child_weight=5, n_jobs=2,
           tree_method="hist", random_state=42, verbosity=0)
GBDT = dict(n_estimators=200, learning_rate=0.05, max_depth=3, min_samples_leaf=20,
            subsample=1.0, loss="squared_error", random_state=42)
SEEDS = [42, 7, 2024]
FEATS = ["hour_ending", "month", "day", "weekday", "is_weekend", "is_holiday",
         "load_2da_mw", "load_7da_mw", "solar_dam_mw", "wind_dam_mw",
         "renewable_dam_mw", "residual_load_2da_mw", "timestamp_unix_s"]


def load_frame():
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
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    df = load_frame()
    days = df["operating_day"].to_numpy()
    test_days = sorted(d for d in pd.unique(days) if args.test_start <= d <= args.test_end)
    print(f"test days {len(test_days)}")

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
            xgbs = [XGBRegressor(**{**XGB, "random_state": s})
                    .fit(train[FEATS], train[TARGET]).predict(test[FEATS]) for s in SEEDS]
            gbds = [GradientBoostingRegressor(**{**GBDT, "random_state": s})
                    .fit(train[FEATS], train[TARGET]).predict(test[FEATS]) for s in SEEDS]
        for he, a, c, l, x, g in zip(test["hour_ending"], test[TARGET],
                                     np.mean(cats, 0), np.mean(lgbs, 0),
                                     np.mean(xgbs, 0), np.mean(gbds, 0)):
            rows.append({"operating_day": D, "hour_ending": int(he), "actual": float(a),
                         "cat": float(c), "lgb": float(l), "xgb": float(x), "gbdt": float(g)})
        print(f"  [{di}/{len(test_days)}] {D}")

    h = pd.DataFrame(rows)
    tag = f"{args.test_start}_to_{args.test_end}"
    h.to_csv(OUT / f"fusionxgb_hourly_{tag}.csv", index=False, encoding="utf-8-sig")
    dates = sorted(h.operating_day.unique())

    def daily_series(pred):
        e = pred - h.actual
        return (h.assign(e2=e ** 2).groupby("operating_day").e2.mean() ** 0.5).reindex(dates)

    def stats(name, pred):
        d = daily_series(pred)
        return {"policy": name, "mean": d.mean(), "median": d.median(), "worst": d.max(),
                "last10": d.iloc[-10:].mean(), "last5": d.iloc[-5:].mean(),
                "bias": float((pred - h.actual).mean())}

    pol = []
    for c in ("cat", "lgb", "xgb", "gbdt"):
        pol.append(stats(c, h[c]))
    pol.append(stats("equal3_cat_lgb_xgb", (h.cat + h.lgb + h.xgb) / 3))
    pol.append(stats("equal4", (h.cat + h.lgb + h.xgb + h.gbdt) / 4))
    pol.append(stats("cat70_lgb30", 0.7 * h.cat + 0.3 * h.lgb))
    pol.append(stats("cat60_lgb20_xgb20", 0.6 * h.cat + 0.2 * h.lgb + 0.2 * h.xgb))
    pol.append(stats("cat50_lgb20_xgb30", 0.5 * h.cat + 0.2 * h.lgb + 0.3 * h.xgb))
    pol.append(stats("cat70_lgb15_xgb15", 0.7 * h.cat + 0.15 * h.lgb + 0.15 * h.xgb))

    # Cat/LGB/XGB 网格
    combos3 = [(i / 20, j / 20, (20 - i - j) / 20) for i in range(21) for j in range(21 - i)]
    Dpiv = pd.DataFrame(index=dates, columns=range(len(combos3)), dtype=float)
    for ci, (w1, w2, w3) in enumerate(combos3):
        Dpiv[ci] = daily_series(w1 * h.cat + w2 * h.lgb + w3 * h.xgb).values
    tab3 = pd.DataFrame([{"w_cat": a, "w_lgb": b, "w_xgb": c, **{
        "mean": Dpiv[ci].mean(), "median": Dpiv[ci].median(), "worst": Dpiv[ci].max(),
        "last10": Dpiv[ci].iloc[-10:].mean(), "last5": Dpiv[ci].iloc[-5:].mean()}}
        for ci, (a, b, c) in enumerate(combos3)]).sort_values("mean")
    tab3.round(4).to_csv(OUT / f"fusionxgb_grid3_{tag}.csv", index=False, encoding="utf-8-sig")
    best3 = combos3[int(tab3.index[0])]
    pol.append(stats(f"grid3_best_{best3[0]:.2f}/{best3[1]:.2f}/{best3[2]:.2f}",
                     best3[0] * h.cat + best3[1] * h.lgb + best3[2] * h.xgb))

    # 4 维网格（步长 0.1）
    combos4 = []
    for i in range(11):
        for j in range(11 - i):
            for k in range(11 - i - j):
                combos4.append((i / 10, j / 10, k / 10, (10 - i - j - k) / 10))
    rows4 = []
    for (a, b, c, d) in combos4:
        p = a * h.cat + b * h.lgb + c * h.xgb + d * h.gbdt
        s = daily_series(p)
        rows4.append({"w_cat": a, "w_lgb": b, "w_xgb": c, "w_gbdt": d,
                      "mean": s.mean(), "median": s.median(), "worst": s.max(),
                      "last10": s.iloc[-10:].mean(), "last5": s.iloc[-5:].mean()})
    tab4 = pd.DataFrame(rows4).sort_values("mean")
    tab4.round(4).to_csv(OUT / f"fusionxgb_grid4_{tag}.csv", index=False, encoding="utf-8-sig")
    b4 = tab4.iloc[0]
    pol.append(stats(f"grid4_best_{b4.w_cat:.2f}/{b4.w_lgb:.2f}/{b4.w_xgb:.2f}/{b4.w_gbdt:.2f}",
                     b4.w_cat * h.cat + b4.w_lgb * h.lgb + b4.w_xgb * h.xgb + b4.w_gbdt * h.gbdt))

    # 滚动选权（3 维）
    for K in (7, 10, 14):
        chosen = []
        for i in range(len(dates)):
            if i < K:
                ci = combos3.index((0.7, 0.3, 0.0))
            else:
                ci = int(Dpiv.iloc[i - K:i].mean(axis=0).idxmin())
            chosen.append(ci)
        pred = pd.Series(0.0, index=h.index)
        for i, D in enumerate(dates):
            a, b, c = combos3[chosen[i]]
            mask = h.operating_day == D
            pred[mask] = a * h.loc[mask, "cat"] + b * h.loc[mask, "lgb"] + c * h.loc[mask, "xgb"]
        pol.append(stats(f"roll{K}", pred))

    s = pd.DataFrame(pol).sort_values("mean")
    s.round(4).to_csv(OUT / f"fusionxgb_policies_{tag}.csv", index=False, encoding="utf-8-sig")
    print("\n[单模型/固定权重/滚动] 日均 RMSE")
    print(s.round(3).to_string(index=False))
    print("\n[3 维网格前 10]")
    print(tab3.head(10).round(3).to_string(index=False))
    print("\n[4 维网格前 10]")
    print(tab4.head(10).round(3).to_string(index=False))
    print(f"\nwritten {OUT}/fusionxgb_*_{tag}.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
