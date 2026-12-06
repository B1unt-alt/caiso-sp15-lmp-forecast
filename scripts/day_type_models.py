#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""按日类型分模型：每个类型单独训练一个影子模型。

类型必须截止前可判定（用 D 日的日前负荷/风光 DAM）：
  res2     ：按 D 日 24h 平均残余负荷，中位数二分
  res3     ：按 D 日 24h 平均残余负荷，三分位
  midres3  ：按 D 日 HE10–15 平均残余负荷，三分位
  dow      ：假日 / 周末 / 工作日

阈值只用 D 之前的训练日计算；若某类型训练日不足 MIN_DAYS，回退到全量训练。
对照 base = 单模型全量训练。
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
MIN_DAYS = 10

CAT = dict(iterations=600, depth=4, learning_rate=0.08, l2_leaf_reg=3, rsm=1.0,
           loss_function="RMSE", random_seed=42, verbose=0, thread_count=2,
           allow_writing_files=False)
LGB = dict(objective="regression", n_estimators=200, learning_rate=0.05, max_depth=3,
           num_leaves=8, min_child_samples=20, random_state=42, n_jobs=2,
           deterministic=True, force_col_wise=True, verbosity=-1)
SEEDS = [42]
W_CAT = 0.7

FEATS = ["hour_ending", "month", "day", "weekday", "is_weekend", "is_holiday",
         "load_2da_mw", "load_7da_mw", "solar_dam_mw", "wind_dam_mw",
         "renewable_dam_mw", "residual_load_2da_mw", "timestamp_unix_s"]

ARMS = ["base", "res2", "res3", "midres3", "dow"]


def load_frame() -> pd.DataFrame:
    panel = pd.read_csv(PANEL, encoding="utf-8-sig")
    local = pd.to_datetime(panel[TIME], utc=True).dt.tz_convert(LA)
    df = panel.drop(columns=[TIME]).apply(pd.to_numeric, errors="coerce")
    df["timestamp_unix_s"] = local.map(lambda t: np.nan if pd.isna(t) else int(t.timestamp()))
    df["operating_day"] = local.dt.strftime("%Y-%m-%d")
    return df


def day_summaries(frame: pd.DataFrame) -> pd.DataFrame:
    g = frame.groupby("operating_day")
    res = g["residual_load_2da_mw"].mean()
    mid = (frame[frame.hour_ending.between(10, 15)]
           .groupby("operating_day")["residual_load_2da_mw"].mean())
    return pd.DataFrame({"res_mean": res, "res_mid": mid})


def day_type_map(summary: pd.DataFrame, arm: str, train_days: list[str]) -> pd.Series | None:
    """返回 日 -> 类型；dow 用日历列，res* 用训练日阈值。"""
    if arm == "dow":
        return None  # 由调用方按 is_holiday/is_weekend 处理
    n_bins, col = {"res2": (2, "res_mean"), "res3": (3, "res_mean"),
                   "midres3": (3, "res_mid")}[arm]
    vals = summary.loc[summary.index.isin(train_days), col].dropna()
    if len(vals) < n_bins * 3:
        return None
    qs = np.quantile(vals, np.linspace(0, 1, n_bins + 1)[1:-1])
    return summary[col].map(lambda v: int(np.searchsorted(qs, v)))


def prepare(df: pd.DataFrame, D: str):
    days = df["operating_day"].to_numpy()
    tr = (days >= TRAIN_START) & (days < D) & np.isfinite(df[TARGET])
    te = days == D
    train, test = df[tr].copy(), df[te].copy()
    med = train[FEATS].median()
    train[FEATS] = train[FEATS].fillna(med).fillna(0.0)
    test[FEATS] = test[FEATS].fillna(med).fillna(0.0)
    return train, test


def fit_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    with threadpool_limits(limits=1, user_api="blas"):
        c = [CatBoostRegressor(**{**CAT, "random_seed": s}).fit(train[FEATS], train[TARGET]).predict(test[FEATS]) for s in SEEDS]
        l = [LGBMRegressor(**{**LGB, "random_state": s}).fit(train[FEATS], train[TARGET]).predict(test[FEATS]) for s in SEEDS]
    return W_CAT * np.mean(c, axis=0) + (1 - W_CAT) * np.mean(l, axis=0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-start", default="2026-11-03")
    ap.add_argument("--test-end", default="2026-12-02")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    df = load_frame()
    days = df["operating_day"].to_numpy()
    test_days = sorted(d for d in pd.unique(days) if args.test_start <= d <= args.test_end)
    print(f"test days {len(test_days)}  seeds {SEEDS}  min_days/type {MIN_DAYS}")

    rows = []
    info = []
    for di, D in enumerate(test_days, 1):
        train, test = prepare(df, D)
        train_days = sorted(train["operating_day"].unique())
        summ = day_summaries(train)
        d_summ = day_summaries(df[days == D])
        for arm in ARMS:
            if arm == "base":
                sub, kind = train, "all"
            elif arm == "dow":
                is_hol = bool((df.loc[days == D, "is_holiday"] == 1).iloc[0])
                is_we = bool((df.loc[days == D, "is_weekend"] == 1).iloc[0])
                if is_hol:
                    mask_tr, kind = train["is_holiday"] == 1, "holiday"
                elif is_we:
                    mask_tr, kind = (train["is_weekend"] == 1) & (train["is_holiday"] == 0), "weekend"
                else:
                    mask_tr, kind = train["is_weekend"] == 0, "weekday"
                sub = train[mask_tr]
                if sub["operating_day"].nunique() < MIN_DAYS:
                    sub, kind = train, "fallback"
            else:
                tmap = day_type_map(summ, arm, train_days)
                if tmap is None:
                    sub, kind = train, "fallback"
                else:
                    # D 的类型
                    col = {"res2": "res_mean", "res3": "res_mean", "midres3": "res_mid"}[arm]
                    n_bins = 2 if arm == "res2" else 3
                    vals = summ.loc[summ.index.isin(train_days), col].dropna()
                    qs = np.quantile(vals, np.linspace(0, 1, n_bins + 1)[1:-1])
                    dv = d_summ[col].iloc[0]
                    t = int(np.searchsorted(qs, dv))
                    sub = train[train["operating_day"].map(tmap) == t]
                    kind = f"type{t}"
                    if sub["operating_day"].nunique() < MIN_DAYS:
                        sub, kind = train, "fallback"
            pred = fit_predict(sub, test)
            for he, a, p in zip(test["hour_ending"], test[TARGET], pred):
                rows.append({"operating_day": D, "hour_ending": int(he), "arm": arm,
                             "actual": float(a), "pred": float(p)})
            info.append({"operating_day": D, "arm": arm, "kind": kind,
                         "n_train_days": int(sub["operating_day"].nunique())})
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
        ii = pd.DataFrame(info)
        ii = ii[ii.arm == arm]
        summ.append({"arm": arm, "daily_rmse_mean": d.rmse.mean(),
                     "pooled_rmse": float(np.sqrt((g.err ** 2).mean())),
                     "mae": float(g.err.abs().mean()), "bias": float(g.err.mean()),
                     "worst": d.rmse.max(),
                     "mean_train_days": ii.n_train_days.mean(),
                     "fallback_days": int((ii.kind == "fallback").sum())})
    summ = pd.DataFrame(summ)
    base_d = daily[daily.arm == "base"].set_index("operating_day").rmse
    summ["vs_base"] = summ.daily_rmse_mean - float(base_d.mean())
    summ["wins"] = [int((daily[daily.arm == a].set_index("operating_day").rmse < base_d).sum()) for a in summ.arm]
    summ = summ.sort_values("daily_rmse_mean")

    tag = f"{args.test_start}_to_{args.test_end}"
    h.to_csv(OUT / f"daytype_hourly_{tag}.csv", index=False, encoding="utf-8-sig")
    daily.to_csv(OUT / f"daytype_daily_{tag}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(info).to_csv(OUT / f"daytype_info_{tag}.csv", index=False, encoding="utf-8-sig")
    summ.round(4).to_csv(OUT / f"daytype_summary_{tag}.csv", index=False, encoding="utf-8-sig")
    print("\n[按日类型分模型] 日均 RMSE（单种子）")
    print(summ.round(3).to_string(index=False))
    print(f"\nwritten {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
