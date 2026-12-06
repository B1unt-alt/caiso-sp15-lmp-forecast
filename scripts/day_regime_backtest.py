#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""日级 regime 特征回测：每个运行日共用一组日级量。

可用性口径（截止 = PT D-1 10:00）：
  d1_*  : 用 D-1 全天的日前量（DAM 批次，D-2 13:00 已出清）——安全
  d2_*  : 用 D-2 全天的 RT/实际量（D-2 在 D-1 00:00 前结束）——安全
  roll7_*: D-7 ~ D-1 的日均滚动（只用日前量）——安全

对照：base 13 列（含 timestamp 趋势项）。单种子滚动 30 天，赢家再 3 种子复验。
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
WIDE = ROOT / "data_raw" / "combined" / "master_wide_hourly.csv.gz"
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
SEEDS = [42]
W_CAT = 0.7

ARMS = {
    "base": [],
    "reg_dalmp_d1": ["d1_da_lmp_mean", "d1_da_lmp_max", "d1_da_lmp_min"],
    "reg_parts_d1": ["d1_da_energy_mean", "d1_da_congestion_mean", "d1_da_ghg_mean"],
    "reg_as_slrs_d1": ["d1_as_req_RD_mean", "d1_as_procured_RD_mean", "d1_slrs_load_mean"],
    "reg_atc_d1": ["d1_atc_mean", "d1_atc_min"],
    "reg_rt_d2": ["d2_rt_lmp_mean", "d2_rt_lmp_max", "d2_rt_congestion_mean"],
    "reg_actual_d2": ["d2_load_actual_mean", "d2_ren_actual_mean"],
    "reg_ghg7": ["roll7_da_ghg", "roll7_da_congestion"],
    "reg_lite_all": ["d1_da_lmp_mean", "d1_da_ghg_mean", "d1_as_procured_RD_mean", "roll7_da_ghg"],
}


def build_day_features(w: pd.DataFrame) -> pd.DataFrame:
    w = w.copy()
    w["operating_day"] = w["operating_day"].astype(str)
    g = w.groupby("operating_day")
    da = g[["da_lmp", "da_energy", "da_congestion", "da_loss", "da_ghg",
            "atc_mean_mw", "atc_min_mw", "as_req_RD_mw", "as_procured_RD_mw",
            "slrs_load_mw"]].mean().rename(columns={
        "da_lmp": "da_lmp_mean", "da_energy": "da_energy_mean",
        "da_congestion": "da_congestion_mean", "da_loss": "da_loss_mean",
        "da_ghg": "da_ghg_mean", "atc_mean_mw": "atc_mean", "atc_min_mw": "atc_min",
        "as_req_RD_mw": "as_req_RD_mean", "as_procured_RD_mw": "as_procured_RD_mean",
        "slrs_load_mw": "slrs_load_mean"})
    da["da_lmp_max"] = g["da_lmp"].max()
    da["da_lmp_min"] = g["da_lmp"].min()
    rt = g[["rt_lmp_mean", "rt_lmp_max", "rt_congestion_mean"]].mean().rename(
        columns={"rt_lmp_mean": "rt_lmp_mean", "rt_lmp_max": "rt_lmp_max",
                 "rt_congestion_mean": "rt_congestion_mean"})
    act = g[["load_actual_mw", "ren_actual_mw"]].mean().rename(
        columns={"load_actual_mw": "load_actual_mean", "ren_actual_mw": "ren_actual_mean"})

    day = da.join(rt, how="outer").join(act, how="outer").sort_index()
    day.index = pd.to_datetime(day.index) + pd.Timedelta(hours=0)
    day = day.sort_index()

    out = pd.DataFrame(index=day.index)
    for c in ["da_lmp_mean", "da_lmp_max", "da_lmp_min", "da_energy_mean", "da_congestion_mean",
              "da_loss_mean", "da_ghg_mean", "atc_mean", "atc_min", "as_req_RD_mean",
              "as_procured_RD_mean", "slrs_load_mean"]:
        out["d1_" + c] = day[c].shift(1)
    for c in ["rt_lmp_mean", "rt_lmp_max", "rt_congestion_mean", "load_actual_mean", "ren_actual_mean"]:
        out["d2_" + c] = day[c].shift(2)
    out["roll7_da_ghg"] = day["da_ghg_mean"].rolling(7, min_periods=4).mean().shift(1)
    out["roll7_da_congestion"] = day["da_congestion_mean"].rolling(7, min_periods=4).mean().shift(1)
    out.index = out.index.strftime("%Y-%m-%d")
    out.index.name = "operating_day"
    return out.reset_index()


def run(df: pd.DataFrame, t0: str, t1: str) -> None:
    days = df["operating_day"].to_numpy()
    test_days = sorted(d for d in pd.unique(days) if t0 <= d <= t1)
    base_feats = ["hour_ending", "month", "day", "weekday", "is_weekend", "is_holiday",
                  "load_2da_mw", "load_7da_mw", "solar_dam_mw", "wind_dam_mw",
                  "renewable_dam_mw", "residual_load_2da_mw", "timestamp_unix_s"]
    rows = []
    for di, D in enumerate(test_days, 1):
        for arm, extra in ARMS.items():
            fs = base_feats + extra
            tr = (days >= TRAIN_START) & (days < D) & np.isfinite(df[TARGET])
            te = days == D
            train, test = df[tr].copy(), df[te].copy()
            med = train[fs].median()
            train[fs] = train[fs].fillna(med).fillna(0.0)
            test[fs] = test[fs].fillna(med).fillna(0.0)
            with threadpool_limits(limits=1, user_api="blas"):
                c = [CatBoostRegressor(**{**CAT, "random_seed": s}).fit(train[fs], train[TARGET]).predict(test[fs]) for s in SEEDS]
                l = [LGBMRegressor(**{**LGB, "random_state": s}).fit(train[fs], train[TARGET]).predict(test[fs]) for s in SEEDS]
            pred = W_CAT * np.mean(c, axis=0) + (1 - W_CAT) * np.mean(l, axis=0)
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
    for arm in ARMS:
        g = h[h.arm == arm]
        d = daily[daily.arm == arm]
        summ.append({"arm": arm, "extra": ",".join(ARMS[arm]) or "-",
                     "daily_rmse_mean": d.rmse.mean(), "pooled_rmse": float(np.sqrt((g.err ** 2).mean())),
                     "mae": float(g.err.abs().mean()), "bias": float(g.err.mean()),
                     "worst": d.rmse.max()})
    summ = pd.DataFrame(summ)
    base_d = daily[daily.arm == "base"].set_index("operating_day").rmse
    summ["vs_base"] = summ.daily_rmse_mean - float(base_d.mean())
    summ["wins"] = [int((daily[daily.arm == a].set_index("operating_day").rmse < base_d).sum()) for a in summ.arm]
    summ = summ.sort_values("daily_rmse_mean")

    tag = f"{t0}_to_{t1}"
    h.to_csv(OUT / f"regime_hourly_{tag}.csv", index=False, encoding="utf-8-sig")
    daily.to_csv(OUT / f"regime_daily_{tag}.csv", index=False, encoding="utf-8-sig")
    summ.round(4).to_csv(OUT / f"regime_summary_{tag}.csv", index=False, encoding="utf-8-sig")
    print("\n[日级 regime 消融] 日均 RMSE（单种子）")
    print(summ.round(3).to_string(index=False))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-start", default="2026-11-03")
    ap.add_argument("--test-end", default="2026-12-02")
    args = ap.parse_args()

    panel = pd.read_csv(PANEL, encoding="utf-8-sig")
    local = pd.to_datetime(panel[TIME], utc=True).dt.tz_convert(LA)
    panel["operating_day"] = local.dt.strftime("%Y-%m-%d")
    panel["timestamp_unix_s"] = local.map(lambda t: np.nan if pd.isna(t) else int(t.timestamp()))

    w = pd.read_csv(WIDE)
    dayf = build_day_features(w)

    df = panel.merge(dayf, on="operating_day", how="left")
    print(f"panel {panel.shape}  day features {dayf.shape[1]-1}")

    # 日级相关（仅报告）
    dd = df.groupby("operating_day").agg({"lmp_dam_usd_mwh": "mean",
                                          **{c: "mean" for c in dayf.columns if c != "operating_day"}})
    corr = []
    for c in dayf.columns:
        if c == "operating_day":
            continue
        ok = dd[c].notna()
        if ok.sum() > 10:
            corr.append({"feature": c, "daily_corr": float(np.corrcoef(dd.loc[ok, c], dd.loc[ok, TARGET])[0, 1]),
                         "n": int(ok.sum())})
    corr = pd.DataFrame(corr).sort_values("daily_corr", key=lambda s: s.abs(), ascending=False)
    corr.round(4).to_csv(OUT / "regime_daily_corr.csv", index=False, encoding="utf-8-sig")
    print("\n[日级特征 vs 日均价] 相关（前 12，按 |corr|）")
    print(corr.head(12).round(3).to_string(index=False))

    run(df, args.test_start, args.test_end)
    print(f"\nwritten {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
