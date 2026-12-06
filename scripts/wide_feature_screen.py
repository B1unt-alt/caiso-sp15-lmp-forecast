#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""全量宽表可用性 + 增量有用性筛查。

可用性分档（运行日 D 的预测截止 = PT D-1 10:00）：
  direct : D 日当天截止前已发布 —— 日历、load_2da/7da、SP15 风光 DAM、load_dam（09:00）、outage
  lag1   : 用 D-1 的同小时值（DAM 批次，D-2 13:00 已出清）—— DA LMP/分量、ATC、AS、SLRS
  lag2   : 用 D-2 的同小时值（RT/actual 批次，D-2 全天已知）
  unusable: Outlook（历史快照缺失，无法构造 as-of）

产出：
  outputs/feature_analysis/wide_availability.csv     每列分档
  outputs/feature_analysis/wide_lag_corr.csv         滞后列与目标的相关（全体/日内/日级）
  outputs/feature_analysis/wide_ablation_*.csv       增量消融

用法：
  python scripts/wide_feature_screen.py --test-start 2026-11-03 --test-end 2026-12-02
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
SEEDS = [42]          # 筛查阶段单种子；赢家再用 3 种子复验
W_CAT = 0.7

DIRECT = ["month", "dom", "weekday", "is_weekend", "is_holiday",
          "load_2da_mw", "load_7da_mw", "solar_dam_mw", "wind_dam_mw", "ren_dam_mw",
          "load_dam_mw", "outage_n", "outage_curtailed_mw",
          "residual_load_dam_mw", "residual_load_2da_mw"]
LAG1 = ["da_lmp", "da_energy", "da_congestion", "da_loss", "da_ghg",
        "atc_mean_mw", "atc_min_mw", "atc_max_mw", "atc_n",
        "atc_CISO_NET_IMPORT_ITC", "atc_CISO_NET_EXPORT_ITC",
        "atc_ELDORADO_ITC", "atc_IID_SCE_ITC", "atc_PALOVRDE_ITC",
        "atc_SYLMAR_AC_ITC", "atc_IID_SDGE_ITC",
        "as_req_RU_mw", "as_req_RD_mw", "as_req_SR_mw", "as_req_NR_mw",
        "as_price_RU_usd", "as_price_RD_usd", "as_price_SR_usd", "as_price_NR_usd",
        "as_procured_RU_mw", "as_procured_RD_mw", "as_procured_SR_mw", "as_procured_NR_mw",
        "slrs_export_mw", "slrs_generation_mw", "slrs_import_mw", "slrs_load_mw"]
LAG2 = ["da_rt_spread", "rt_lmp_mean", "rt_lmp_min", "rt_lmp_max", "rt_lmp_std", "rt_n",
        "rt_energy_mean", "rt_congestion_mean", "rt_loss_mean",
        "load_rtm_mw", "load_actual_mw",
        "solar_actual_mw", "wind_actual_mw", "ren_actual_mw",
        "solar_hasp_mw", "wind_hasp_mw", "ren_hasp_mw",
        "solar_rtpd_mw", "wind_rtpd_mw", "ren_rtpd_mw",
        "solar_rtd_mw", "wind_rtd_mw", "ren_rtd_mw"]
OUTLOOK = [c for c in pd.read_csv(WIDE, nrows=1).columns if c.startswith("outlook_")]

ARMS = {
    "base": [],
    "direct_loaddam": ["load_dam_mw"],
    "direct_outage": ["outage_n", "outage_curtailed_mw"],
    "lag1_dalmp": ["da_lmp_lag1"],
    "lag1_daparts": ["da_energy_lag1", "da_congestion_lag1", "da_loss_lag1", "da_ghg_lag1"],
    "lag1_atc": ["atc_mean_mw_lag1", "atc_min_mw_lag1", "atc_max_mw_lag1", "atc_n_lag1"],
    "lag1_as": ["as_req_RU_mw_lag1", "as_req_RD_mw_lag1", "as_req_SR_mw_lag1", "as_req_NR_mw_lag1",
                "as_price_RU_usd_lag1", "as_price_RD_usd_lag1", "as_price_SR_usd_lag1", "as_price_NR_usd_lag1"],
    "lag1_slrs": ["slrs_export_mw_lag1", "slrs_generation_mw_lag1", "slrs_import_mw_lag1", "slrs_load_mw_lag1"],
    "lag2_rt": ["rt_lmp_mean_lag2", "rt_lmp_min_lag2", "rt_lmp_max_lag2", "rt_lmp_std_lag2",
                "rt_congestion_mean_lag2", "rt_energy_mean_lag2"],
    "lag2_actual": ["load_actual_mw_lag2", "ren_actual_mw_lag2", "solar_actual_mw_lag2", "wind_actual_mw_lag2"],
}


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    panel = pd.read_csv(PANEL, encoding="utf-8-sig")
    local = pd.to_datetime(panel[TIME], utc=True).dt.tz_convert(LA)
    panel["operating_day"] = local.dt.strftime("%Y-%m-%d")
    w = pd.read_csv(WIDE)
    w["operating_day"] = w["operating_day"].astype(str)
    return panel, w


def build_feature_table(w: pd.DataFrame) -> pd.DataFrame:
    """day×HE 的特征表：direct + lag1 + lag2。"""
    keys = ["operating_day", "hour_ending"]
    base = w[keys + ["da_lmp"]].copy()
    base = base.rename(columns={"da_lmp": "target"})

    direct = w[keys + [c for c in DIRECT if c in w.columns]].copy()
    for c in ("outage_n", "outage_curtailed_mw"):
        if c in direct.columns:
            direct[c] = direct[c].fillna(0.0)   # 无记录 = 0，不是缺失
    base = base.merge(direct, on=keys, how="left")

    for src, suffix in ((LAG1, "lag1"), (LAG2, "lag2")):
        cols = [c for c in src if c in w.columns]
        lag = w[keys + cols].copy()
        d = pd.to_datetime(lag["operating_day"]) + pd.Timedelta(days=1 if suffix == "lag1" else 2)
        lag["operating_day"] = d.dt.strftime("%Y-%m-%d")
        lag = lag.rename(columns={c: f"{c}_{suffix}" for c in cols})
        base = base.merge(lag, on=keys, how="left")
    return base


def correlations(panel: pd.DataFrame, feats: pd.DataFrame) -> None:
    df = panel.merge(feats, on=["operating_day", "hour_ending"], how="left", suffixes=("", "_f"))
    y = df[TARGET]
    cands = [c for c in feats.columns if c not in ("operating_day", "hour_ending", "target")
             and df[c].notna().sum() > 200]
    within_day = df.groupby("operating_day")[cands].transform("mean")
    ywd = y - df.groupby("operating_day")[TARGET].transform("mean")
    daily = df.groupby("operating_day").agg({TARGET: "mean", **{c: "mean" for c in cands}})
    rows = []
    for c in cands:
        x = df[c]
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 200:
            continue
        rows.append({
            "feature": c,
            "corr_all": float(np.corrcoef(x[ok], y[ok])[0, 1]),
            "corr_within_day": float(np.corrcoef((x - within_day[c])[ok], ywd[ok])[0, 1]),
            "corr_daily": float(np.corrcoef(daily[c].dropna(), daily.loc[daily[c].notna(), TARGET])[0, 1])
            if daily[c].notna().sum() > 10 else np.nan,
            "n": int(ok.sum()),
        })
    tab = pd.DataFrame(rows)
    tab["abs_all"] = tab.corr_all.abs()
    tab = tab.sort_values("abs_all", ascending=False).drop(columns="abs_all")
    tab.round(4).to_csv(OUT / "wide_lag_corr.csv", index=False, encoding="utf-8-sig")
    print("\n[wide] 与目标相关（前 20，按 |corr_all|）")
    print(tab.head(20).round(3).to_string(index=False))


def run_ablation(panel: pd.DataFrame, feats: pd.DataFrame, t0: str, t1: str) -> None:
    overlap = [c for c in feats.columns
               if c in panel.columns and c not in ("operating_day", "hour_ending")]
    feats = feats.drop(columns=overlap, errors="ignore")
    df = panel.merge(feats, on=["operating_day", "hour_ending"], how="left")
    local = pd.to_datetime(df[TIME], utc=True).dt.tz_convert(LA)
    df["timestamp_unix_s"] = local.map(lambda t: np.nan if pd.isna(t) else int(t.timestamp()))
    base_feats = ["hour_ending", "month", "day", "weekday", "is_weekend", "is_holiday",
                  "load_2da_mw", "load_7da_mw", "solar_dam_mw", "wind_dam_mw",
                  "renewable_dam_mw", "residual_load_2da_mw", "timestamp_unix_s"]
    days = df["operating_day"].to_numpy()
    test_days = sorted(d for d in pd.unique(days) if t0 <= d <= t1)
    rows = []
    for di, D in enumerate(test_days, 1):
        for arm, extra in ARMS.items():
            fs = base_feats + extra
            tr = (days >= TRAIN_START) & (days < D) & np.isfinite(df[TARGET])
            te = (days == D)
            train, test = df[tr].copy(), df[te].copy()
            # 缺失特征用训练集中位数填补，保证每个臂每天都是 24 行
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
    h.to_csv(OUT / f"wide_ablation_hourly_{tag}.csv", index=False, encoding="utf-8-sig")
    daily.to_csv(OUT / f"wide_ablation_daily_{tag}.csv", index=False, encoding="utf-8-sig")
    summ.round(4).to_csv(OUT / f"wide_ablation_summary_{tag}.csv", index=False, encoding="utf-8-sig")
    print("\n[宽表增量消融] 日均 RMSE（单种子）")
    print(summ.round(3).to_string(index=False))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-start", default="2026-11-03")
    ap.add_argument("--test-end", default="2026-12-02")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    panel, w = load_data()
    print(f"panel {panel.shape}  wide {w.shape}")

    avail = []
    for c in w.columns:
        if c in ("operating_day", "hour_ending", "interval_start_local", "is_feature_only"):
            continue
        if c in DIRECT:
            cls = "direct"
        elif c in LAG1:
            cls = "lag1"
        elif c in LAG2:
            cls = "lag2"
        elif c in OUTLOOK or c.startswith("outlook_"):
            cls = "unusable(outlook)"
        else:
            cls = "other"
        avail.append({"column": c, "class": cls})
    pd.DataFrame(avail).to_csv(OUT / "wide_availability.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(avail).groupby("class").size().to_string())

    feats = build_feature_table(w)
    correlations(panel, feats)
    run_ablation(panel, feats, args.test_start, args.test_end)
    print(f"\nwritten {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
