#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""12-03 训练窗口对比：现行 2026-09 起 vs 一年（含 2025-12）vs 全历史。

从宽表重建 14 列生产面板（先与生产面板逐值核对），再用影子口径
（3 种子 70% CatBoost + 30% LGB）训练并预测 2026-12-03。
校准沿用现行 12-03 的 HE15/16 校正量，便于隔离「训练窗口」的影响。
"""
from __future__ import annotations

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
OUT = ROOT / "outputs" / "catboost_rolling"
LA = ZoneInfo("America/Los_Angeles")
TARGET = "lmp_dam_usd_mwh"
TARGET_DAY = "2026-12-03"

CAT = dict(iterations=600, depth=4, learning_rate=0.08, l2_leaf_reg=3, rsm=1.0,
           loss_function="RMSE", random_seed=42, verbose=0, thread_count=2,
           allow_writing_files=False)
LGB = dict(objective="regression", n_estimators=200, learning_rate=0.05, max_depth=3,
           num_leaves=8, min_child_samples=20, random_state=42, n_jobs=2,
           deterministic=True, force_col_wise=True, verbosity=-1)
SEEDS = [42, 7, 2024]
W_CAT = 0.7

VARIANTS = {
    "current_2026-09-01": "2026-09-01",
    "year_2025-12-01": "2025-12-01",
    "year_2025-12-03": "2025-12-03",
    "all_2024-01-01": "2024-01-01",
}


def build_panel_from_wide() -> pd.DataFrame:
    w = pd.read_csv(WIDE)
    p = pd.DataFrame({
        "hour_ending": w["hour_ending"].astype(int),
        "interval_start_local": w["interval_start_local"],
        "month": w["month"].astype(int),
        "day": w["dom"].astype(int),
        "weekday": w["weekday"].astype(int),
        "is_weekend": w["is_weekend"].astype(int),
        "is_holiday": w["is_holiday"].astype(int),
        "load_2da_mw": w["load_2da_mw"],
        "load_7da_mw": w["load_7da_mw"],
        "solar_dam_mw": w["solar_dam_mw"],
        "wind_dam_mw": w["wind_dam_mw"],
        "renewable_dam_mw": w["ren_dam_mw"],
        "residual_load_2da_mw": w["residual_load_2da_mw"],
        TARGET: w["da_lmp"],
    })
    p["operating_day"] = pd.to_datetime(p["interval_start_local"], utc=True) \
        .dt.tz_convert(LA).dt.strftime("%Y-%m-%d")
    return p


def verify(panel: pd.DataFrame, prod: pd.DataFrame) -> None:
    a = panel[(panel.operating_day >= "2026-09-01") & (panel.operating_day <= "2026-12-02")].copy()
    b = prod.copy()
    b["operating_day"] = pd.to_datetime(b["interval_start_local"], utc=True) \
        .dt.tz_convert(LA).dt.strftime("%Y-%m-%d")
    m = a.merge(b, on=["operating_day", "hour_ending"], suffixes=("_w", "_p"))
    cols = ["month", "day", "weekday", "is_weekend", "is_holiday", "load_2da_mw",
            "load_7da_mw", "solar_dam_mw", "wind_dam_mw", "renewable_dam_mw",
            "residual_load_2da_mw", TARGET]
    print(f"verify overlap rows {len(m)}")
    for c in cols:
        if c in ("is_holiday",):
            diff = int((m[c + "_w"].astype(int) != m[c + "_p"].astype(int)).sum())
            print(f"  {c}: mismatches {diff}")
        else:
            d = np.nanmax(np.abs(m[c + "_w"] - m[c + "_p"]))
            print(f"  {c}: max abs diff {d:.6g}")


def fit_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    feats = ["hour_ending", "month", "day", "weekday", "is_weekend", "is_holiday",
             "load_2da_mw", "load_7da_mw", "solar_dam_mw", "wind_dam_mw",
             "renewable_dam_mw", "residual_load_2da_mw", "timestamp_unix_s"]
    tr, te = train.copy(), test.copy()
    med = tr[feats].median()
    tr[feats] = tr[feats].fillna(med).fillna(0.0)
    te[feats] = te[feats].fillna(med).fillna(0.0)
    with threadpool_limits(limits=1, user_api="blas"):
        cats = [CatBoostRegressor(**{**CAT, "random_seed": s})
                .fit(tr[feats], tr[TARGET]).predict(te[feats]) for s in SEEDS]
        lgbs = [LGBMRegressor(**{**LGB, "random_state": s})
                .fit(tr[feats], tr[TARGET]).predict(te[feats]) for s in SEEDS]
    return W_CAT * np.mean(cats, axis=0) + (1 - W_CAT) * np.mean(lgbs, axis=0)


def main() -> int:
    panel = build_panel_from_wide()
    prod = pd.read_csv(PANEL, encoding="utf-8-sig")
    verify(panel, prod)

    local = pd.to_datetime(panel["interval_start_local"], utc=True).dt.tz_convert(LA)
    panel["timestamp_unix_s"] = local.map(lambda t: np.nan if pd.isna(t) else int(t.timestamp()))
    test = panel[panel.operating_day == TARGET_DAY].sort_values("hour_ending")
    print(f"target rows {len(test)}")

    # 现行 12-03 校准量（pred - pred_cal 即校正量）
    cur = pd.read_csv(OUT / "影子校准预测_2026-12-03.csv")
    corr = {int(h): float(p - c) for h, p, c in zip(cur.hour_ending, cur.pred, cur.pred_cal)}
    print("current corrections:", {k: round(v, 3) for k, v in corr.items() if abs(v) > 1e-6})

    rows = []
    for name, start in VARIANTS.items():
        tr = panel[(panel.operating_day >= start) & (panel.operating_day < TARGET_DAY)
                   & np.isfinite(panel[TARGET])]
        pred = fit_predict(tr, test)
        d = test[["operating_day", "hour_ending"]].copy()
        d["pred"] = pred
        d["pred_cal"] = [p - corr.get(h, 0.0) for p, h in zip(pred, d.hour_ending)]
        d["variant"] = name
        rows.append(d)
        def blk(col):
            return {b: round(float(d[d.hour_ending.between(a, z)][col].mean()), 2)
                    for b, a, z in (("早", 1, 8), ("午", 9, 16), ("晚", 17, 24))}
        print(f"\n{name}: train {len(tr)} rows / {tr.operating_day.nunique()} days")
        print(f"  raw mean {pred.mean():.2f}  cal mean {d.pred_cal.mean():.2f}")
        print(f"  raw blocks {blk('pred')}  cal blocks {blk('pred_cal')}")

    out = pd.concat(rows, ignore_index=True)
    out.to_csv(OUT / "训练窗口对比_2026-12-03.csv", index=False, encoding="utf-8-sig")
    piv = out.pivot(index="hour_ending", columns="variant", values="pred_cal").round(2)
    print("\n[校准后逐时]")
    print(piv.to_string())
    print(f"\nwritten {OUT}/训练窗口对比_2026-12-03.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
