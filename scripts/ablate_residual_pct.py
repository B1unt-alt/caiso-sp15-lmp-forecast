#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""日内净负荷百分位特征消融。

res_pct = 当日 residual_load_2da_mw 的升序名次 / 当日小时数（并列取平均名次）。
例如 0.95 表示该小时净负荷处于当天最高约 5%。

对比 base13（生产 13 特征）与 base13 + res_pct，逐日滚动（训练 >= 2026-09-01），
报告 2026-10-20 ~ 12-03、近 14 天、近 7 天的日均 RMSE。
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
PANEL = ROOT / "data_raw" / "panel" / "面板回归-最终确定版本 (2)(2).csv"
OUT = ROOT / "outputs" / "feature_analysis"
LA = ZoneInfo("America/Los_Angeles")
TARGET = "lmp_dam_usd_mwh"
TRAIN_START = "2026-09-01"
TEST_START = "2026-10-20"
TEST_END = "2026-12-03"

CAT = dict(iterations=600, depth=4, learning_rate=0.08, l2_leaf_reg=3, rsm=1.0,
           loss_function="RMSE", random_seed=42, verbose=0, thread_count=2,
           allow_writing_files=False)
LGB = dict(objective="regression", n_estimators=200, learning_rate=0.05, max_depth=3,
           num_leaves=8, min_child_samples=20, random_state=42, n_jobs=2,
           deterministic=True, force_col_wise=True, verbosity=-1)
SEEDS = [42, 7, 2024]
W_CAT = 0.7

BASE = ["hour_ending", "month", "day", "weekday", "is_weekend", "is_holiday",
        "load_2da_mw", "load_7da_mw", "solar_dam_mw", "wind_dam_mw",
        "renewable_dam_mw", "residual_load_2da_mw", "timestamp_unix_s"]


def load_panel() -> pd.DataFrame:
    p = pd.read_csv(PANEL, encoding="utf-8-sig")
    local = pd.to_datetime(p["interval_start_local"], utc=True).dt.tz_convert(LA)
    p["operating_day"] = local.dt.strftime("%Y-%m-%d")
    p["timestamp_unix_s"] = local.map(lambda t: np.nan if pd.isna(t) else int(t.timestamp()))
    g = p.groupby("operating_day")["residual_load_2da_mw"]
    p["res_pct"] = g.rank(method="average") / g.transform("count")
    return p


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, feats: list[str]) -> np.ndarray:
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
    p = load_panel()
    # 存实验面板（不动生产面板）
    cols = ["hour_ending", "interval_start_local", "month", "day", "weekday",
            "is_weekend", "is_holiday", "load_2da_mw", "load_7da_mw", "solar_dam_mw",
            "wind_dam_mw", "renewable_dam_mw", "residual_load_2da_mw", "res_pct", TARGET]
    exp = p[cols].copy()
    exp.to_csv(ROOT / "data_raw" / "panel" / "面板回归_含日内净负荷百分位_2026.csv",
               index=False, encoding="utf-8-sig")
    print("res_pct range", round(p.res_pct.min(), 4), round(p.res_pct.max(), 4),
          "n", p.res_pct.notna().sum())

    days = sorted(d for d in p.operating_day.unique() if TEST_START <= d <= TEST_END)
    print(f"test days {len(days)}")
    rows = []
    for i, D in enumerate(days, 1):
        tr = p[(p.operating_day >= TRAIN_START) & (p.operating_day < D)
               & np.isfinite(p[TARGET])]
        te = p[p.operating_day == D]
        for arm, feats in (("base13", BASE), ("base13+res_pct", BASE + ["res_pct"])):
            pred = fit_predict(tr, te, feats)
            for h, a, pr in zip(te.hour_ending.astype(int), te[TARGET], pred):
                rows.append({"operating_day": D, "hour_ending": int(h), "arm": arm,
                             "actual": float(a), "pred": float(pr)})
        print(f"  [{i}/{len(days)}] {D}")

    h = pd.DataFrame(rows)
    h["err"] = h.pred - h.actual
    OUT.mkdir(parents=True, exist_ok=True)
    h.to_csv(OUT / "res_pct_ablation_hourly_2026-10-20_to_2026-12-03.csv",
             index=False, encoding="utf-8-sig")

    daily = (h.groupby(["arm", "operating_day"])
             .apply(lambda g: pd.Series({"rmse": float(np.sqrt((g.err ** 2).mean())),
                                         "mae": float(g.err.abs().mean()),
                                         "bias": float(g.err.mean())}), include_groups=False)
             .reset_index())
    daily.to_csv(OUT / "res_pct_ablation_daily_2026-10-20_to_2026-12-03.csv",
                 index=False, encoding="utf-8-sig")

    def stats(g):
        d = daily[daily.arm == g]
        return d.rmse.mean(), d.rmse.median(), d.rmse.max(), len(d)

    print("\n[汇总] 日均 RMSE")
    print(f"{'window':<22}{'base13':>10}{'+res_pct':>10}{'Δ':>8}")
    for lab, s, e in (("10-20 ~ 12-03", "2026-10-20", "2026-12-03"),
                      ("近 14 天 (11-20~12-03)", "2026-11-20", "2026-12-03"),
                      ("近 7 天 (11-27~12-03)", "2026-11-27", "2026-12-03")):
        b = daily[(daily.arm == "base13") & daily.operating_day.between(s, e)].rmse
        n = daily[(daily.arm == "base13+res_pct") & daily.operating_day.between(s, e)].rmse
        diff = n.mean() - b.mean()
        print(f"{lab:<22}{b.mean():>10.3f}{n.mean():>10.3f}{diff:>+8.3f}")

    # 分块 pooled
    print("\n[分块 pooled RMSE]")
    for lab, s, e in (("morning HE1-8", 1, 8), ("midday HE9-16", 9, 16), ("evening HE17-24", 17, 24)):
        sub = h[h.hour_ending.between(s, e)]
        vals = {}
        for arm in ("base13", "base13+res_pct"):
            x = sub[sub.arm == arm]
            vals[arm] = float(np.sqrt((x.err ** 2).mean()))
        print(f"{lab:<16}{vals['base13']:>9.3f}{vals['base13+res_pct']:>12.3f}"
              f"{vals['base13+res_pct']-vals['base13']:>+8.3f}")

    # 逐日胜负
    piv = daily.pivot(index="operating_day", columns="arm", values="rmse")
    diff = piv["base13+res_pct"] - piv["base13"]
    print(f"\n+res_pct 更好 {int((diff < 0).sum())}/{len(diff)} 天；"
          f"平均差 {diff.mean():+.3f}，中位差 {diff.median():+.3f}")
    print(f"\nwritten {OUT}/res_pct_ablation_*")
    return 0


if __name__ == "__main__":
    sys.exit(main())
