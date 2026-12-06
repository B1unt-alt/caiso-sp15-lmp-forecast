#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""在 LightGBM + GBDT 的基础上加入 Ridge，测试单模型与不同融合权重。

同一套面板 / 同一滚动协议（每天只用该日之前的数据重训）。
Ridge 用标准化特征（timestamp_unix_s 数值极大，必须标准化）。

用法：python scripts/test_ridge_blend.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data_raw" / "panel" / "面板回归-最终确定版本 (2)(2).csv"
OUT = ROOT / "outputs" / "catboost_rolling"
TIME = "interval_start_local"
TARGET = "lmp_dam_usd_mwh"
LA = "America/Los_Angeles"

LGB = dict(objective="regression", n_estimators=200, learning_rate=0.05, max_depth=3,
           num_leaves=8, min_child_samples=20, random_state=42, n_jobs=2,
           deterministic=True, force_col_wise=True, verbosity=-1)
GBDT = dict(n_estimators=200, learning_rate=0.05, max_depth=3, min_samples_leaf=20,
            subsample=1.0, loss="squared_error", n_iter_no_change=None, random_state=42)


def main() -> None:
    p = pd.read_csv(PANEL, encoding="utf-8-sig")
    p["_t"] = pd.to_datetime(p[TIME], utc=True)
    p = p.sort_values("_t").reset_index(drop=True)
    p["_day"] = p["_t"].dt.tz_convert(LA).dt.strftime("%Y-%m-%d")
    feats = [c for c in p.columns if c not in (TIME, TARGET, "_t", "_day")]
    p["timestamp_unix_s"] = p["_t"].map(lambda t: int(t.timestamp()))
    feats.append("timestamp_unix_s")
    num = p[feats + [TARGET]].apply(pd.to_numeric, errors="coerce")
    days = sorted(p["_day"].unique())
    test = [d for d in days if d >= "2026-10-20"]
    print(f"panel {p.shape} feats {len(feats)} | 测试 {test[0]}~{test[-1]} ({len(test)} 天)")

    rows = []
    with threadpool_limits(limits=1, user_api="blas"):
        for D in test:
            tr = p["_day"] < D
            te = p["_day"] == D
            h = num[tr]
            ok = np.isfinite(h).all(axis=1)
            Xtr, ytr = h[ok][feats], h[ok][TARGET]
            Xte, yte = num[te][feats], num[te][TARGET]
            m1 = LGBMRegressor(**LGB).fit(Xtr, ytr)
            m2 = GradientBoostingRegressor(**GBDT).fit(Xtr, ytr)
            rec = {"day": D, "actual": yte.to_numpy(),
                   "lgb": m1.predict(Xte), "gbdt": m2.predict(Xte)}
            for a in (1, 10, 100):
                m3 = make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(Xtr, ytr)
                rec[f"ridge{a}"] = m3.predict(Xte)
            rows.append(rec)
    # 逐日评估
    def daily_rmse(pred_fn):
        out = []
        for r in rows:
            pred = pred_fn(r)
            out.append((r["day"], float(np.sqrt(((pred - r["actual"]) ** 2).mean()))))
        return pd.DataFrame(out, columns=["day", "rmse"])

    print("\n--- 单模型 ---")
    singles = {}
    for name in ["lgb", "gbdt", "ridge1", "ridge10", "ridge100"]:
        d = daily_rmse(lambda r, n=name: r[n])
        singles[name] = d.set_index("day").rmse
        print(f"  {name:9s} 日均 {d.rmse.mean():.3f}")

    print("\n--- 融合 ---")
    combos = {
        "LGB+GBDT 50/50（现状）": lambda r: 0.5 * r["lgb"] + 0.5 * r["gbdt"],
        "三者均权 1/3": lambda r: (r["lgb"] + r["gbdt"] + r["ridge10"]) / 3,
        "0.4/0.4/0.2": lambda r: 0.4 * r["lgb"] + 0.4 * r["gbdt"] + 0.2 * r["ridge10"],
        "0.45/0.45/0.10": lambda r: 0.45 * r["lgb"] + 0.45 * r["gbdt"] + 0.10 * r["ridge10"],
        "0.35/0.35/0.30": lambda r: 0.35 * r["lgb"] + 0.35 * r["gbdt"] + 0.30 * r["ridge10"],
        "LGB+GBDT 45/45 + ridge1 10%": lambda r: 0.45 * r["lgb"] + 0.45 * r["gbdt"] + 0.10 * r["ridge1"],
    }
    res = {}
    for name, fn in combos.items():
        d = daily_rmse(fn)
        res[name] = d.set_index("day").rmse
        sub = d[d.day >= "2026-11-03"].rmse.mean()
        last7 = d[d.day >= "2026-11-19"].rmse.mean()
        print(f"  {name:28s} 全程 {d.rmse.mean():.3f} | 11-03起 {sub:.3f} | 近7天 {last7:.3f}")

    base = res["LGB+GBDT 50/50（现状）"]
    print("\n--- 相对现状的逐日胜负 ---")
    for name, s in res.items():
        if name.startswith("LGB+GBDT 50"): continue
        diff = s - base
        print(f"  {name:28s} 平均 {diff.mean():+.3f} | 更好 {int((diff<0).sum())}/{len(diff)} 天")

    pd.DataFrame(res).to_csv(OUT / "ridge_blend_daily.csv", encoding="utf-8-sig")
    print("\nsaved ridge_blend_daily.csv")


if __name__ == "__main__":
    main()
