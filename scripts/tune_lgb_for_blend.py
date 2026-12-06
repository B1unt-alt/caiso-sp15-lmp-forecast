#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""为 70% CatBoost + 30% LightGBM 的融合调 LightGBM 参数。

CatBoost 参数固定为已调优值（600/0.08/depth4/l2=3），其逐日预测先缓存；
只对 LightGBM 做网格搜索，以「融合后的 pooled RMSE」为目标。
选参 2026-10-20~11-14，留出 11-15~11-25。
"""
from __future__ import annotations

import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data_raw" / "panel" / "面板回归-最终确定版本 (2)(2).csv"
OUT = ROOT / "outputs" / "catboost_rolling"
TIME, TARGET, LA = "interval_start_local", "lmp_dam_usd_mwh", "America/Los_Angeles"
CAT = dict(iterations=600, depth=4, learning_rate=0.08, l2_leaf_reg=3, rsm=1.0,
           loss_function="RMSE", random_seed=42, verbose=0, thread_count=2,
           allow_writing_files=False)
LGB_DEFAULT = dict(objective="regression", n_estimators=200, learning_rate=0.05, max_depth=3,
                   num_leaves=8, min_child_samples=20, random_state=42, n_jobs=2,
                   deterministic=True, force_col_wise=True, verbosity=-1)
GRID = {"n_estimators": [200, 400, 600], "learning_rate": [0.03, 0.05, 0.08],
        "num_leaves": [4, 8, 16], "min_child_samples": [10, 20, 40], "max_depth": [3, 5, -1]}
W_CAT = 0.7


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
    tune = [d for d in days if "2026-10-20" <= d <= "2026-11-14"]
    hold = [d for d in days if d >= "2026-11-15"]
    print(f"选参 {len(tune)} 天 | 留出 {len(hold)} 天 | 权重 Cat {W_CAT} / LGB {1-W_CAT}")

    t0 = time.time()
    with threadpool_limits(limits=1, user_api="blas"):
        def build(day_list):
            sp = []
            for D in day_list:
                tr = p["_day"] < D
                te = p["_day"] == D
                h = num[tr]
                ok = np.isfinite(h).all(axis=1)
                Xtr, ytr = h[ok][feats], h[ok][TARGET]
                Xte, yte = num[te][feats], num[te][TARGET]
                cat = CatBoostRegressor(**CAT).fit(Xtr, ytr).predict(Xte)
                sp.append((Xtr, ytr, Xte, yte.to_numpy(), cat))
            return sp
        tune_sp = build(tune)
        hold_sp = build(hold)
        print(f"CatBoost 缓存完成 {time.time()-t0:.0f}s")

        def score(sp, lgb_kw):
            sq, n = 0.0, 0
            for Xtr, ytr, Xte, yte, cat in sp:
                lgb = LGBMRegressor(**lgb_kw).fit(Xtr, ytr).predict(Xte)
                pred = W_CAT * cat + (1 - W_CAT) * lgb
                sq += float(((pred - yte) ** 2).sum())
                n += len(yte)
            return (sq / n) ** 0.5

        base = score(tune_sp, LGB_DEFAULT)
        print(f"LGB 默认: 选参 pooled {base:.4f}")

        combos = list(itertools.product(*GRID.values()))
        rng = np.random.default_rng(11)
        idx = rng.choice(len(combos), 14, replace=False)
        res = []
        for k, i in enumerate(sorted(idx), 1):
            kw = {**LGB_DEFAULT, **dict(zip(GRID.keys(), combos[i]))}
            s = score(tune_sp, kw)
            res.append((s, kw))
            print(f"  [{k}/14] {s:.4f} {dict(zip(GRID.keys(), combos[i]))} ({time.time()-t0:.0f}s)", flush=True)
        res.sort(key=lambda x: x[0])
        print("\nTop5:")
        for s, kw in res[:5]:
            print(f"  {s:.4f} { {k: kw[k] for k in GRID} }")
        best = res[0][1]
        hb, hbest = score(hold_sp, LGB_DEFAULT), score(hold_sp, best)
        print(f"\n留出：默认 {hb:.4f} | 最优 {hbest:.4f} | 差 {hbest-hb:+.4f}")
        print("最优 LGB 参数：", {k: best[k] for k in GRID})
        pd.DataFrame([{"rank": i+1, **{k: kw[k] for k in GRID}, "tune_pooled": s}
                      for i, (s, kw) in enumerate(res)]
                     ).to_csv(OUT / "tune_lgb_blend_grid.csv", index=False, encoding="utf-8-sig")
    print(f"总耗时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
