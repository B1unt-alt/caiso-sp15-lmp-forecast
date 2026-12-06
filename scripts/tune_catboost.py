#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""CatBoost 超参调优（前向滚动选参 + 留出验证）。

选参窗口 2026-10-20 ~ 2026-11-14；留出 2026-11-15 ~ 2026-11-25。
每个测试日只用该日之前的样本训练。

用法：python scripts/tune_catboost.py
"""
from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data_raw" / "panel" / "面板回归-最终确定版本 (2)(2).csv"
OUT = ROOT / "outputs" / "catboost_rolling"
TIME = "interval_start_local"
TARGET = "lmp_dam_usd_mwh"
LA = "America/Los_Angeles"

BASE = dict(loss_function="RMSE", random_seed=42, verbose=0, thread_count=2,
            allow_writing_files=False)
GRID = {
    "iterations": [300, 400, 600, 900],
    "depth": [3, 4, 5, 6],
    "learning_rate": [0.02, 0.03, 0.05, 0.08],
    "l2_leaf_reg": [3, 6, 10, 20],
    "rsm": [0.8, 1.0],
}
DEFAULT = dict(iterations=400, depth=4, learning_rate=0.05, l2_leaf_reg=3, rsm=1.0)


def load():
    p = pd.read_csv(PANEL, encoding="utf-8-sig")
    p["_t"] = pd.to_datetime(p[TIME], utc=True)
    p = p.sort_values("_t").reset_index(drop=True)
    p["_day"] = p["_t"].dt.tz_convert(LA).dt.strftime("%Y-%m-%d")
    feats = [c for c in p.columns if c not in (TIME, TARGET, "_t", "_day")]
    p["timestamp_unix_s"] = p["_t"].map(lambda t: int(t.timestamp()))
    feats.append("timestamp_unix_s")
    return p, feats


def splits(p, feats, days):
    num = p[feats + [TARGET]].apply(pd.to_numeric, errors="coerce")
    out = []
    for D in days:
        tr = p["_day"] < D
        te = p["_day"] == D
        h = num[tr]
        ok = np.isfinite(h).all(axis=1)
        out.append((h[ok][feats], h[ok][TARGET], num[te][feats], num[te][TARGET]))
    return out


def rmse(sp, kw) -> float:
    sq, n = 0.0, 0
    for Xtr, ytr, Xte, yte in sp:
        m = CatBoostRegressor(**BASE, **kw).fit(Xtr, ytr)
        e = m.predict(Xte) - yte.to_numpy()
        sq += float((e ** 2).sum())
        n += len(e)
    return (sq / n) ** 0.5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-configs", type=int, default=12)
    ap.add_argument("--tune-end", default="2026-11-14")
    ap.add_argument("--holdout-start", default="2026-11-15")
    args = ap.parse_args()

    p, feats = load()
    days = sorted(p["_day"].unique())
    tune_days = [d for d in days if "2026-10-20" <= d <= args.tune_end]
    hold_days = [d for d in days if d >= args.holdout_start]
    print(f"选参 {tune_days[0]}~{tune_days[-1]} ({len(tune_days)}天) | 留出 {hold_days[0]}~{hold_days[-1]} ({len(hold_days)}天)")

    t0 = time.time()
    tune_sp = splits(p, feats, tune_days)
    hold_sp = splits(p, feats, hold_days)

    with threadpool_limits(limits=1, user_api="blas"):
        base_score = rmse(tune_sp, DEFAULT)
        print(f"默认 {DEFAULT}: 选参 pooled {base_score:.4f}  ({time.time()-t0:.0f}s)")

        combos = list(itertools.product(*GRID.values()))
        rng = np.random.default_rng(7)
        idx = rng.choice(len(combos), min(args.n_configs, len(combos)), replace=False)
        res = []
        for k, i in enumerate(sorted(idx), 1):
            kw = dict(zip(GRID.keys(), combos[i]))
            s = rmse(tune_sp, kw)
            res.append((s, kw))
            print(f"  [{k}/{len(idx)}] {s:.4f}  {kw}  ({time.time()-t0:.0f}s)", flush=True)
        res.sort(key=lambda x: x[0])
        print("\nTop5:")
        for s, kw in res[:5]:
            print(f"  {s:.4f}  {kw}")
        best = res[0][1]
        hold_base = rmse(hold_sp, DEFAULT)
        hold_best = rmse(hold_sp, best)
        print(f"\n留出验证：默认 {hold_base:.4f} | 最优 {hold_best:.4f} | 差 {hold_best-hold_base:+.4f}")
        print(f"最优参数 {best}")

    pd.DataFrame([{"rank": i + 1, **kw, "tune_pooled": s} for i, (s, kw) in enumerate(res)]
                 ).to_csv(OUT / "tune_catboost_grid.csv", index=False, encoding="utf-8-sig")
    print(f"\n总耗时 {time.time()-t0:.0f}s | saved tune_catboost_grid.csv")


if __name__ == "__main__":
    main()
