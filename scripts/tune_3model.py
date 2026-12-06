#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""三模型均权（LightGBM + GBDT 五五融合）的超参调优 —— 独立脚本，不改原模型。

方法：
  - 前向滚动：对每个测试日 D，只用 operating_day < D 的样本训练。
  - 选参窗口 2026-10-10 ~ 2026-11-14；留出验证 2026-11-15 ~ 2026-11-25。
  - LightGBM 与 GBDT 分别按各自 RMSE 选参，再 50/50 融合评估。

用法：
  python scripts/tune_3model.py --tune-start 2026-10-10 --tune-end 2026-11-14 \
      --holdout-start 2026-11-15 --holdout-end 2026-11-25
"""
from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import GradientBoostingRegressor
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data_raw" / "panel" / "面板回归-最终确定版本 (2)(2).csv"
OUT = ROOT / "outputs" / "catboost_rolling"
LA = "America/Los_Angeles"
TIME = "interval_start_local"
TARGET = "lmp_dam_usd_mwh"

LGB_GRID = {
    "n_estimators": [200, 400, 600],
    "learning_rate": [0.03, 0.05, 0.1],
    "num_leaves": [4, 8, 16],
    "min_child_samples": [10, 20, 40],
    "max_depth": [3, 5, -1],
}
GBDT_GRID = {
    "n_estimators": [200, 400],
    "learning_rate": [0.05, 0.1],
    "max_depth": [2, 3, 4],
    "min_samples_leaf": [10, 20, 40],
}
DEFAULT_LGB = dict(n_estimators=200, learning_rate=0.05, max_depth=3, num_leaves=8,
                   min_child_samples=20, random_state=42, n_jobs=2,
                   deterministic=True, force_col_wise=True, verbosity=-1,
                   objective="regression")
DEFAULT_GBDT = dict(n_estimators=200, learning_rate=0.05, max_depth=3,
                    min_samples_leaf=20, subsample=1.0, loss="squared_error",
                    n_iter_no_change=None, random_state=42)


def load_panel(path: Path) -> tuple[pd.DataFrame, list[str]]:
    p = pd.read_csv(path, encoding="utf-8-sig")
    p["_t"] = pd.to_datetime(p[TIME], utc=True)
    p = p.sort_values("_t").reset_index(drop=True)
    p["_day"] = p["_t"].dt.tz_convert(LA).dt.strftime("%Y-%m-%d")
    feats = [c for c in p.columns if c not in (TIME, TARGET, "_t", "_day")]
    p["timestamp_unix_s"] = p["_t"].map(lambda t: int(t.timestamp()))
    feats.append("timestamp_unix_s")
    return p, feats


def build_splits(p, feats, days):
    splits = []
    num = p[feats + [TARGET]].apply(pd.to_numeric, errors="coerce")
    for d in days:
        tr = p["_day"] < d
        te = p["_day"] == d
        hist = num[tr]
        ok = np.isfinite(hist).all(axis=1)
        Xtr, ytr = hist[ok][feats], hist[ok][TARGET]
        Xte = num[te][feats]
        yte = num[te][TARGET]
        if len(Xtr) and len(Xte):
            splits.append((Xtr, ytr, Xte, yte))
    return splits


def evaluate(splits, make_model) -> float:
    sq, n = 0.0, 0
    for Xtr, ytr, Xte, yte in splits:
        m = make_model()
        m.fit(Xtr, ytr)
        pred = m.predict(Xte)
        sq += float(((pred - yte) ** 2).sum())
        n += len(yte)
    return (sq / n) ** 0.5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default=str(PANEL))
    ap.add_argument("--tune-start", default="2026-10-10")
    ap.add_argument("--tune-end", default="2026-11-14")
    ap.add_argument("--holdout-start", default="2026-11-15")
    ap.add_argument("--holdout-end", default="2026-11-25")
    ap.add_argument("--max-lgb", type=int, default=24)
    ap.add_argument("--max-gbdt", type=int, default=18)
    args = ap.parse_args()

    p, feats = load_panel(Path(args.panel))
    all_days = sorted(p["_day"].unique())
    tune_days = [d for d in all_days if args.tune_start <= d <= args.tune_end]
    hold_days = [d for d in all_days if args.holdout_start <= d <= args.holdout_end]
    print(f"panel {p.shape} feats {len(feats)} | 选参 {tune_days[0]}~{tune_days[-1]} ({len(tune_days)}天)"
          f" | 留出 {hold_days[0]}~{hold_days[-1]} ({len(hold_days)}天)")

    t0 = time.time()
    tune_splits = build_splits(p, feats, tune_days)
    hold_splits = build_splits(p, feats, hold_days)

    with threadpool_limits(limits=1, user_api="blas"):
        # ---------- LightGBM ----------
        base = evaluate(tune_splits, lambda: LGBMRegressor(**DEFAULT_LGB))
        print(f"\nLightGBM 默认: 选参 pooled RMSE {base:.4f}")
        best_lgb, best_lgb_rmse = None, base
        combos = list(itertools.product(*LGB_GRID.values()))
        rng = np.random.default_rng(42)
        if len(combos) > args.max_lgb:
            idx = rng.choice(len(combos), args.max_lgb, replace=False)
            combos = [combos[i] for i in sorted(idx)]
        res = []
        for vals in combos:
            kw = dict(zip(LGB_GRID.keys(), vals))
            rmse = evaluate(tune_splits, lambda kw=kw: LGBMRegressor(**{**DEFAULT_LGB, **kw}))
            res.append((rmse, kw))
            if rmse < best_lgb_rmse:
                best_lgb_rmse, best_lgb = rmse, kw
        print("  Top5:")
        for r, kw in sorted(res)[:5]:
            print(f"    {r:.4f}  {kw}")
        print(f"  最优 {best_lgb_rmse:.4f} {best_lgb}")

        # ---------- GBDT ----------
        base_g = evaluate(tune_splits, lambda: GradientBoostingRegressor(**DEFAULT_GBDT))
        print(f"\nGBDT 默认: 选参 pooled RMSE {base_g:.4f}")
        best_g, best_g_rmse = None, base_g
        combos = list(itertools.product(*GBDT_GRID.values()))
        if len(combos) > args.max_gbdt:
            idx = rng.choice(len(combos), args.max_gbdt, replace=False)
            combos = [combos[i] for i in sorted(idx)]
        resg = []
        for vals in combos:
            kw = dict(zip(GBDT_GRID.keys(), vals))
            rmse = evaluate(tune_splits, lambda kw=kw: GradientBoostingRegressor(**{**DEFAULT_GBDT, **kw}))
            resg.append((rmse, kw))
            if rmse < best_g_rmse:
                best_g_rmse, best_g = rmse, kw
        print("  Top5:")
        for r, kw in sorted(resg)[:5]:
            print(f"    {r:.4f}  {kw}")
        print(f"  最优 {best_g_rmse:.4f} {best_g}")

        # ---------- 融合评估：默认 vs 调优 ----------
        def fused(splits, lgb_kw, gbdt_kw):
            out = []
            for Xtr, ytr, Xte, yte in splits:
                m1 = LGBMRegressor(**{**DEFAULT_LGB, **lgb_kw}); m1.fit(Xtr, ytr)
                m2 = GradientBoostingRegressor(**{**DEFAULT_GBDT, **gbdt_kw}); m2.fit(Xtr, ytr)
                pred = 0.5 * m1.predict(Xte) + 0.5 * m2.predict(Xte)
                out.append(pd.DataFrame({"pred": pred, "actual": yte.to_numpy()}))
            return pd.concat(out, ignore_index=True)

        print("\n=== 融合（50/50）===")
        rows = []
        for name, lk, gk in [("默认", {}, {}), ("调优", best_lgb or {}, best_g or {})]:
            for split_name, splits in [("选参期", tune_splits), ("留出期", hold_splits)]:
                df = fused(splits, lk, gk)
                e = df.pred - df.actual
                rmse = float(np.sqrt((e ** 2).mean()))
                rows.append({"配置": name, "窗口": split_name, "pooled_RMSE": round(rmse, 4), "n": len(df)})
        print(pd.DataFrame(rows).to_string(index=False))

    print(f"\n耗时 {time.time()-t0:.1f}s")
    pd.DataFrame(rows).to_csv(OUT / "tune_3model_summary.csv", index=False, encoding="utf-8-sig")
    print("saved tune_3model_summary.csv")


if __name__ == "__main__":
    main()
