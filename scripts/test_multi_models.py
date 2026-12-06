#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""多模型对比：LightGBM / GBDT / CatBoost / RandomForest / MLP / Ridge + 两两融合。

同一套面板、同一滚动协议（每天只用该日之前的数据重训）。
逐日预测先缓存，再评估所有融合组合，避免重复训练。

用法：python scripts/test_multi_models.py
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data_raw" / "panel" / "面板回归-最终确定版本 (2)(2).csv"
OUT = ROOT / "outputs" / "catboost_rolling"
TIME = "interval_start_local"
TARGET = "lmp_dam_usd_mwh"
LA = "America/Los_Angeles"


def make_models(seed=42):
    return {
        "lgb": lambda: LGBMRegressor(objective="regression", n_estimators=200, learning_rate=0.05,
                                     max_depth=3, num_leaves=8, min_child_samples=20,
                                     random_state=seed, n_jobs=2, deterministic=True,
                                     force_col_wise=True, verbosity=-1),
        "gbdt": lambda: GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3,
                                                  min_samples_leaf=20, subsample=1.0,
                                                  loss="squared_error", random_state=seed),
        "cat": lambda: CatBoostRegressor(iterations=400, depth=4, learning_rate=0.05,
                                         loss_function="RMSE", random_seed=seed,
                                         verbose=0, thread_count=2, allow_writing_files=False),
        "rf": lambda: RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=5,
                                            random_state=seed, n_jobs=2),
        "mlp": lambda: make_pipeline(StandardScaler(),
                                     MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu",
                                                  alpha=1e-3, learning_rate_init=1e-3, max_iter=1500,
                                                  early_stopping=False, random_state=seed)),
        "ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=10)),
    }


def main() -> None:
    p = pd.read_csv(PANEL, encoding="utf-8-sig")
    p["_t"] = pd.to_datetime(p[TIME], utc=True)
    p = p.sort_values("_t").reset_index(drop=True)
    p["_day"] = p["_t"].dt.tz_convert(LA).dt.strftime("%Y-%m-%d")
    feats = [c for c in p.columns if c not in (TIME, TARGET, "_t", "_day")]
    p["timestamp_unix_s"] = p["_t"].map(lambda t: int(t.timestamp()))
    feats.append("timestamp_unix_s")
    num = p[feats + [TARGET]].apply(pd.to_numeric, errors="coerce")
    test = [d for d in sorted(p["_day"].unique()) if d >= "2026-10-20"]
    models = make_models()
    print(f"panel {p.shape} feats {len(feats)} | 测试 {test[0]}~{test[-1]} ({len(test)} 天)")

    recs = []
    t0 = time.time()
    with threadpool_limits(limits=1, user_api="blas"):
        for D in test:
            tr = p["_day"] < D
            te = p["_day"] == D
            h = num[tr]
            ok = np.isfinite(h).all(axis=1)
            Xtr, ytr = h[ok][feats], h[ok][TARGET]
            Xte, yte = num[te][feats], num[te][TARGET]
            rec = {"day": D, "actual": yte.to_numpy()}
            for name, ctor in models.items():
                try:
                    rec[name] = ctor().fit(Xtr, ytr).predict(Xte)
                except Exception as e:  # noqa: BLE001
                    print(f"  {D} {name} 失败: {type(e).__name__}: {e}")
                    rec[name] = np.full(len(Xte), np.nan)
            recs.append(rec)
    print(f"训练完成 {time.time()-t0:.1f}s")

    def rmse_series(fn):
        out = []
        for r in recs:
            pred = fn(r)
            out.append((r["day"], float(np.sqrt(np.nanmean((pred - r["actual"]) ** 2)))))
        return pd.DataFrame(out, columns=["day", "rmse"]).set_index("day").rmse

    print("\n--- 单模型（37 天日均）---")
    single = {}
    for name in models:
        s = rmse_series(lambda r, n=name: r[n])
        single[name] = s
        print(f"  {name:6s} {s.mean():.3f}")

    print("\n--- 融合 ---")
    def mix(*pairs):
        def f(r):
            tot = sum(w for _, w in pairs)
            return sum(w / tot * r[n] for n, w in pairs)
        return f

    combos = {
        "现状 LGB+GBDT 50/50": mix(("lgb", .5), ("gbdt", .5)),
        "LGB+Cat 50/50": mix(("lgb", .5), ("cat", .5)),
        "LGB+RF 50/50": mix(("lgb", .5), ("rf", .5)),
        "LGB+MLP 50/50": mix(("lgb", .5), ("mlp", .5)),
        "LGB+Cat 70/30": mix(("lgb", .7), ("cat", .3)),
        "LGB+Cat+GBDT 均权": mix(("lgb", 1), ("cat", 1), ("gbdt", 1)),
        "LGB+Cat+RF 均权": mix(("lgb", 1), ("cat", 1), ("rf", 1)),
        "LGB+Cat+RF+MLP 均权": mix(("lgb", 1), ("cat", 1), ("rf", 1), ("mlp", 1)),
        "全部六个均权": mix(*[(n, 1) for n in models]),
    }
    rows = []
    for name, fn in combos.items():
        s = rmse_series(fn)
        rows.append({"方案": name, "全程": round(s.mean(), 3),
                     "11-03起": round(s[s.index >= "2026-11-03"].mean(), 3),
                     "近7天": round(s[s.index >= "2026-11-19"].mean(), 3)})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    base = df[df.方案.str.startswith("现状")].全程.iloc[0]
    df["vs现状"] = (df.全程 - base).round(3)
    df.to_csv(OUT / "multi_model_summary.csv", index=False, encoding="utf-8-sig")

    print("\n--- 误差相关（小时级）---")
    e = {n: np.concatenate([r[n] - r["actual"] for r in recs]) for n in models}
    names = list(models)
    print("      " + "".join(f"{n:>8s}" for n in names))
    for a in names:
        print(f"{a:6s}" + "".join(f"{np.corrcoef(e[a], e[b])[0,1]:8.3f}" for b in names))
    print("\nsaved multi_model_summary.csv")


if __name__ == "__main__":
    main()
