#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""深度森林（gcForest）点对点滚动预测 + 超参调优。

协议（与项目既有调参脚本一致）：
  选参窗口 2026-10-20 ~ 2026-11-05（17 天，逐日滚动）
  留出窗口 2026-11-06 ~ 2026-11-27（22 天，逐日滚动）
  选参按留出前的日均 RMSE 挑最优，再看留出是否反转。
最后用最优配置跑满 10-20~11-27（39 天），与生产主模型同窗口对照。

数据：生产面板 `(2)(2).csv`（2026-09-01 起），特征为除时间/目标外全部列 + timestamp_unix_s，
与 `predict_both_models.main_predict` 完全一致。

用法：
  python scripts/tune_deep_forest.py --stage select     # 只跑选参
  python scripts/tune_deep_forest.py --stage holdout    # 只跑留出+全程（用 --config）
  python scripts/tune_deep_forest.py --stage all
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gcforest_regressor import GCForestRegressor  # noqa: E402

PANEL = ROOT / "data_raw" / "panel" / "面板回归-最终确定版本 (2)(2).csv"
WIDE = ROOT / "data_raw" / "combined" / "master_wide_hourly.csv.gz"
OUTDIR = ROOT / "outputs" / "catboost_rolling"
LA = "America/Los_Angeles"
TARGET = "lmp_dam_usd_mwh"
TIME = "interval_start_local"

# 级联在验证集上第 2 层即不再改善，实际只用 1 层；网格因此聚焦单层森林的参数
GRID = [
    dict(name="A_4F_100", n_layers=2, n_forests=4, n_estimators=100),
    dict(name="B_4F_200", n_layers=2, n_forests=4, n_estimators=200),
    dict(name="C_4F_100_leaf3", n_layers=2, n_forests=4, n_estimators=100,
         min_samples_leaf=3),
    dict(name="D_4F_100_d12", n_layers=2, n_forests=4, n_estimators=100, max_depth=12),
]


def prep():
    p = pd.read_csv(PANEL, encoding="utf-8-sig")
    local = pd.to_datetime(p[TIME], utc=True).dt.tz_convert(LA)
    p["timestamp_unix_s"] = local.map(lambda t: np.nan if pd.isna(t) else int(t.timestamp()))
    feats = [c for c in p.columns if c not in (TIME, TARGET)]
    day = local.dt.strftime("%Y-%m-%d").to_numpy()
    num = p.drop(columns=[TIME]).apply(pd.to_numeric, errors="coerce")
    # 与 predict_both_models._prep 一致：只用全有限的行训练
    ok = np.isfinite(num[feats]).all(axis=1) & num[TARGET].notna().to_numpy()
    return num, feats, day, ok


def roll_eval(num, feats, day, ok, days, cfg) -> pd.Series:
    X = num[feats].to_numpy()
    y = num[TARGET].to_numpy()
    out = {}
    for i, d in enumerate(days, 1):
        tr = ok & (day < d)
        te = day == d
        m = GCForestRegressor(**{k: v for k, v in cfg.items() if k != "name"},
                              random_state=42, n_jobs=4)
        m.fit(X[tr], y[tr])
        pred = m.predict(X[te])
        out[d] = float(np.sqrt(((pred - y[te]) ** 2).mean()))
        print(f"    {d} rmse={out[d]:.4f} layers={m.n_layers_} ({i}/{len(days)})", flush=True)
    return pd.Series(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["select", "holdout", "all"])
    ap.add_argument("--config", default=None, help="holdout 阶段使用的配置名")
    args = ap.parse_args()

    num, feats, day, ok = prep()
    print(f"特征 {len(feats)} 个；可用训练行 {int(ok.sum())}", flush=True)
    sel_days = [d for d in sorted(set(day)) if "2026-10-20" <= d <= "2026-11-05"]
    hold_days = [d for d in sorted(set(day)) if "2026-11-06" <= d <= "2026-11-27"]
    all_days = sel_days + hold_days

    res = {}
    if args.stage in ("select", "all"):
        print(f"\n=== 选参窗口 {sel_days[0]}~{sel_days[-1]}（{len(sel_days)} 天）===", flush=True)
        for cfg in GRID:
            t0 = time.time()
            print(f"  [{cfg['name']}]", flush=True)
            s = roll_eval(num, feats, day, ok, sel_days, cfg)
            res[cfg["name"]] = s
            print(f"  -> {cfg['name']}: 日均 {s.mean():.4f}  ({time.time()-t0:.0f}s)", flush=True)
        R = pd.DataFrame(res)
        R.to_csv(OUTDIR / "deepforest_select_daily.csv", encoding="utf-8-sig")
        print("\n选参结果：")
        print(R.mean().round(4).to_string())
        best = R.mean().idxmin()
        print(f"最优配置 {best}")
        if args.stage == "select":
            return 0
    else:
        best = args.config or "B_3L_4F"

    cfg = next(c for c in GRID if c["name"] == best)
    print(f"\n=== 留出 + 全程（配置 {best}）===", flush=True)
    s_hold = roll_eval(num, feats, day, ok, hold_days, cfg)
    s_all = roll_eval(num, feats, day, ok, all_days, cfg)
    D = pd.DataFrame({"holdout": s_hold, "full": s_all})
    D.to_csv(OUTDIR / "deepforest_best_daily.csv", encoding="utf-8-sig")
    print(f"\n留出 {s_hold.index[0]}~{s_hold.index[-1]}: 日均 {s_hold.mean():.4f}")
    print(f"全程 {s_all.index[0]}~{s_all.index[-1]}: 日均 {s_all.mean():.4f}")
    comp = s_all.loc[[d for d in s_all.index if d >= "2026-11-23"]]
    if len(comp):
        print(f"比赛 5 天: 日均 {comp.mean():.4f}")
    (OUTDIR / "deepforest_best_config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
