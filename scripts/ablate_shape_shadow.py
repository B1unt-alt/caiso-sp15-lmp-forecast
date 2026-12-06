#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 shape4 日级特征接进影子模型，和原影子对照。

影子定义直接复用 `predict_both_models.shadow_predict`（3 种子 70% CatBoost + 30% LGB），
shape4 复用 `ablate_day_features.add_shape_features`。生产脚本与生产面板均不改。

用法：
  python scripts/ablate_shape_shadow.py
  python scripts/ablate_shape_shadow.py --start 2026-10-20 --end 2026-11-27
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data_raw" / "panel" / "面板回归-最终确定版本 (2)(2).csv"
WIDE = ROOT / "data_raw" / "combined" / "master_wide_hourly.csv.gz"
OUTDIR = ROOT / "outputs" / "catboost_rolling"
LA = "America/Los_Angeles"
TARGET = "lmp_dam_usd_mwh"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-10-20")
    ap.add_argument("--end", default=None)
    ap.add_argument("--outdir", default=str(OUTDIR))
    args = ap.parse_args()

    pbm = _load("pbm", ROOT / "scripts" / "predict_both_models.py")
    adf = _load("adf", ROOT / "scripts" / "ablate_day_features.py")

    panel = pd.read_csv(PANEL, encoding="utf-8-sig")
    day_arr = (pd.to_datetime(panel["interval_start_local"], utc=True)
               .dt.tz_convert(LA).dt.strftime("%Y-%m-%d")).to_numpy()
    shape = adf.add_shape_features(panel, day_arr)
    days = sorted(set(day_arr))
    end = args.end or days[-1]
    test_days = [d for d in days if args.start <= d <= end]
    print(f"测试窗口 {test_days[0]} ~ {test_days[-1]}（{len(test_days)} 天）", flush=True)

    wide = pd.read_csv(WIDE, usecols=["operating_day", "hour_ending", "da_lmp"])

    def roll(frame: pd.DataFrame, tag: str) -> pd.Series:
        rows = []
        t0 = time.time()
        for i, d in enumerate(test_days, 1):
            sub = frame[day_arr <= d]
            res = pbm.shadow_predict(sub)
            # 用面板自带 hour_ending（回拨日有 HE25），不要从时间戳反推
            he = pd.to_numeric(sub["hour_ending"].iloc[-len(res):],
                               errors="coerce").to_numpy()
            rows.append(pd.DataFrame({"operating_day": d, "hour_ending": he,
                                      "pred": res[TARGET].to_numpy()}))
            print(f"  {tag} [{i}/{len(test_days)}] {d} ({time.time() - t0:.0f}s)",
                  flush=True)
        p = pd.concat(rows, ignore_index=True).merge(
            wide, on=["operating_day", "hour_ending"], how="left")
        p["e"] = p.pred - p.da_lmp
        return p.groupby("operating_day").apply(
            lambda g: np.sqrt((g.e ** 2).mean()), include_groups=False)

    base = roll(panel, "base")
    new = roll(shape, "shape4")
    t = pd.DataFrame({"baseline": base, "shape4": new})
    t["diff"] = t.shape4 - t.baseline
    outdir = Path(args.outdir)
    t.to_csv(outdir / "shadow_shape_ablation_daily.csv", encoding="utf-8-sig")

    print("\n=== 影子：原样 vs +shape4（日均 RMSE）===")
    print(f"  原样      {t.baseline.mean():.4f}  (中位 {t.baseline.median():.4f}, "
          f"最差 {t.baseline.max():.4f})")
    print(f"  +shape4   {t.shape4.mean():.4f}  (中位 {t.shape4.median():.4f}, "
          f"最差 {t.shape4.max():.4f})")
    print(f"  差        {t['diff'].mean():+.4f}  改善 {int((t['diff'] < 0).sum())}/{len(t)} 天 "
          f"（中位 {t['diff'].median():+.4f}）")
    comp = t.loc[[d for d in t.index if d >= "2026-11-23"]]
    if len(comp):
        print(f"\n比赛窗口（{comp.index[0]} 起，{len(comp)} 天）: "
              f"原样 {comp.baseline.mean():.4f} → +shape4 {comp.shape4.mean():.4f} "
              f"({(comp.shape4 - comp.baseline).mean():+.4f})")
    print()
    print(t.round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
