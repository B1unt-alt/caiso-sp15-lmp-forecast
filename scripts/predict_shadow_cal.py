#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""每日预测：影子模型（3 种子 70% CatBoost + 30% LGB）+ HE15–16 校准。

用户 2026-11-27 起指定：影子+校准为主模型；**2026-12-03 起降为对照**，
生产主模型改为候选（res_pct_share + 同月）+ 校准，见
`scripts/predict_main_candidate_cal.py`。

校准口径：近 7 日**影子自己**的同小时残差均值 × 0.8，只作用于 HE15–16。
历史残差来自 `shadow_history.csv`（逐日追加，新日的实际值出清后回填）。

用法：
  python scripts/predict_shadow_cal.py --day 2026-11-28
  python scripts/predict_shadow_cal.py --day 2026-11-28 --fill-actual   # 出清后回填历史
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data_raw" / "panel" / "面板回归-最终确定版本 (2)(2).csv"
WIDE = ROOT / "data_raw" / "combined" / "master_wide_hourly.csv.gz"
OUTDIR = ROOT / "outputs" / "catboost_rolling"
HIST = OUTDIR / "shadow_history.csv"
LA = "America/Los_Angeles"
TARGET = "lmp_dam_usd_mwh"
LOOKBACK, SHRINK, CAL_HOURS = 7, 0.8, (15, 16)


def load_pbm():
    spec = importlib.util.spec_from_file_location(
        "pbm", ROOT / "scripts" / "predict_both_models.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def seed_history() -> pd.DataFrame:
    """首次运行时，用 10-20~11-27 的导出表初始化历史。"""
    if HIST.exists():
        return pd.read_csv(HIST, encoding="utf-8-sig")
    src = OUTDIR / "影子_HE15-16校准_逐小时_2026-10-20_to_2026-11-27.csv"
    d = pd.read_csv(src, encoding="utf-8-sig")
    h = d.rename(columns={"pred": "pred"})[["operating_day", "hour_ending", "pred", "actual"]]
    h.to_csv(HIST, index=False, encoding="utf-8-sig")
    return h


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", required=True)
    ap.add_argument("--fill-actual", action="store_true",
                    help="用宽表真实值回填历史里的 actual")
    args = ap.parse_args()

    pbm = load_pbm()
    panel = pd.read_csv(PANEL, encoding="utf-8-sig")
    day_arr = (pd.to_datetime(panel["interval_start_local"], utc=True)
               .dt.tz_convert(LA).dt.strftime("%Y-%m-%d")).to_numpy()
    if args.day not in set(day_arr):
        raise SystemExit(f"面板里没有 {args.day}，先跑 update_production_panel.py")

    hist = seed_history()

    if args.fill_actual:
        wide = pd.read_csv(WIDE, usecols=["operating_day", "hour_ending", "da_lmp"])
        hist = hist.merge(wide, on=["operating_day", "hour_ending"], how="left",
                          suffixes=("", "_w"))
        hist["actual"] = hist["actual"].fillna(hist["da_lmp"])
        hist = hist.drop(columns=["da_lmp"])
        hist.to_csv(HIST, index=False, encoding="utf-8-sig")

    # 1) 影子预测
    sub = panel[day_arr <= args.day]
    res = pbm.shadow_predict(sub)
    he = pd.to_numeric(sub["hour_ending"].iloc[-len(res):], errors="coerce").astype(int).to_numpy()
    pred = pd.DataFrame({"operating_day": args.day, "hour_ending": he,
                         "pred": np.asarray(res[TARGET], dtype=float)})
    pred = pred.sort_values("hour_ending").reset_index(drop=True)

    # 2) 校准量：近 7 日同小时残差均值 × 0.8，只改 HE15–16
    prev_days = sorted([d for d in hist.operating_day.unique() if d < args.day])[-LOOKBACK:]
    corr = {h: 0.0 for h in CAL_HOURS}
    note = "历史不足，未校准"
    if len(prev_days) == LOOKBACK:
        h = hist[hist.operating_day.isin(prev_days)].copy()
        h["resid"] = h["pred"] - h["actual"]
        piv = h.pivot_table(index="operating_day", columns="hour_ending", values="resid")
        if piv.isna().any().any() or len(piv) < LOOKBACK:
            note = "历史残差有空缺，未校准"
        else:
            c = piv.mean() * SHRINK
            corr = {h_: float(c.get(h_, 0.0)) for h_ in CAL_HOURS}
            note = (f"窗口 {prev_days[0]}~{prev_days[-1]}，"
                    f"HE15 {c.get(15, 0):+.2f} / HE16 {c.get(16, 0):+.2f}")

    pred["correction"] = pred.hour_ending.map(lambda x: corr.get(x, 0.0))
    pred["pred_cal"] = pred.pred - pred.correction

    out = OUTDIR / f"影子校准预测_{args.day}.csv"
    pred.to_csv(out, index=False, encoding="utf-8-sig")

    # 3) 追加到历史（actual 待回填）
    add = pred[["operating_day", "hour_ending", "pred"]].copy()
    add["actual"] = np.nan
    hist = pd.concat([hist, add], ignore_index=True)
    hist = hist.drop_duplicates(["operating_day", "hour_ending"], keep="last")
    hist = hist.sort_values(["operating_day", "hour_ending"])
    hist.to_csv(HIST, index=False, encoding="utf-8-sig")

    print(f"{args.day} 影子+校准   {note}")
    print(f"  原始   区间 {pred.pred.min():.2f} ~ {pred.pred.max():.2f}  均值 {pred.pred.mean():.2f}")
    print(f"  校准后 区间 {pred.pred_cal.min():.2f} ~ {pred.pred_cal.max():.2f}  均值 {pred.pred_cal.mean():.2f}")
    print(f"  written {out.name}  (history {len(hist)} 行)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
