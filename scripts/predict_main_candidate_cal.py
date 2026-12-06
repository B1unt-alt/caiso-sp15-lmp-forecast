#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生产主模型（2026-12-03 起，用户指定）：候选 + HE15–16 校准。

模型 = 3 种子 70% CatBoost(600/0.08/d4/l2=3) + 30% LightGBM(200/0.05/leaves8/d3)；
特征 = 生产 13 特征 + `res_pct_share`；
训练 = `>=2026-09-01 且 < D` 的全部行 + **2024/2025 同月**全部行（历史数据，无泄漏）；
校准 = 近 7 日**自身**同小时残差均值 × 0.8，只改 HE15–16。

面板：`data_raw/panel/面板回归_主模型_候选_2026.csv`（由 candidate_panel.py 维护，
落后于生产面板时自动重建）。

输出（outputs/catboost_rolling/）：
  候选校准预测_<day>.csv      pred / correction / pred_cal（记录用）
  主模型_候选校准_<day>.csv   hour_ending + forecast_main（提交表输入）
台账：main_candidate_history.csv（逐日 pred/actual，实际值出清后回填）

用法：
  python scripts/predict_main_candidate_cal.py --day 2026-12-03
  python scripts/predict_main_candidate_cal.py --day 2026-12-03 --fill-actual
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ablate_residual_pct as base  # noqa: E402  fit_predict / BASE / TARGET
import ablate_res_pct_share as share  # noqa: E402  add_shared_pct
import candidate_panel  # noqa: E402
from predict_1203_year_window import build_panel_from_wide  # noqa: E402

WIDE = ROOT / "data_raw" / "combined" / "master_wide_hourly.csv.gz"
OUTDIR = ROOT / "outputs" / "catboost_rolling"
HIST = OUTDIR / "main_candidate_history.csv"
FEATS = base.BASE + ["res_pct_share"]
LOOKBACK, SHRINK, CAL_HOURS = 7, 0.8, (15, 16)


def seed_history() -> pd.DataFrame:
    """首次运行：用 10-20~12-03 的候选回测预测初始化台账。"""
    if HIST.exists():
        return pd.read_csv(HIST, encoding="utf-8-sig")
    src = (ROOT / "outputs" / "feature_analysis"
           / "candidate_cal_hourly_2026-10-20_to_2026-12-03.csv")
    d = pd.read_csv(src, encoding="utf-8-sig")
    h = d[d.arm == "cand"][["operating_day", "hour_ending", "pred", "actual"]].copy()
    h = h.drop_duplicates(["operating_day", "hour_ending"], keep="last")
    h = h.sort_values(["operating_day", "hour_ending"])
    h.to_csv(HIST, index=False, encoding="utf-8-sig")
    print(f"seeded {HIST.name}  {len(h)} 行")
    return h


def training_frames(cand: pd.DataFrame, day: str):
    # 从净负荷列重算 res_pct_share：面板 CSV 回写有 1 ulp 级浮点差，
    # 可能改变树模型分箱切分；重算保证与回测逐值一致（结果与面板列差 ≤6e-17）。
    cand = candidate_panel.add_res_pct_share(cand)
    local = pd.to_datetime(cand["interval_start_local"], utc=True).dt.tz_convert(base.LA)
    cand = cand.copy()
    cand["operating_day"] = local.dt.strftime("%Y-%m-%d")
    cand["timestamp_unix_s"] = local.map(
        lambda t: np.nan if pd.isna(t) else int(t.timestamp()))
    cur = cand[(cand.operating_day >= base.TRAIN_START) & (cand.operating_day < day)
               & np.isfinite(cand[base.TARGET])]
    test = cand[cand.operating_day == day]
    if test.empty:
        raise SystemExit(f"主面板里没有运行日 {day}")

    w = build_panel_from_wide()
    w["operating_day"] = w["operating_day"].astype(str)
    w = share.add_shared_pct(w)
    lw = pd.to_datetime(w["interval_start_local"], utc=True).dt.tz_convert(base.LA)
    w["timestamp_unix_s"] = lw.map(lambda t: np.nan if pd.isna(t) else int(t.timestamp()))
    w["year"] = w["operating_day"].str[:4].astype(int)
    w["month"] = w["month"].astype(int)
    m = int(day[5:7])
    same = w[w.year.isin([2024, 2025]) & (w.month == m)
             & np.isfinite(w[base.TARGET])]
    train = pd.concat([cur, same], ignore_index=True)
    return train, test


def calibrate(hist: pd.DataFrame, day: str) -> tuple[dict[int, float], str]:
    prev = sorted([d for d in hist.operating_day.unique() if d < day])[-LOOKBACK:]
    if len(prev) < LOOKBACK:
        return {hh: 0.0 for hh in CAL_HOURS}, f"台账只有 {len(prev)} 天历史（需 {LOOKBACK}），未校准"
    h = hist[hist.operating_day.isin(prev)].copy()
    h["resid"] = h.pred - h.actual
    piv = h.pivot_table(index="operating_day", columns="hour_ending", values="resid")
    if len(piv) < LOOKBACK or any(
            not np.isfinite(piv.loc[d, hh])
            for d in piv.index for hh in CAL_HOURS if hh in piv.columns):
        return {hh: 0.0 for hh in CAL_HOURS}, "历史残差有空缺（实际 LMP 未齐），未校准"
    c = piv.mean() * SHRINK
    corr = {hh: float(c.get(hh, 0.0)) for hh in CAL_HOURS}
    note = (f"窗口 {prev[0]}~{prev[-1]}，HE15 {corr[15]:+.2f} / HE16 {corr[16]:+.2f}"
            f"（×{SHRINK}）")
    return corr, note


def append_history(pred: pd.DataFrame, day: str) -> pd.DataFrame:
    hist = seed_history()
    old = hist[hist.operating_day == day][["hour_ending", "actual"]]
    add = pred[["operating_day", "hour_ending", "pred"]].copy()
    add = add.merge(old, on="hour_ending", how="left")
    hist = pd.concat([hist[hist.operating_day != day], add], ignore_index=True)
    hist = hist.drop_duplicates(["operating_day", "hour_ending"], keep="last")
    hist = hist.sort_values(["operating_day", "hour_ending"])
    hist.to_csv(HIST, index=False, encoding="utf-8-sig")
    return hist


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", required=True)
    ap.add_argument("--fill-actual", action="store_true",
                    help="用宽表真实 DA LMP 回填台账里的 actual")
    args = ap.parse_args()

    hist = seed_history()
    if args.fill_actual:
        wide = pd.read_csv(WIDE, usecols=["operating_day", "hour_ending", "da_lmp"])
        hist = hist.merge(wide, on=["operating_day", "hour_ending"], how="left",
                          suffixes=("", "_w"))
        hist["actual"] = hist["actual"].fillna(hist["da_lmp"])
        hist = hist.drop(columns=["da_lmp"])
        hist.to_csv(HIST, index=False, encoding="utf-8-sig")

    cand = candidate_panel.ensure_candidate_panel()
    train, test = training_frames(cand, args.day)
    pred = base.fit_predict(train, test, FEATS)

    out = pd.DataFrame({
        "operating_day": args.day,
        "hour_ending": test["hour_ending"].astype(int).to_numpy(),
        "pred": pred,
    }).sort_values("hour_ending").reset_index(drop=True)

    corr, note = calibrate(hist, args.day)
    out["correction"] = out.hour_ending.map(lambda x: corr.get(int(x), 0.0))
    out["pred_cal"] = out.pred - out.correction

    detail = OUTDIR / f"候选校准预测_{args.day}.csv"
    out.to_csv(detail, index=False, encoding="utf-8-sig")
    sub = out[["operating_day", "hour_ending"]].copy()
    sub["forecast_main"] = out["pred_cal"]
    sub_path = OUTDIR / f"主模型_候选校准_{args.day}.csv"
    sub.to_csv(sub_path, index=False, encoding="utf-8-sig")

    append_history(out, args.day)

    print(f"{args.day} 主模型（候选+校准）  训练 {len(train)} 行  {note}")
    print(f"  原始   区间 {out.pred.min():.2f} ~ {out.pred.max():.2f}  均值 {out.pred.mean():.2f}")
    print(f"  校准后 区间 {out.pred_cal.min():.2f} ~ {out.pred_cal.max():.2f}  "
          f"均值 {out.pred_cal.mean():.2f}")
    print(f"  written {detail.name}, {sub_path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
