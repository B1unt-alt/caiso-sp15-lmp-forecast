#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""每日三版预测：旧主模型 / 影子模型 / 旧主模型+校准（均为对照）。

**2026-12-03 起生产主模型已换为候选（res_pct_share+同月）+ HE15–16 校准，
见 `scripts/predict_main_candidate_cal.py`；本脚本仅作历史对照。**

主模型：调用 `三模型均权_直接读取文件(3).py` 的 predict_last24（默认参数）。
影子模型：同结构，调优参数（LGBM n=600/lr=0.03/leaves=8/depth=5；GBDT n=400/lr=0.05/depth=2/min_leaf=10）。
校准版：对主模型做「方向门控残差校准」
  - 取近 7 天同一小时的残差均值 c；
  - HE15–16 始终修正（偏差稳定）；其他小时要求 ≥6/7 天同号才修正；
  - pred_cal = pred - c。

台账 `prediction_ledger.csv` 记录每天的预测（operating_day, hour_ending, model, pred），
校准从台账取近 7 天，实际值从宽表取。

输出：
    三模型均权_主模型_YYYY-MM-DD.csv
    三模型均权_影子模型_YYYY-MM-DD.csv
    三模型均权_主模型_校准_YYYY-MM-DD.csv

用法：
  python scripts/predict_both_models.py --day 2026-11-26
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import GradientBoostingRegressor
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data_raw" / "panel" / "面板回归-最终确定版本 (2)(2).csv"
WIDE = ROOT / "data_raw" / "combined" / "master_wide_hourly.csv.gz"
OUTDIR = ROOT / "outputs" / "catboost_rolling"
MAIN_MODEL = ROOT / "scripts" / "三模型均权_直接读取文件(3).py"
TIME = "interval_start_local"
TARGET = "lmp_dam_usd_mwh"
TRAIN_START = "2026-01-01"
LA = ZoneInfo("America/Los_Angeles")

CAT_MAIN = dict(iterations=600, depth=4, learning_rate=0.08, l2_leaf_reg=3, rsm=1.0,
                loss_function="RMSE", random_seed=42, verbose=0, thread_count=2,
                allow_writing_files=False)
LGB_MAIN = dict(objective="regression", n_estimators=200, learning_rate=0.05, max_depth=3,
                 num_leaves=8, min_child_samples=20, random_state=42, n_jobs=2,
                 deterministic=True, force_col_wise=True, verbosity=-1)
GBDT_MAIN = dict(n_estimators=200, learning_rate=0.05, max_depth=3, min_samples_leaf=20,
                 subsample=1.0, loss="squared_error", n_iter_no_change=None, random_state=42)
LGB_SHADOW = dict(objective="regression", n_estimators=200, learning_rate=0.05, max_depth=3,
                  num_leaves=8, min_child_samples=20, random_state=42, n_jobs=2,
                  deterministic=True, force_col_wise=True, verbosity=-1)
GBDT_SHADOW = dict(n_estimators=200, learning_rate=0.05, max_depth=3, min_samples_leaf=20,
                   subsample=1.0, loss="squared_error", n_iter_no_change=None, random_state=42)

CAL_LOOKBACK = 7
CAL_HOURS = {14, 15, 16, 17}  # 用户指定 2026-11-26：修 HE14–17
MAIN_W_CAT = 0.7  # 主模型融合权重：CatBoost 70% + LightGBM 30%
MAIN_SEEDS = [42, 7, 2024]  # 主模型种子平均（37 天验证：−0.056）
CAL_SHRINK = 0.8  # 校正量收缩系数（0.8 在 37 天验证中兼顾收益与稳定性）


def load_module():
    spec = importlib.util.spec_from_file_location("m3", MAIN_MODEL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _prep(frame: pd.DataFrame):
    """统一特征处理：最后 24 行为预测集，前面为训练集。"""
    feats = [c for c in frame.columns if c not in (TIME, TARGET)]
    local = pd.to_datetime(frame[TIME], utc=True).dt.tz_convert(LA)
    numeric = frame.drop(columns=[TIME]).apply(pd.to_numeric, errors="coerce")
    numeric["timestamp_unix_s"] = local.map(lambda t: np.nan if pd.isna(t) else int(t.timestamp()))
    feats = [f if f != TIME else "timestamp_unix_s" for f in feats]
    if "timestamp_unix_s" not in feats:
        feats.append("timestamp_unix_s")
    cut = len(frame) - 24
    hist = numeric.iloc[:cut]
    test_x = numeric[feats].iloc[cut:]
    ok = np.isfinite(hist).all(axis=1)
    after = local.iloc[:cut].ge(pd.Timestamp(TRAIN_START, tz=LA))
    train = hist[ok & after]
    return train, test_x, local, cut, feats


def main_predict(frame: pd.DataFrame) -> pd.DataFrame:
    """主模型（用户指定，2026-11-26 起）：旧均权 = LightGBM + GBDT 五五融合。"""
    train, test_x, local, cut, feats = _prep(frame)
    with threadpool_limits(limits=1, user_api="blas"):
        m1 = LGBMRegressor(**LGB_MAIN).fit(train[feats], train[TARGET])
        m2 = GradientBoostingRegressor(**GBDT_MAIN).fit(train[feats], train[TARGET])
        pred = 0.5 * m1.predict(test_x) + 0.5 * m2.predict(test_x)
    return pd.DataFrame({"interval_start_local": local.iloc[cut:].astype(str).to_numpy(),
                         "lmp_dam_usd_mwh": pred})


def shadow_predict(frame: pd.DataFrame) -> pd.DataFrame:
    """影子模型（对照）：3 种子 70% CatBoost + 30% LightGBM。"""
    train, test_x, local, cut, feats = _prep(frame)
    with threadpool_limits(limits=1, user_api="blas"):
        cats = [CatBoostRegressor(**{**CAT_MAIN, "random_seed": s}).fit(train[feats], train[TARGET]).predict(test_x)
                for s in MAIN_SEEDS]
        lgbs = [LGBMRegressor(**{**LGB_SHADOW, "random_state": s}).fit(train[feats], train[TARGET]).predict(test_x)
                for s in MAIN_SEEDS]
        pred = MAIN_W_CAT * np.mean(cats, axis=0) + (1 - MAIN_W_CAT) * np.mean(lgbs, axis=0)
    return pd.DataFrame({"interval_start_local": local.iloc[cut:].astype(str).to_numpy(),
                         "lmp_dam_usd_mwh": pred})


def to_long(df: pd.DataFrame, day: str, model: str) -> pd.DataFrame:
    t = pd.to_datetime(df[TIME], utc=True).dt.tz_convert(LA)
    return pd.DataFrame({"operating_day": day,
                         "hour_ending": t.dt.hour + 1,
                         "model": model,
                         "pred": pd.to_numeric(df[TARGET], errors="coerce").to_numpy()})


def append_ledger(rows: pd.DataFrame, path: Path) -> pd.DataFrame:
    if path.exists():
        led = pd.read_csv(path, encoding="utf-8-sig")
        led = pd.concat([led, rows], ignore_index=True)
    else:
        led = rows.copy()
    led = led.drop_duplicates(["operating_day", "hour_ending", "model"], keep="last")
    led = led.sort_values(["operating_day", "model", "hour_ending"])
    led.to_csv(path, index=False, encoding="utf-8-sig")
    return led


def calibrate(led: pd.DataFrame, wide: pd.DataFrame, day: str) -> tuple[pd.Series | None, str]:
    """返回 (校正量 Series, 说明)。数据不足时返回 (None, reason)。"""
    hist_days = sorted([d for d in led.operating_day.unique() if d < day])[-CAL_LOOKBACK:]
    if len(hist_days) < CAL_LOOKBACK:
        return None, f"台账只有 {len(hist_days)} 天历史（需 {CAL_LOOKBACK}）"
    h = led[(led.model == "main") & led.operating_day.isin(hist_days)]
    a = wide[wide.operating_day.isin(hist_days)][["operating_day", "hour_ending", "da_lmp"]]
    m = h.merge(a, on=["operating_day", "hour_ending"], how="inner")
    m["resid"] = m.pred - m.da_lmp
    piv = m.pivot_table(index="operating_day", columns="hour_ending", values="resid")
    if piv.isna().any().any() or len(piv) < CAL_LOOKBACK:
        return None, "历史残差有空缺（实际 LMP 未齐）"
    c = piv.mean() * CAL_SHRINK
    keep = pd.Series([he in CAL_HOURS for he in c.index], index=c.index)
    c = c.where(keep, 0.0)
    note = (f"窗口 {hist_days[0]}~{hist_days[-1]}，修正 HE{min(CAL_HOURS)}-{max(CAL_HOURS)}，"
            f"收缩 {CAL_SHRINK}")
    return c, note


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default=str(PANEL))
    ap.add_argument("--wide", default=str(WIDE))
    ap.add_argument("--day", default=None, help="运行日；默认面板最后一天")
    ap.add_argument("--outdir", default=str(OUTDIR))
    ap.add_argument("--no-calibrate", action="store_true")
    args = ap.parse_args()

    panel = Path(args.panel)
    frame = pd.read_csv(panel, encoding="utf-8-sig")
    t = pd.to_datetime(frame[TIME], utc=True).dt.tz_convert(LA)
    day = args.day or t.dt.strftime("%Y-%m-%d").max()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    main_path = outdir / f"三模型均权_主模型_{day}.csv"
    shadow_path = outdir / f"三模型均权_影子模型_{day}.csv"
    cal_path = outdir / f"三模型均权_主模型_校准_{day}.csv"

    main_res = main_predict(frame)
    main_res.to_csv(main_path, index=False, encoding="utf-8-sig")
    sh = shadow_predict(frame)
    sh.to_csv(shadow_path, index=False, encoding="utf-8-sig")

    ledger_path = outdir / "prediction_ledger.csv"
    led = append_ledger(pd.concat([to_long(main_res, day, "main"),
                                   to_long(sh, day, "shadow")], ignore_index=True), ledger_path)

    print(f"day={day}")
    print(f"  主模型   -> {main_path.name}   均值 {pd.to_numeric(main_res[TARGET], errors='coerce').mean():.2f}")
    print(f"  影子模型 -> {shadow_path.name}   均值 {pd.to_numeric(sh[TARGET], errors='coerce').mean():.2f}")

    if not args.no_calibrate:
        wide = pd.read_csv(args.wide, usecols=["operating_day", "hour_ending", "da_lmp"])
        c, note = calibrate(led, wide, day)
        if c is None:
            print(f"  校准跳过：{note}")
        else:
            cal = main_res.copy()
            he = pd.to_datetime(cal[TIME], utc=True).dt.tz_convert(LA).dt.hour + 1
            cc = c.reindex(he.to_numpy()).fillna(0.0).to_numpy()
            cal[TARGET] = pd.to_numeric(cal[TARGET], errors="coerce").to_numpy() - cc
            cal.to_csv(cal_path, index=False, encoding="utf-8-sig")
            print(f"  校准版   -> {cal_path.name}   均值 {pd.to_numeric(cal[TARGET], errors='coerce').mean():.2f}")
            print(f"    {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
