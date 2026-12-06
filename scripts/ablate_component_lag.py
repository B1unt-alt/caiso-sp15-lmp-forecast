#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""实验：把「D-1 的 LMP 分量（同小时）」加进面板，看能否改善预测。

**口径说明（重要）**：
  D 日的 LMP 分量 = 标签本身（LMP = ENERGY + CONG + LOSS + GHG），属于泄漏，不能做特征。
  这里用的是 **D-1** 的同小时分量：D-1 的日前价在 D-2 13:00 已出清，D 日截止（D-1 10:00）时已知，
  合规。理论上它能捕捉「碳附加费 / 拥堵」这类持续性分量。

实验臂：
  base   生产面板 14 列
  lag1   + 上一日同小时的 LMP / ENERGY / CONG / LOSS / GHG（5 个）
  lag1d  + 上一日**日均**的 CONG / GHG（2 个，日级信号）

模型：生产影子模型（3 种子 70% CatBoost + 30% LGB），逐日滚动，只用 D 之前的样本训练。

用法：
  python scripts/ablate_component_lag.py --start 2026-10-20 --end 2026-12-01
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
COMP = ROOT / "data_raw" / "combined" / "oasis_lmp_dam_sp15_wide.csv.gz"
OUTDIR = ROOT / "outputs" / "catboost_rolling"
LA = "America/Los_Angeles"
TARGET = "lmp_dam_usd_mwh"
SAME_HOUR = {"LMP": "lmp_lag1", "LMP_ENERGY": "energy_lag1",
             "LMP_CONGESTION": "cong_lag1", "LMP_LOSS": "loss_lag1",
             "LMP_GHG": "ghg_lag1"}
DAY_AGG = {"LMP_CONGESTION": "cong_d1_mean", "LMP_GHG": "ghg_d1_mean"}


def load_pbm():
    spec = importlib.util.spec_from_file_location(
        "pbm", ROOT / "scripts" / "predict_both_models.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_panels():
    panel = pd.read_csv(PANEL, encoding="utf-8-sig")
    day = (pd.to_datetime(panel["interval_start_local"], utc=True)
           .dt.tz_convert(LA).dt.strftime("%Y-%m-%d"))
    panel["_day"] = day

    comp = pd.read_csv(COMP, encoding="utf-8-sig")
    comp = comp.rename(columns={"hour_ending": "hour_ending"})
    comp["_day"] = comp["operating_day"].astype(str)
    comp["hour_ending"] = comp["hour_ending"].astype(int)

    # 前一日 = 面板里出现的上一个运行日（按真实日期前推，避免周末断档）
    days = sorted(panel["_day"].unique())
    prev = {d: days[i - 1] for i, d in enumerate(days) if i > 0}

    lag = comp[["_day", "hour_ending"] + list(SAME_HOUR)].copy()
    lag = lag.rename(columns={"_day": "_prev_day", **SAME_HOUR})
    agg = (comp.groupby("_day")[list(DAY_AGG)].mean()
           .rename(columns=DAY_AGG).reset_index().rename(columns={"_day": "_prev_day"}))

    panel["_prev_day"] = panel["_day"].map(prev)
    p_lag = panel.merge(lag, on=["_prev_day", "hour_ending"], how="left")
    p_lag = p_lag.merge(agg, on="_prev_day", how="left")

    extra_same = list(SAME_HOUR.values())
    extra_day = list(DAY_AGG.values())
    out = {
        "base": panel.drop(columns=["_day", "_prev_day"]),
        "lag1": p_lag.drop(columns=["_day", "_prev_day"]),
        "lag1d": p_lag.drop(columns=["_day", "_prev_day", *extra_same]),
    }
    return out, day.to_numpy(), extra_same, extra_day


def roll(pbm, frame, day_arr, test_days, tag):
    rows = []
    t0 = time.time()
    for i, d in enumerate(test_days, 1):
        res = pbm.shadow_predict(frame[day_arr <= d])
        he = pd.to_numeric(frame.loc[day_arr <= d, "hour_ending"].iloc[-24:],
                           errors="coerce").astype(int).to_numpy()
        rows.append(pd.DataFrame({"operating_day": d, "hour_ending": he,
                                  "pred": np.asarray(res[TARGET], dtype=float)}))
        print(f"  {tag} [{i}/{len(test_days)}] {d} ({time.time()-t0:.0f}s)", flush=True)
    return pd.concat(rows, ignore_index=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-10-20")
    ap.add_argument("--end", default=None)
    args = ap.parse_args()

    pbm = load_pbm()
    panels, day_arr, extra_same, extra_day = build_panels()
    days = sorted(set(day_arr))
    end = args.end or days[-1]
    test_days = [d for d in days if args.start <= d <= end]
    print(f"面板 {len(day_arr)} 行 | 测试 {len(test_days)} 天（{test_days[0]}~{test_days[-1]}）")
    wide = pd.read_csv(ROOT / "data_raw" / "combined" / "master_wide_hourly.csv.gz",
                       usecols=["operating_day", "hour_ending", "da_lmp"])

    out = {}
    for tag, frame in panels.items():
        cols = [c for c in extra_same + extra_day if c in frame.columns]
        n_miss = int(frame[cols].isna().sum().sum()) if cols else 0
        print(f"\n=== {tag}（缺失 {n_miss} 个滞后值）===", flush=True)
        p = roll(pbm, frame, day_arr, test_days, tag)
        m = p.merge(wide, on=["operating_day", "hour_ending"], how="left")
        m["e"] = m.pred - m.da_lmp
        out[tag] = m.groupby("operating_day").apply(
            lambda g: np.sqrt((g.e ** 2).mean()), include_groups=False)

    R = pd.DataFrame(out)
    R.to_csv(OUTDIR / "component_lag_daily.csv", encoding="utf-8-sig")
    print("\n=== 日均 RMSE ===")
    for tag in R.columns:
        delta = R[tag] - R["base"]
        print(f"  {tag:6s} {R[tag].mean():.4f}  (中位 {R[tag].median():.4f}, 最差 {R[tag].max():.4f}, "
              f"vs base {delta.mean():+.4f}, 改善 {int((delta<0).sum())}/{len(delta)})")
    print()
    print(R.round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
