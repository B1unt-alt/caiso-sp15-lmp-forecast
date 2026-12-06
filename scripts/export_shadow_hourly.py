#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""导出影子模型（及其 HE15–16 校准）的逐小时预测。

影子定义复用 `predict_both_models.shadow_predict`（3 种子 70% CatBoost + 30% LGB）。
校准 = 近 7 日**影子自己**的同小时残差均值 × 0.8，只作用于 HE15–16（滚动，无未来信息）。

夏令时回拨日（2026-11-01，25 个时段）用两个 24 行窗口拼出完整覆盖。

用法：
  python scripts/export_shadow_hourly.py --start 2026-10-20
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
LA = "America/Los_Angeles"
LOOKBACK, SHRINK, CAL_HOURS = 7, 0.8, (15, 16)


def load_pbm():
    spec = importlib.util.spec_from_file_location(
        "pbm", ROOT / "scripts" / "predict_both_models.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def to_series(local: pd.Series, values) -> pd.Series:
    he = pd.to_datetime(local, utc=True).dt.tz_convert(LA).dt.hour + 1
    return pd.Series(pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(),
                     index=he.to_numpy()).sort_index()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-10-20")
    ap.add_argument("--end", default=None)
    ap.add_argument("--outdir", default=str(OUTDIR))
    args = ap.parse_args()

    pbm = load_pbm()
    panel = pd.read_csv(PANEL, encoding="utf-8-sig")
    day_arr = (pd.to_datetime(panel["interval_start_local"], utc=True)
               .dt.tz_convert(LA).dt.strftime("%Y-%m-%d")).to_numpy()
    all_days = sorted(set(day_arr))
    end = args.end or all_days[-1]
    targets = [d for d in all_days if args.start <= d <= end]

    he_arr = pd.to_numeric(panel["hour_ending"], errors="coerce").to_numpy()
    n = len(panel)
    # 预测值按「面板行号」记录——回拨日 HE 会重复，不能从时间戳反推
    pos_pred: dict[int, float] = {}
    for i, d in enumerate(targets, 1):
        end = int(np.max(np.nonzero(day_arr <= d)[0]))
        frames = [end]
        if int((day_arr == d).sum()) == 25:  # 回拨日：再跑一个少一行的窗口覆盖首个时段
            frames.append(end - 1)
        for e in frames:
            if e + 1 < 48:
                continue
            res = pbm.shadow_predict(panel.iloc[:e + 1])
            vals = pd.to_numeric(res[pbm.TARGET], errors="coerce").to_numpy()
            start = e + 1 - len(vals)
            for k, v in enumerate(vals):
                pos = start + k
                # 回拨日：第一个窗口的训练集含当天 HE1，只用它补最后一个时段（HE25）
                if len(frames) == 2 and e == end and pos != end:
                    continue
                pos_pred[pos] = float(v)
        got = sum(1 for p in pos_pred if day_arr[p] == d and p < n)
        print(f"  [{i}/{len(targets)}] {d} rows={int((day_arr == d).sum())} covered={got}", flush=True)

    rows = [{"operating_day": day_arr[p], "hour_ending": int(he_arr[p]), "shadow": v}
            for p, v in sorted(pos_pred.items())
            if day_arr[p] in set(targets)]
    P = pd.DataFrame(rows)
    wide = pd.read_csv(WIDE, usecols=["operating_day", "hour_ending", "da_lmp"])
    P = P.merge(wide, on=["operating_day", "hour_ending"], how="left")
    P["resid"] = P.shadow - P.da_lmp

    piv = P.pivot(index="operating_day", columns="hour_ending", values="shadow")
    apr = P.pivot(index="operating_day", columns="hour_ending", values="da_lmp")
    rpiv = (piv - apr)
    days = list(piv.index)
    corr = {}
    for i, d in enumerate(days):
        prev = days[max(0, i - LOOKBACK):i]
        c = rpiv.loc[prev].mean() * SHRINK if len(prev) == LOOKBACK else pd.Series(0.0, index=piv.columns)
        corr[d] = c

    P["correction"] = 0.0
    for d, c in corr.items():
        m = P.operating_day == d
        for he in CAL_HOURS:
            P.loc[m & (P.hour_ending == he), "correction"] = c.get(he, 0.0)
    P["shadow_cal"] = P.shadow - P.correction
    P = P[["operating_day", "hour_ending", "da_lmp", "shadow", "shadow_cal", "correction"]]
    P = P.rename(columns={"da_lmp": "actual"}).sort_values(["operating_day", "hour_ending"])

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    p_long = out / f"影子逐小时_含校准_{targets[0]}_to_{targets[-1]}.csv"
    P.to_csv(p_long, index=False, encoding="utf-8-sig")

    ok = P.dropna(subset=["actual"])
    e1 = (ok.shadow - ok.actual).dropna()
    e2 = (ok.shadow_cal - ok.actual).dropna()
    daily = (ok.assign(e1=ok.shadow - ok.actual, e2=ok.shadow_cal - ok.actual)
             .groupby("operating_day")
             .apply(lambda g: pd.Series({"raw": np.sqrt((g.e1 ** 2).mean()),
                                         "cal": np.sqrt((g.e2 ** 2).mean())}),
                    include_groups=False))
    print(f"\n{targets[0]} ~ {targets[-1]}  行={len(P)}  有真值={len(ok)}")
    print(f"pooled RMSE  原始 {np.sqrt((e1 ** 2).mean()):.4f}  校准 {np.sqrt((e2 ** 2).mean()):.4f}")
    print(f"日均 RMSE    原始 {daily.raw.mean():.4f}  校准 {daily.cal.mean():.4f}")
    print(f"written {p_long.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
