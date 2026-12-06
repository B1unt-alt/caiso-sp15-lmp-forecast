#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""消融：给生产主模型（LGB+GBDT 五五融合）加 8 个「日级块统计」特征。

日级统计全部由生产面板已有列算出（不引入新数据源，截止前均可得）：
  日负荷(2DA) 均值/最大/最小、日光伏均值/最大、日残差(2DA) 均值/最小/标准差

不修改生产脚本，也不改生产面板；加特征后的面板另存一份。

用法：
  python scripts/ablate_day_features.py                       # 默认 10-20~最新
  python scripts/ablate_day_features.py --start 2026-11-22    # 只看最近几天
  python scripts/ablate_day_features.py --write-panel         # 同时落盘增强面板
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
TARGET = "lmp_dam_usd_mwh"

AGG = {
    "d_load2da_mean": ("load_2da_mw", "mean"),
    "d_load2da_max": ("load_2da_mw", "max"),
    "d_load2da_min": ("load_2da_mw", "min"),
    "d_solar_mean": ("solar_dam_mw", "mean"),
    "d_solar_max": ("solar_dam_mw", "max"),
    "d_res2da_mean": ("residual_load_2da_mw", "mean"),
    "d_res2da_min": ("residual_load_2da_mw", "min"),
    "d_res2da_std": ("residual_load_2da_mw", "std"),
}


def load_pbm():
    spec = importlib.util.spec_from_file_location(
        "pbm", ROOT / "scripts" / "predict_both_models.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def add_day_features(df: pd.DataFrame, day_arr) -> pd.DataFrame:
    out = df.copy()
    tmp = out.groupby(pd.Series(day_arr, index=out.index))
    for name, (col, how) in AGG.items():
        out[name] = tmp[col].transform(how)
    return out


def add_shape_features(df: pd.DataFrame, day_arr) -> pd.DataFrame:
    """4 个「形状描述」：谷底/光伏正午水平、残差最低点出现在第几小时、早间爬坡。"""
    rows = []
    d = df.copy()
    d["_day"] = day_arr
    d["_he"] = pd.to_numeric(d["hour_ending"], errors="coerce")
    for day, g in d.groupby("_day"):
        g = g.set_index("_he").sort_index()
        rows.append({
            "_day": day,
            "d_solar_mid": g.loc[10:15, "solar_dam_mw"].mean(),
            "d_res_mid": g.loc[10:16, "residual_load_2da_mw"].mean(),
            "d_res_min_hour": float(g["residual_load_2da_mw"].idxmin()),
            "d_ramp": float(g.loc[9, "load_2da_mw"] - g.loc[1, "load_2da_mw"]),
        })
    s = pd.DataFrame(rows)
    out = d.merge(s, on="_day").drop(columns=["_day", "_he"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-10-20")
    ap.add_argument("--end", default=None)
    ap.add_argument("--write-panel", action="store_true")
    args = ap.parse_args()

    pbm = load_pbm()
    panel = pd.read_csv(PANEL, encoding="utf-8-sig")
    day_arr = (pd.to_datetime(panel["interval_start_local"], utc=True)
               .dt.tz_convert(LA).dt.strftime("%Y-%m-%d")).to_numpy()
    aug = add_day_features(panel, day_arr)

    days = sorted(set(day_arr))
    end = args.end or days[-1]
    test_days = [d for d in days if args.start <= d <= end]
    print(f"测试窗口 {test_days[0]} ~ {test_days[-1]}（{len(test_days)} 天）")

    wide = pd.read_csv(WIDE, usecols=["operating_day", "hour_ending", "da_lmp"])

    def roll(frame: pd.DataFrame, tag: str) -> pd.DataFrame:
        rows = []
        for d in test_days:
            sub = frame[day_arr <= d]
            res = pbm.main_predict(sub)
            he = (pd.to_datetime(res["interval_start_local"], utc=True)
                  .dt.tz_convert(LA).dt.hour + 1).to_numpy()
            pred = pd.DataFrame({"operating_day": d, "hour_ending": he,
                                 "pred": res[TARGET].to_numpy()})
            rows.append(pred)
        p = pd.concat(rows, ignore_index=True).merge(
            wide, on=["operating_day", "hour_ending"], how="left")
        p["e"] = p.pred - p.da_lmp
        daily = p.groupby("operating_day").apply(
            lambda g: pd.Series({"rmse": np.sqrt((g.e ** 2).mean()),
                                 "mae": g.e.abs().mean(), "bias": g.e.mean()}),
            include_groups=False)
        daily["arm"] = tag
        return p, daily

    shape = add_shape_features(panel, day_arr)
    both = add_day_features(shape, day_arr)

    arms = {"baseline": panel, "agg8": aug, "shape4": shape, "agg8+shape4": both}
    daily = []
    for tag, fr in arms.items():
        _, dd = roll(fr, tag)
        daily.append(dd.reset_index())
    D = pd.concat(daily, ignore_index=True)
    D.to_csv(OUTDIR / "dayagg_ablation_daily.csv", index=False, encoding="utf-8-sig")

    piv = D.pivot(index="operating_day", columns="arm", values="rmse")
    print("\n日均 RMSE")
    for tag in arms:
        s = piv[tag]
        delta = s - piv["baseline"]
        print(f"  {tag:12s} {s.mean():.4f}  (中位 {s.median():.4f}, 最差 {s.max():.4f}, "
              f"vs基线 {delta.mean():+.4f}, 改善 {int((delta < 0).sum())}/{len(delta)})")
    comp = piv.loc[[d for d in piv.index if d >= "2026-11-23"]]
    if len(comp):
        print(f"\n比赛窗口（{comp.index[0]} 起，{len(comp)} 天）")
        for tag in arms:
            print(f"  {tag:12s} {comp[tag].mean():.4f}  ({(comp[tag] - comp.baseline).mean():+.4f})")

    if args.write_panel:
        out = ROOT / "data_raw" / "panel" / "面板回归_含日级统计_2026.csv"
        aug.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"\nwritten panel {out.name}  ({aug.shape[0]} 行 x {aug.shape[1]} 列)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
