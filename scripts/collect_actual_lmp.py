#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 SP15 日前真实 LMP 汇总成一张表（含四个分量），供复盘/算分用。

数据源：`data_raw/combined/oasis_lmp_dam_sp15_wide.csv.gz`（官方 PRC_LMP DAM，
一次下载后由 `merge_incremental_day.py` 增量维护）。

产出（默认到 `outputs/catboost_rolling/`）：
  真实DA_LMP_逐小时.csv   长表：operating_day, hour_ending, lmp, mce/mcc/mcl/mghg
  真实DA_LMP_宽表.csv     宽表：一行一个运行日，24 列 HE1–HE24

用法：
  python scripts/collect_actual_lmp.py                       # 比赛窗口 2026-11-23 至今
  python scripts/collect_actual_lmp.py --start 2026-09-01    # 从面板起点开始
  python scripts/collect_actual_lmp.py --start 2024-01-01 --end 2024-12-31 --tag 2024
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data_raw" / "combined" / "oasis_lmp_dam_sp15_wide.csv.gz"
OUTDIR = ROOT / "outputs" / "catboost_rolling"
NODE = "TH_SP15_GEN-APND"
COMPONENTS = {"LMP_ENERGY": "mce", "LMP_CONGESTION": "mcc",
              "LMP_LOSS": "mcl", "LMP_GHG": "mghg"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-11-23", help="起始运行日（含）")
    ap.add_argument("--end", default=None, help="结束运行日（含）；默认数据里最新一天")
    ap.add_argument("--outdir", default=str(OUTDIR))
    ap.add_argument("--tag", default="", help="文件名后缀，如 2024")
    args = ap.parse_args()

    df = pd.read_csv(SRC, encoding="utf-8-sig")
    if "NODE" in df.columns:
        df = df[df["NODE"] == NODE]
    df = df[df["operating_day"].astype(str) >= args.start]
    if args.end:
        df = df[df["operating_day"].astype(str) <= args.end]
    if df.empty:
        raise SystemExit(f"{SRC}: 区间 {args.start}~{args.end or '最新'} 没有数据")

    df = df.drop_duplicates(["operating_day", "hour_ending"], keep="last")
    df = df.sort_values(["operating_day", "hour_ending"])

    long = df[["operating_day", "hour_ending", "interval_start_local", "LMP"]].copy()
    long = long.rename(columns={"LMP": "lmp_dam_usd_mwh"})
    for src, dst in COMPONENTS.items():
        if src in df.columns:
            long[dst] = df[src].to_numpy()
    long["hour_ending"] = long["hour_ending"].astype(int)

    # 完整性：每天应 24 个时段（冬令时）；不足就列出，不静默
    per_day = long.groupby("operating_day")["hour_ending"].nunique()
    bad = per_day[per_day != 24]
    n_missing = int(long["lmp_dam_usd_mwh"].isna().sum())

    wide = (long.pivot(index="operating_day", columns="hour_ending",
                       values="lmp_dam_usd_mwh")
            .reindex(columns=range(1, 25)))
    wide.columns = [f"HE{c}" for c in wide.columns]
    wide = wide.reset_index()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    suf = f"_{args.tag}" if args.tag else ""
    p_long = outdir / f"真实DA_LMP_逐小时{suf}.csv"
    p_wide = outdir / f"真实DA_LMP_宽表{suf}.csv"
    long.to_csv(p_long, index=False, encoding="utf-8-sig")
    wide.to_csv(p_wide, index=False, encoding="utf-8-sig")

    print(f"days={len(per_day)}  {per_day.index.min()} ~ {per_day.index.max()}  "
          f"hours={len(long)}  dup=0  lmp_nan={n_missing}")
    if len(bad):
        print("WARN 这些天不是 24 个时段: " + ", ".join(f"{d}={n}" for d, n in bad.items()))
    stats = long["lmp_dam_usd_mwh"]
    print(f"lmp  min={stats.min():.2f}  max={stats.max():.2f}  mean={stats.mean():.2f}")
    print(f"written {p_long.name}  ({len(long)} 行)")
    print(f"written {p_wide.name}  ({len(wide)} 行 x 25 列)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
