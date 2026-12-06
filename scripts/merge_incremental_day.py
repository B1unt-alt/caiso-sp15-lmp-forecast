#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把某数据集「新下载的单日分片」增量并入 combined，避免全量重算 23 张表。

用法：
  python scripts/merge_incremental_day.py --dataset load_dam --day 2026-11-22
  python scripts/merge_incremental_day.py --dataset outage --day 2026-11-22

规则与 combine_oasis 一致：按 BIZ_KEYS 去重、source_file 升序保留最新、
时间戳标准化（interval_start_utc / operating_day / hour_ending 直接取 OPR_HR）。
只解析 chunk_start == day 的新分片；其余历史行沿用现有 combined。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from download_caiso_data import BIZ_KEYS, LA, log, read_oasis_csv  # noqa: E402

COMB = ROOT / "data_raw" / "combined"
OASIS = ROOT / "data_raw" / "oasis"


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    if "INTERVALSTARTTIME_GMT" not in df.columns:
        raise SystemExit("缺少 INTERVALSTARTTIME_GMT，无法标准化")
    df["interval_start_utc"] = pd.to_datetime(df["INTERVALSTARTTIME_GMT"], utc=True,
                                              errors="coerce")
    df["interval_start_local"] = df["interval_start_utc"].dt.tz_convert(LA)
    df["operating_day"] = df["interval_start_local"].dt.strftime("%Y-%m-%d")
    if "OPR_HR" in df.columns:
        df["hour_ending"] = pd.to_numeric(df["OPR_HR"], errors="coerce")
    else:
        df["hour_ending"] = df["interval_start_local"].dt.hour + 1
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="oasis 目录名，如 load_dam / outage")
    ap.add_argument("--day", required=True, help="新分片的 chunk_start，YYYY-MM-DD")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    ds = args.dataset
    raw_dir = OASIS / ds / "csv"
    files = sorted(raw_dir.glob(f"{args.day}_*.csv")) if raw_dir.exists() else []
    if not files:
        log(f"{ds}: 没有 chunk_start={args.day} 的原始分片")
        print(f"SKIP {ds}: no raw file for {args.day}")
        return 2

    frames = []
    for p in files:
        df = read_oasis_csv(p)
        if df.empty:
            log(f"{ds}: 解析为空 {p.name}")
            continue
        df["source_file"] = p.name
        frames.append(df)
    if not frames:
        print(f"SKIP {ds}: all raw files empty")
        return 2
    new = pd.concat(frames, ignore_index=True)
    new = normalize(new)

    out_path = COMB / f"oasis_{ds}.csv.gz"
    if out_path.exists():
        old = pd.read_csv(out_path, encoding="utf-8-sig", low_memory=False)
        before = len(old)
        merged = pd.concat([old, new], ignore_index=True)
    else:
        before = 0
        merged = new

    key = [c for c in BIZ_KEYS.get(ds, []) if c in merged.columns]
    if not key:
        key = [c for c in merged.columns if c != "source_file"]
    merged["_order"] = range(len(merged))
    merged = merged.sort_values(["source_file", "_order"], kind="mergesort")
    merged = merged.drop_duplicates(subset=key, keep="last")
    merged = merged.drop(columns="_order")
    # 旧 combined 里是字符串，新分片是 datetime；统一后再排序
    merged["interval_start_utc"] = pd.to_datetime(merged["interval_start_utc"],
                                                  utc=True, errors="coerce")
    merged = merged.sort_values("interval_start_utc", kind="mergesort").reset_index(drop=True)

    added = len(merged) - before
    day_rows = int((merged["operating_day"] == args.day).sum())
    log(f"{ds}: {before} -> {len(merged)} 行（净增 {added}），{args.day} 共 {day_rows} 行，"
        f"分片 {[p.name for p in files]}")

    if args.dry_run:
        print(f"DRY {ds}: would write {len(merged)} rows, day rows {day_rows}")
        return 0

    merged.to_csv(out_path, index=False, encoding="utf-8-sig", compression="gzip")
    print(f"OK {ds}: {before} -> {len(merged)} rows (net {added:+d}), "
          f"{args.day} rows={day_rows} -> {out_path.name}")

    # 电价数据需要同步重建 _wide（一行一个时段，各分量一列）；
    # build_master_wide.py 读的是 oasis_lmp_dam_sp15_wide.csv.gz。
    if ds in ("lmp_dam_sp15", "lmp_rtm_sp15") and "XML_DATA_ITEM" in merged.columns and "MW" in merged.columns:
        key_cols = [c for c in ["INTERVALSTARTTIME_GMT", "INTERVALENDTIME_GMT",
                                "OPR_DT", "OPR_HR", "NODE", "MARKET_RUN_ID",
                                "interval_start_utc", "interval_start_local",
                                "operating_day", "hour_ending"] if c in merged.columns]
        wide = merged.pivot_table(index=key_cols, columns="XML_DATA_ITEM",
                                  values="MW", aggfunc="first").reset_index()
        wide.columns.name = None
        wide = wide.rename(columns={"LMP_PRC": "LMP", "LMP_ENE_PRC": "LMP_ENERGY",
                                    "LMP_CONG_PRC": "LMP_CONGESTION",
                                    "LMP_LOSS_PRC": "LMP_LOSS", "LMP_GHG_PRC": "LMP_GHG"})
        wide_path = COMB / f"oasis_{ds}_wide.csv.gz"
        wide.to_csv(wide_path, index=False, encoding="utf-8-sig", compression="gzip")
        print(f"OK {ds}_wide: {len(wide)} rows -> {wide_path.name} "
              f"({args.day} rows={int((wide['operating_day'] == args.day).sum())})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
