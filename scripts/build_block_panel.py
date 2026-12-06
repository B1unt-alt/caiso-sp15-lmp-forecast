#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""构建「块状模型」实验面板：2026-01-01 至今，逐小时一行。

与生产面板的区别：多保留了日前负荷 `load_dam_mw` 与 `residual_load_dam_mw`，
共 13 个特征 + 1 个目标，供「一天一个样本（24×F → 24）」的块状模型使用。

数据源：`data_raw/combined/master_wide_hourly.csv.gz`（已含 2026 全部数据）。
只取 `is_feature_only == 0` 且六个能源特征齐全的日。

用法：
  python scripts/build_block_panel.py
  python scripts/build_block_panel.py --start 2026-01-01 --end 2026-11-27
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WIDE = ROOT / "data_raw" / "combined" / "master_wide_hourly.csv.gz"
OUT = ROOT / "data_raw" / "panel" / "面板回归_块状_2026.csv"

FEATURES = ["month", "day", "weekday", "is_weekend", "is_holiday",
            "load_2da_mw", "load_7da_mw", "load_dam_mw",
            "solar_dam_mw", "wind_dam_mw", "ren_dam_mw",
            "residual_load_dam_mw", "residual_load_2da_mw"]
TARGET = "lmp_dam_usd_mwh"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    w = pd.read_csv(WIDE)
    d = w[(w.operating_day >= args.start) & (w.is_feature_only == 0)].copy()
    if args.end:
        d = d[d.operating_day <= args.end]
    d["day"] = pd.to_datetime(d.operating_day).dt.day
    d = d.rename(columns={"da_lmp": TARGET})
    d["hour_ending"] = pd.to_numeric(d["hour_ending"], errors="coerce").astype("Int64")

    keep = ["operating_day", "hour_ending"] + FEATURES + [TARGET]
    d = d[keep].sort_values(["operating_day", "hour_ending"]).reset_index(drop=True)

    # 每天必须 24 个时段、特征与目标齐全
    g = d.groupby("operating_day")
    full = g[TARGET].transform(lambda s: s.notna().sum()) == 24
    okday = d.assign(_ok=full).groupby("operating_day")["_ok"].first()
    bad_full = sorted(okday[~okday].index.tolist())
    d = d[d.operating_day.isin(okday[okday].index)]
    d = d.dropna(subset=FEATURES + [TARGET])

    g2 = d.groupby("operating_day")["hour_ending"].nunique()
    bad = g2[g2 != 24]
    if len(bad):
        d = d[~d.operating_day.isin(bad.index)]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"days={d.operating_day.nunique()}  rows={len(d)}  "
          f"range {d.operating_day.min()} ~ {d.operating_day.max()}")
    if bad_full:
        print(f"剔除特征/目标不全的日 {len(bad_full)} 天: "
              f"{bad_full[:3]} ... {bad_full[-3:]}")
    print(f"特征 {len(FEATURES)} 个: {', '.join(FEATURES)}")
    print(f"written {out.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
