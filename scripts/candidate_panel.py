#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""候选主模型主面板：生产面板 14 列 + res_pct_share。

- 上游：`面板回归-最终确定版本 (2)(2).csv`（每日 update_production_panel.py 维护）
- 本文件：`面板回归_主模型_候选_2026.csv`（15 列，res_pct_share 在 LMP 之前）
- res_pct_share：对每个运行日按**本地小时**去重（回拨日两个 1 AM 共享同一值），
  把唯一小时的 `residual_load_2da_mw` 从低到高排名，= 名次 / 唯一小时数，
  再广播回该本地小时的所有行。

用法：
  python scripts/candidate_panel.py --write        # 重建主面板
  python scripts/candidate_panel.py                # 只检查
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data_raw" / "panel" / "面板回归-最终确定版本 (2)(2).csv"
CAND_PANEL = ROOT / "data_raw" / "panel" / "面板回归_主模型_候选_2026.csv"
LA = ZoneInfo("America/Los_Angeles")

COLS = ["hour_ending", "interval_start_local", "month", "day", "weekday",
        "is_weekend", "is_holiday", "load_2da_mw", "load_7da_mw",
        "solar_dam_mw", "wind_dam_mw", "renewable_dam_mw",
        "residual_load_2da_mw", "res_pct_share", "lmp_dam_usd_mwh"]


def add_res_pct_share(df: pd.DataFrame) -> pd.DataFrame:
    """与 ablate_res_pct_share.add_shared_pct 完全同口径。"""
    df = df.drop(columns=["res_pct_share"], errors="ignore").copy()
    local = pd.to_datetime(df["interval_start_local"], utc=True).dt.tz_convert(LA)
    df["_day"] = local.dt.strftime("%Y-%m-%d")
    df["_lh"] = local.dt.hour
    uniq = (df.groupby(["_day", "_lh"], as_index=False)["residual_load_2da_mw"].mean())
    g = uniq.groupby("_day")["residual_load_2da_mw"]
    uniq["pct"] = g.rank(method="average") / g.transform("count")
    out = df.merge(uniq[["_day", "_lh", "pct"]], on=["_day", "_lh"], how="left")
    out = out.rename(columns={"pct": "res_pct_share"}).drop(columns=["_day", "_lh"])
    return out


def build_candidate_panel(prod: pd.DataFrame | None = None) -> pd.DataFrame:
    if prod is None:
        prod = pd.read_csv(PANEL, encoding="utf-8-sig")
    out = add_res_pct_share(prod)
    return out[COLS]


def _matches(prod: pd.DataFrame, cand: pd.DataFrame) -> bool:
    """主面板与生产面板是否逐值一致（含 LMP 回填、特征修订）。"""
    cols = [c for c in COLS if c != "res_pct_share"]
    if len(prod) != len(cand) or any(c not in cand.columns for c in cols):
        return False
    a = prod[cols].reset_index(drop=True)
    b = cand[cols].reset_index(drop=True)
    if not a["interval_start_local"].astype(str).equals(
            b["interval_start_local"].astype(str)):
        return False
    num = [c for c in cols if pd.api.types.is_numeric_dtype(a[c])]
    if not np.allclose(a[num].to_numpy(float), b[num].to_numpy(float),
                       rtol=0, atol=1e-9, equal_nan=True):
        return False
    other = [c for c in cols if c not in num]
    return bool((a[other].astype(str) == b[other].astype(str)).all().all())


def ensure_candidate_panel(force: bool = False,
                           verbose: bool = True) -> pd.DataFrame:
    """主面板缺失、落后或内容与生产面板不一致时自动重建。"""
    prod = pd.read_csv(PANEL, encoding="utf-8-sig")
    reb = force or not CAND_PANEL.exists()
    if not reb:
        cand = pd.read_csv(CAND_PANEL, encoding="utf-8-sig")
        reb = not _matches(prod, cand)
    if reb:
        cand = build_candidate_panel(prod)
        cand.to_csv(CAND_PANEL, index=False, encoding="utf-8-sig")
        if verbose:
            print(f"rebuilt {CAND_PANEL.name}  {cand.shape}")
    return pd.read_csv(CAND_PANEL, encoding="utf-8-sig")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    cand = ensure_candidate_panel(force=args.write, verbose=True)
    local = pd.to_datetime(cand["interval_start_local"], utc=True).dt.tz_convert(LA)
    days = local.dt.strftime("%Y-%m-%d")
    print(f"rows {len(cand)}  days {days.nunique()}  {days.min()} ~ {days.max()}")
    print(f"res_pct_share finite {int(cand.res_pct_share.notna().sum())}/{len(cand)}  "
          f"range {cand.res_pct_share.min():.3f}~{cand.res_pct_share.max():.3f}")
    print(f"LMP missing {int(cand.lmp_dam_usd_mwh.isna().sum())}")
    if not args.write:
        print("dry-run; add --write to rebuild")
    return 0


if __name__ == "__main__":
    sys.exit(main())
