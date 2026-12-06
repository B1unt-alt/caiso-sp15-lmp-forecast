#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""实测日前负荷 load_dam 与残差负荷 residual_load_dam 的可得性。

- load_dam = SLD_FCST DAM, CA ISO-TAC
- ren_dam  = SLD_REN_FCST DAM, SP15 Solar+Wind
- residual = load_dam - (solar + wind)，按 OPR_HR 对齐
- 截止：加州 D-1 10:00（北京 D 02:00）
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from probe_oasis_publication import DATASETS, expected_hours, fetch, parse_zip  # noqa: E402

LA = ZoneInfo("America/Los_Angeles")
BJ = ZoneInfo("Asia/Shanghai")
OUT = ROOT / "data_raw" / "experiments" / "load_residual_availability.csv"
FIELDS = ["probe_time_pt", "probe_time_bj", "target_day",
          "load_has_csv", "load_rows", "load_hours", "load_complete",
          "ren_has_csv", "ren_rows", "ren_hours", "ren_complete",
          "residual_available", "residual_hours", "residual_min_mw", "residual_max_mw",
          "residual_mean_mw", "load_error", "ren_error", "fetched_at_utc"]


def load_table(target: date):
    status, content = fetch(DATASETS["load_dam"], target)
    has_csv, df, err = parse_zip(content)
    if not has_csv or df is None:
        return False, 0, 0, err, None
    d = df[pd.to_datetime(df["OPR_DT"], errors="coerce").dt.date == target]
    d = d[d["TAC_AREA_NAME"] == "CA ISO-TAC"]
    d = d[["OPR_HR", "MW"]].rename(columns={"MW": "load_mw"})
    return True, len(d), int(d["OPR_HR"].nunique()), "", d


def ren_table(target: date):
    status, content = fetch(DATASETS["ren_dam"], target)
    has_csv, df, err = parse_zip(content)
    if not has_csv or df is None:
        return False, 0, 0, err, None
    d = df[pd.to_datetime(df["OPR_DT"], errors="coerce").dt.date == target]
    d = d[d["TRADING_HUB"] == "SP15"]
    p = d.pivot_table(index="OPR_HR", columns="RENEWABLE_TYPE", values="MW", aggfunc="first")
    p["renewable_mw"] = p.get("Solar", 0) + p.get("Wind", 0)
    return True, len(d), int(p.index.nunique()), "", p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-day", default=None)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--proxy", default=None, help="本地代理，如 http://127.0.0.1:7890")
    args = ap.parse_args()
    if args.proxy:
        os.environ["HTTP_PROXY"] = args.proxy
        os.environ["HTTPS_PROXY"] = args.proxy
    target = (date.fromisoformat(args.target_day) if args.target_day
              else (datetime.now(LA) + timedelta(days=1)).date())
    exp = expected_hours(target)
    now_pt = datetime.now(LA)
    row = {"probe_time_pt": now_pt.isoformat(timespec="seconds"),
           "probe_time_bj": now_pt.astimezone(BJ).isoformat(timespec="seconds"),
           "target_day": target.isoformat()}
    ld = rp = None
    try:
        has, rows, hours, err, ld = load_table(target)
    except Exception as e:
        has, rows, hours, err = False, 0, 0, f"{type(e).__name__}: {str(e)[:160]}"
    row.update(load_has_csv=has, load_rows=rows, load_hours=hours,
               load_complete=bool(hours >= exp), load_error=err)
    time.sleep(2)
    try:
        has, rows, hours, err, rp = ren_table(target)
    except Exception as e:
        has, rows, hours, err = False, 0, 0, f"{type(e).__name__}: {str(e)[:160]}"
    row.update(ren_has_csv=has, ren_rows=rows, ren_hours=hours,
               ren_complete=bool(hours >= exp), ren_error=err)

    # 残差：需要两边都拿到足够小时
    residual_ok, res_hours, rmin, rmax, rmean = False, 0, None, None, None
    if ld is not None and rp is not None and row["load_hours"] and row["ren_hours"]:
        m = ld.merge(rp[["renewable_mw"]], left_on="OPR_HR", right_index=True, how="inner")
        m["residual"] = m["load_mw"] - m["renewable_mw"]
        if len(m):
            residual_ok = int(m["OPR_HR"].nunique()) >= exp
            res_hours = int(m["OPR_HR"].nunique())
            rmin, rmax, rmean = (float(m["residual"].min()), float(m["residual"].max()),
                                 float(m["residual"].mean()))
    row.update(residual_available=residual_ok, residual_hours=res_hours,
               residual_min_mw=rmin, residual_max_mw=rmax, residual_mean_mw=rmean,
               fetched_at_utc=datetime.now(ZoneInfo("UTC")).isoformat(timespec="seconds"))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row], columns=FIELDS).to_csv(
        out, mode="a", header=not out.exists(), index=False, encoding="utf-8-sig")
    print(f"PT {row['probe_time_pt']} | target {target} | "
          f"load {row['load_hours']}/{exp} complete={row['load_complete']} | "
          f"ren {row['ren_hours']}/{exp} complete={row['ren_complete']} | "
          f"residual={row['residual_available']} hours={row['residual_hours']} | "
          f"errors: {row['load_error'][:60]} / {row['ren_error'][:60]}", flush=True)
    return 0 if residual_ok else 2


if __name__ == "__main__":
    sys.exit(main())
