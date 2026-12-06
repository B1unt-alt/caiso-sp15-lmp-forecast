#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把「面板回归-最终确定版本.csv」从官网补全到最新运行日。

最终 14 列：
  hour_ending, interval_start_local, month, day, weekday, is_weekend, is_holiday,
  load_2da_mw, load_7da_mw, solar_dam_mw, wind_dam_mw, renewable_dam_mw,
  residual_load_2da_mw, lmp_dam_usd_mwh

数据源：CAISO OASIS
  PRC_LMP DAM node=TH_SP15_GEN-APND
  SLD_FCST 2DA / 7DA, CA ISO-TAC
  SLD_REN_FCST DAM, trading_hub=SP15
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from probe_oasis_publication import DATASETS, fetch, parse_zip  # noqa: E402

PANEL = ROOT / "data_raw" / "panel" / "面板回归-最终确定版本.csv"
LA = ZoneInfo("America/Los_Angeles")
COLS = ["hour_ending", "interval_start_local", "month", "day", "weekday",
        "is_weekend", "is_holiday", "load_2da_mw", "load_7da_mw",
        "solar_dam_mw", "wind_dam_mw", "renewable_dam_mw",
        "residual_load_2da_mw", "lmp_dam_usd_mwh"]


def _get(kind: str, day: date) -> pd.DataFrame:
    last = ""
    for attempt in range(3):
        status, content = fetch(DATASETS[kind], day)
        ok, df, err = parse_zip(content)
        if ok and df is not None:
            df = df[pd.to_datetime(df["OPR_DT"], errors="coerce").dt.date == day].copy()
            return df
        last = err
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"{kind} {day}: {last}")


def build_day(day: date) -> pd.DataFrame:
    lmp = _get("lmp_dam", day)
    lmp = lmp[(lmp["NODE"] == "TH_SP15_GEN-APND") & (lmp["LMP_TYPE"] == "LMP")].copy()
    lmp["utc"] = pd.to_datetime(lmp["INTERVALSTARTTIME_GMT"], utc=True)
    lmp["local"] = lmp["utc"].dt.tz_convert(LA)
    lmp = lmp[["OPR_HR", "local", "MW"]].rename(columns={"OPR_HR": "hour_ending", "MW": "lmp_dam_usd_mwh"})

    def load(kind):
        d = _get(f"load_{kind}", day)
        d = d[d["TAC_AREA_NAME"] == "CA ISO-TAC"]
        return d[["OPR_HR", "MW"]].rename(columns={"OPR_HR": "hour_ending", "MW": f"load_{kind}_mw"})

    ren = _get("ren_dam", day)
    ren = ren[ren["TRADING_HUB"] == "SP15"]
    rp = ren.pivot_table(index="OPR_HR", columns="RENEWABLE_TYPE", values="MW", aggfunc="first")
    rp = rp.rename(columns={"Solar": "solar_dam_mw", "Wind": "wind_dam_mw"}).reset_index()
    rp = rp.rename(columns={"OPR_HR": "hour_ending"})

    out = lmp.merge(load("2da"), on="hour_ending", how="left") \
              .merge(load("7da"), on="hour_ending", how="left") \
              .merge(rp, on="hour_ending", how="left")
    out["renewable_dam_mw"] = out["solar_dam_mw"] + out["wind_dam_mw"]
    out["residual_load_2da_mw"] = out["load_2da_mw"] - out["renewable_dam_mw"]
    out["interval_start_local"] = out["local"].map(lambda t: t.isoformat(sep=" "))
    out["month"] = out["local"].dt.month
    out["day"] = out["local"].dt.day
    out["weekday"] = out["local"].dt.weekday
    out["is_weekend"] = (out["weekday"] >= 5).astype(int)
    out["is_holiday"] = 0  # 11-19/20 非节假日；如需通用化，接入节假日表
    out = out[COLS].sort_values("interval_start_local").reset_index(drop=True)
    return out


def compare(panel: pd.DataFrame, day: date) -> pd.DataFrame:
    actual = panel[pd.to_datetime(panel["interval_start_local"], utc=True)
                   .dt.tz_convert(LA).dt.date == day]
    built = build_day(day)
    m = actual.merge(built, on="hour_ending", suffixes=("_panel", "_api"))
    rows = []
    for c in COLS:
        if c in ("hour_ending", "interval_start_local"):
            continue
        a, b = m[f"{c}_panel"], m[f"{c}_api"]
        both = a.notna() & b.notna()
        rows.append({"column": c, "n": int(both.sum()),
                     "max_abs_diff": float(np.max(np.abs(a[both] - b[both]))) if both.any() else np.nan})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--end-day", default="2026-11-20")
    ap.add_argument("--validate-day", default="2026-11-18")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--skip-validate", action="store_true")
    args = ap.parse_args()

    panel = pd.read_csv(PANEL)
    last = pd.to_datetime(panel["interval_start_local"], utc=True).dt.tz_convert(LA).dt.date.max()
    print(f"panel {len(panel)} rows, last {last}, columns {len(panel.columns)}")

    vday = date.fromisoformat(args.validate_day)
    print(f"\nvalidate {vday} vs panel:")
    print(compare(panel, vday).round(9).to_string(index=False))

    end = date.fromisoformat(args.end_day)
    new_days = [last + timedelta(days=i) for i in range(1, (end - last).days + 1)]
    print(f"\nnew days: {[d.isoformat() for d in new_days]}")
    frames = [build_day(d) for d in new_days]
    added = pd.concat(frames, ignore_index=True)
    out = pd.concat([panel, added], ignore_index=True)
    out["_utc"] = pd.to_datetime(out["interval_start_local"], utc=True)
    out = out.sort_values("_utc").drop(columns="_utc").reset_index(drop=True)

    print(f"added {len(added)} rows; new shape {out.shape}; "
          f"last {out['interval_start_local'].iloc[-1]}")
    if args.write:
        backup = PANEL.with_name(PANEL.stem + ".pre_2026-11-20.csv")
        if not backup.exists():
            shutil.copy2(PANEL, backup)
        out.to_csv(PANEL, index=False, encoding="utf-8-sig")
        print(f"written {PANEL}; backup {backup}")
    else:
        print("dry-run; add --write to save")


if __name__ == "__main__":
    main()
