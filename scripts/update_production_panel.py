#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把生产面板 `面板回归-最终确定版本 (2)(2).csv` 追加到指定运行日（只补特征，LMP 留空）。

数据源：OASIS SLD_FCST 2DA/7DA（CA ISO-TAC）、SLD_REN_FCST DAM（SP15）。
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

PANEL = ROOT / "data_raw" / "panel" / "面板回归-最终确定版本 (2)(2).csv"
LA = ZoneInfo("America/Los_Angeles")
COLS = ["hour_ending", "interval_start_local", "month", "day", "weekday",
        "is_weekend", "is_holiday", "load_2da_mw", "load_7da_mw",
        "solar_dam_mw", "wind_dam_mw", "renewable_dam_mw",
        "residual_load_2da_mw", "lmp_dam_usd_mwh"]


def _get(kind: str, day: date) -> pd.DataFrame:
    last = ""
    for attempt in range(3):
        st, c = fetch(DATASETS[kind], day)
        ok, df, err = parse_zip(c)
        if ok and df is not None:
            return df[pd.to_datetime(df["OPR_DT"], errors="coerce").dt.date == day].copy()
        last = err
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"{kind} {day}: {last}")


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    d = date(year, month, 1)
    while d.weekday() != weekday:
        d += timedelta(days=1)
    return d + timedelta(days=7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    nxt = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
    d = nxt - timedelta(days=1)
    while d.weekday() != weekday:
        d -= timedelta(days=1)
    return d


def us_holidays(year: int) -> set[date]:
    """与历史面板口径一致的 11 个美国联邦假日（不做 observed 平移）。"""
    return {
        date(year, 1, 1),                 # New Year
        _nth_weekday(year, 1, 0, 3),      # MLK
        _nth_weekday(year, 2, 0, 3),      # Presidents
        _last_weekday(year, 5, 0),        # Memorial
        date(year, 6, 19),                # Juneteenth
        date(year, 7, 4),                 # Independence
        _nth_weekday(year, 9, 0, 1),      # Labor
        _nth_weekday(year, 10, 0, 2),     # Columbus
        date(year, 11, 11),               # Veterans
        _nth_weekday(year, 11, 3, 4),     # Thanksgiving
        date(year, 12, 25),               # Christmas
    }


def build_day(day: date) -> pd.DataFrame:
    def load(kind):
        d = _get(f"load_{kind}", day)
        d = d[d["TAC_AREA_NAME"] == "CA ISO-TAC"]
        return d[["OPR_HR", "MW"]].rename(columns={"OPR_HR": "hour_ending", "MW": f"load_{kind}_mw"})

    ren = _get("ren_dam", day)
    ren = ren[ren["TRADING_HUB"] == "SP15"]
    rp = ren.pivot_table(index="OPR_HR", columns="RENEWABLE_TYPE", values="MW", aggfunc="first")
    rp = rp.rename(columns={"Solar": "solar_dam_mw", "Wind": "wind_dam_mw"}).reset_index()
    rp = rp.rename(columns={"OPR_HR": "hour_ending"})

    out = pd.DataFrame({"hour_ending": range(1, 25)})
    out = out.merge(load("2da"), on="hour_ending", how="left") \
             .merge(load("7da"), on="hour_ending", how="left") \
             .merge(rp, on="hour_ending", how="left")
    out["renewable_dam_mw"] = out["solar_dam_mw"] + out["wind_dam_mw"]
    out["residual_load_2da_mw"] = out["load_2da_mw"] - out["renewable_dam_mw"]
    out["interval_start_local"] = [
        (datetime(day.year, day.month, day.day, tzinfo=LA) + timedelta(hours=int(h) - 1)).isoformat(sep=" ")
        for h in out["hour_ending"]]
    out["month"] = day.month
    out["day"] = day.day
    out["weekday"] = pd.Timestamp(day).weekday()
    out["is_weekend"] = int(out["weekday"].iloc[0] >= 5)
    out["is_holiday"] = int(day in us_holidays(day.year))
    out["lmp_dam_usd_mwh"] = np.nan
    return out[COLS].sort_values("interval_start_local").reset_index(drop=True)


def _sync_candidate_panel(panel: pd.DataFrame) -> None:
    """生产面板写入后，同步重建主模型面板（14 列 + res_pct_share）。"""
    from candidate_panel import CAND_PANEL, build_candidate_panel
    cand = build_candidate_panel(panel)
    cand.to_csv(CAND_PANEL, index=False, encoding="utf-8-sig")
    print("written", CAND_PANEL, cand.shape)


def fill_lmp(panel: pd.DataFrame, days: list[date], write: bool) -> pd.DataFrame:
    """把已出清的 DA LMP 回填到面板中仍为空的运行日。"""
    local = pd.to_datetime(panel["interval_start_local"], utc=True).dt.tz_convert(LA)
    panel = panel.copy()
    panel["_day"] = local.dt.date
    for d in days:
        try:
            raw = _get("lmp_dam", d)
        except Exception as e:  # noqa: BLE001
            print(f"LMP {d}: 拉取失败 {type(e).__name__}: {str(e)[:100]}")
            continue
        if "NODE" in raw.columns:
            raw = raw[raw["NODE"] == "TH_SP15_GEN-APND"]
        if "LMP_TYPE" in raw.columns:
            raw = raw[raw["LMP_TYPE"] == "LMP"]
        m = raw.set_index("OPR_HR")["MW"].astype(float)
        mask = (panel["_day"] == d) & panel["lmp_dam_usd_mwh"].isna()
        if not mask.any():
            print(f"LMP {d}: 面板无空值，跳过")
            continue
        filled = panel.loc[mask, "hour_ending"].map(m)
        panel.loc[mask, "lmp_dam_usd_mwh"] = filled.values
        print(f"LMP {d}: 回填 {int(filled.notna().sum())}/{int(mask.sum())} 行 "
              f"（源 {len(m)} 小时）")
    return panel.drop(columns="_day")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--end-day", default="2026-11-22")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--fill-lmp", action="store_true",
                    help="只为面板中 LMP 为空的运行日回填已出清的 DA LMP（不追加新行）")
    args = ap.parse_args()

    if args.fill_lmp:
        panel = pd.read_csv(PANEL)
        local = pd.to_datetime(panel["interval_start_local"], utc=True).dt.tz_convert(LA)
        pending = sorted({d.date() for d in local[panel["lmp_dam_usd_mwh"].isna()]})
        print(f"待回填 LMP 的运行日 {pending}")
        out = fill_lmp(panel, pending, args.write)
        print("filled", int(out["lmp_dam_usd_mwh"].notna().sum()), "/", len(out))
        if args.write:
            backup = PANEL.with_name(PANEL.stem + f".pre_lmpfill_{date.today().isoformat()}.csv")
            if not backup.exists():
                shutil.copy2(PANEL, backup)
            out.to_csv(PANEL, index=False, encoding="utf-8-sig")
            print("written", PANEL, "backup", backup)
            _sync_candidate_panel(out)
        else:
            print("dry-run; add --write to save")
        return

    panel = pd.read_csv(PANEL)
    local = pd.to_datetime(panel["interval_start_local"], utc=True).dt.tz_convert(LA)
    last = local.dt.date.max()
    end = date.fromisoformat(args.end_day)
    new_days = [last + timedelta(days=i) for i in range(1, (end - last).days + 1)]
    print("panel", panel.shape, "last", last, "new", new_days)
    frames = [build_day(d) for d in new_days]
    added = pd.concat(frames, ignore_index=True)
    print(added[["hour_ending", "interval_start_local", "load_2da_mw", "solar_dam_mw", "lmp_dam_usd_mwh"]].to_string(index=False))
    assert added["load_2da_mw"].notna().all() and added["solar_dam_mw"].notna().all()
    assert added["lmp_dam_usd_mwh"].isna().all()
    out = pd.concat([panel, added], ignore_index=True)
    out["_utc"] = pd.to_datetime(out["interval_start_local"], utc=True)
    out = out.sort_values("_utc").drop(columns="_utc").reset_index(drop=True)
    print("new shape", out.shape, "last", out["interval_start_local"].iloc[-1])
    if args.write:
        backup = PANEL.with_name(PANEL.stem + f".pre_{end.isoformat()}.csv")
        if not backup.exists():
            shutil.copy2(PANEL, backup)
        out.to_csv(PANEL, index=False, encoding="utf-8-sig")
        print("written", PANEL, "backup", backup)
        _sync_candidate_panel(out)
    else:
        print("dry-run; add --write to save")


if __name__ == "__main__":
    main()
