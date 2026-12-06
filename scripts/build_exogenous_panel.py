#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
构建外生日前预测变量面板（2024-01-01 至 2026-11-18）。

一行 = 一个运行日 × 一个 hour_ending。
包含：
- 目标：SP15 DA LMP 及分量
- 负荷预测：load_dam / load_2da / load_7da（CA ISO-TAC 合计）
- 风光预测：SP15 Solar / Wind / 合计（ren_dam）
- 残余负荷：load − renewable
- 燃料价：Henry Hub 气价（日）、煤价（月）、CARB 碳价（季度）
- 日历：星期、周末、节假日、感恩节/黑五、季节、夏令时切换

产出：
- data_raw/panel/panel_exogenous_da_2024_2026.csv
- data_raw/panel/panel_exogenous_da_2024_2026.csv.gz
- data_raw/panel/panel_README.md
"""

from __future__ import annotations

import io
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data_raw"
COMBINED = DATA / "combined"
OUT = DATA / "panel"
FUEL = DATA / "fuel"
LA = ZoneInfo("America/Los_Angeles")
START = date(2024, 1, 1)
END = date(2026, 11, 18)


def fetch_text(url: str, cache: Path, timeout: int = 40) -> str:
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists() and cache.stat().st_size > 0:
        return cache.read_text(encoding="utf-8-sig", errors="replace")
    r = requests.get(url, timeout=timeout,
                     headers={"User-Agent": "caiso-panel-builder/1.0"})
    r.raise_for_status()
    cache.write_bytes(r.content)
    return r.content.decode("utf-8-sig", errors="replace")


def load_gas() -> pd.DataFrame:
    txt = fetch_text(
        "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DHHNGSP",
        FUEL / "fred_DHHNGSP.csv",
    )
    df = pd.read_csv(io.StringIO(txt))
    df.columns = ["date", "gas"]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["gas"] = pd.to_numeric(df["gas"], errors="coerce")
    return df.dropna().sort_values("date")


def load_coal() -> pd.DataFrame:
    txt = fetch_text(
        "https://fred.stlouisfed.org/graph/fredgraph.csv?id=PCOALAUUSDM",
        FUEL / "fred_PCOALAUUSDM.csv",
    )
    df = pd.read_csv(io.StringIO(txt))
    df.columns = ["date", "coal"]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["coal"] = pd.to_numeric(df["coal"], errors="coerce")
    return df.dropna().sort_values("date")


def load_carbon() -> pd.DataFrame:
    txt = fetch_text(
        "https://ww2.arb.ca.gov/sites/default/files/2022-12/nc-allowance_prices.csv",
        FUEL / "carb_allowance_prices.csv",
    )
    df = pd.read_csv(io.StringIO(txt))
    # columns: Joint Auction, Quarter Year, Current Auction Settlement Price, Auction Reserve Price
    q = df.iloc[:, 1].astype(str).str.strip()
    price = (df.iloc[:, 2].astype(str)
             .str.replace("$", "", regex=False)
             .str.replace(",", "", regex=False)
             .str.strip())
    price = pd.to_numeric(price, errors="coerce")
    out = pd.DataFrame({"quarter": q, "carbon": price}).dropna()
    # Q1 2024 -> 2024-01-01; Q2 -> 2024-04-01; ...
    parsed = out["quarter"].str.extract(r"Q([1-4])\s+(\d{4})")
    out["quarter_start"] = pd.to_datetime(
        parsed[1] + "-" + ((parsed[0].astype(int) - 1) * 3 + 1).astype(str).str.zfill(2) + "-01",
        errors="coerce")
    return out.dropna(subset=["quarter_start"]).sort_values("quarter_start")


def nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    d = date(year, month, 1)
    while d.weekday() != weekday:
        d += timedelta(days=1)
    return d + timedelta(days=7 * (n - 1))


def last_weekday(year: int, month: int, weekday: int) -> date:
    if month == 12:
        d = date(year + 1, 1, 1) - timedelta(days=1)
    else:
        d = date(year, month + 1, 1) - timedelta(days=1)
    while d.weekday() != weekday:
        d -= timedelta(days=1)
    return d


def holiday_name(d: date) -> str:
    if (d.month, d.day) == (1, 1):
        return "New Year's Day"
    if (d.month, d.day) == (7, 4):
        return "Independence Day"
    if (d.month, d.day) == (6, 19):
        return "Juneteenth"
    if (d.month, d.day) == (11, 11):
        return "Veterans Day"
    if (d.month, d.day) == (12, 25):
        return "Christmas"
    if d == nth_weekday(d.year, 1, 0, 3):
        return "MLK Day"
    if d == nth_weekday(d.year, 2, 0, 3):
        return "Presidents Day"
    if d == last_weekday(d.year, 5, 0):
        return "Memorial Day"
    if d == nth_weekday(d.year, 9, 0, 1):
        return "Labor Day"
    if d == nth_weekday(d.year, 10, 0, 2):
        return "Columbus Day"
    if d == nth_weekday(d.year, 11, 3, 4):
        return "Thanksgiving"
    return ""


def calendar_frame() -> pd.DataFrame:
    days = pd.date_range(START, END, freq="D")
    rows = []
    for ts in days:
        d = ts.date()
        hn = holiday_name(d)
        thanksgiving = nth_weekday(d.year, 11, 3, 4)
        black_friday = thanksgiving + timedelta(days=1)
        # DST transition: compare offsets at day start and next day start
        off0 = datetime(d.year, d.month, d.day, tzinfo=LA).utcoffset()
        next_d = d + timedelta(days=1)
        off_next = datetime(next_d.year, next_d.month, next_d.day, tzinfo=LA).utcoffset()
        if off_next > off0:
            dst = "spring_forward"
        elif off_next < off0:
            dst = "fall_back"
        else:
            dst = ""
        month = d.month
        season = ("winter" if month in (12, 1, 2)
                  else "spring" if month in (3, 4, 5)
                  else "summer" if month in (6, 7, 8)
                  else "fall")
        rows.append({
            "operating_day": d.isoformat(),
            "year": d.year,
            "month": month,
            "day": d.day,
            "weekday": d.weekday(),
            "weekday_name": d.strftime("%A"),
            "is_weekend": int(d.weekday() >= 5),
            "season": season,
            "is_dst_transition": int(bool(dst)),
            "dst_type": dst,
            "is_holiday": int(bool(hn)),
            "holiday_name": hn,
            "is_thanksgiving": int(d == thanksgiving),
            "is_black_friday": int(d == black_friday),
            "is_christmas": int((d.month, d.day) == (12, 25)),
            "is_new_year": int((d.month, d.day) == (1, 1)),
            "is_independence": int((d.month, d.day) == (7, 4)),
            "is_labor": int(d == nth_weekday(d.year, 9, 0, 1)),
            "is_memorial": int(d == last_weekday(d.year, 5, 0)),
            "is_mlk": int(d == nth_weekday(d.year, 1, 0, 3)),
            "is_presidents": int(d == nth_weekday(d.year, 2, 0, 3)),
            "is_juneteenth": int((d.month, d.day) == (6, 19)),
            "is_competition_period": int(date(2026, 11, 23) <= d <= date(2026, 12, 6)),
        })
    return pd.DataFrame(rows)


def pivot_load(name: str, item: str) -> pd.DataFrame:
    df = pd.read_csv(COMBINED / f"oasis_{name}.csv.gz",
                     usecols=["operating_day", "hour_ending", "TAC_AREA_NAME",
                              "XML_DATA_ITEM", "MW"])
    df = df[df["TAC_AREA_NAME"].astype(str).str.upper()
            .str.replace(" ", "", regex=False) == "CAISO-TAC"]
    df = df[df["XML_DATA_ITEM"].astype(str) == item]
    out = df.groupby(["operating_day", "hour_ending"], as_index=False)["MW"].first()
    out = out.rename(columns={"MW": f"{name}_mw"})
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    FUEL.mkdir(parents=True, exist_ok=True)

    # 1) 基准：LMP 宽表
    lmp = pd.read_csv(COMBINED / "oasis_lmp_dam_sp15_wide.csv.gz")
    lmp = lmp.rename(columns={
        "LMP": "lmp_dam_usd_mwh",
        "LMP_ENERGY": "lmp_energy_usd_mwh",
        "LMP_CONGESTION": "lmp_congestion_usd_mwh",
        "LMP_LOSS": "lmp_loss_usd_mwh",
        "LMP_GHG": "lmp_ghg_usd_mwh",
    })
    lmp["interval_start_utc"] = pd.to_datetime(lmp["interval_start_utc"], utc=True)
    lmp["interval_start_local"] = pd.to_datetime(
        lmp["interval_start_local"], utc=True).dt.tz_convert(LA)
    lmp = lmp.sort_values("interval_start_utc")

    panel = lmp[["operating_day", "hour_ending", "interval_start_utc",
                 "interval_start_local", "lmp_dam_usd_mwh",
                 "lmp_energy_usd_mwh", "lmp_congestion_usd_mwh",
                 "lmp_loss_usd_mwh", "lmp_ghg_usd_mwh"]].copy()

    # 2) 负荷预测
    for name, item in [
        ("load_dam", "SYS_FCST_DA_MW"),
        ("load_2da", "SYS_FCST_2DA_MW"),
        ("load_7da", "SYS_FCST_7DA_MW"),
    ]:
        panel = panel.merge(pivot_load(name, item),
                            on=["operating_day", "hour_ending"], how="left")

    # 3) 风光 DAM（SP15，Solar/Wind）
    ren = pd.read_csv(COMBINED / "oasis_ren_dam.csv.gz",
                      usecols=["operating_day", "hour_ending", "TRADING_HUB",
                               "RENEWABLE_TYPE", "MW"])
    ren = ren[ren["TRADING_HUB"].astype(str).str.upper() == "SP15"]
    ren = ren[ren["RENEWABLE_TYPE"].astype(str).isin(["Solar", "Wind"])]
    ren = ren.pivot_table(index=["operating_day", "hour_ending"],
                          columns="RENEWABLE_TYPE", values="MW",
                          aggfunc="sum").reset_index()
    ren = ren.rename(columns={"Solar": "solar_dam_mw", "Wind": "wind_dam_mw"})
    for c in ("solar_dam_mw", "wind_dam_mw"):
        if c not in ren.columns:
            ren[c] = np.nan
    ren["renewable_dam_mw"] = ren["solar_dam_mw"] + ren["wind_dam_mw"]
    ren["ren_dam_missing"] = (ren["solar_dam_mw"].isna()
                              | ren["wind_dam_mw"].isna()).astype(int)
    panel = panel.merge(ren, on=["operating_day", "hour_ending"], how="left")

    panel["renewable_dam_mw"] = panel["solar_dam_mw"] + panel["wind_dam_mw"]
    panel["ren_dam_missing"] = (panel["solar_dam_mw"].isna()
                                | panel["wind_dam_mw"].isna()).astype(int)
    panel["residual_load_dam_mw"] = panel["load_dam_mw"] - panel["renewable_dam_mw"]
    panel["residual_load_2da_mw"] = panel["load_2da_mw"] - panel["renewable_dam_mw"]
    panel["load_dam_provisional"] = 1

    # 4) 日历

    cal = calendar_frame()
    panel = panel.merge(cal, on="operating_day", how="left")
    panel["dst_type"] = panel["dst_type"].fillna("")
    panel["holiday_name"] = panel["holiday_name"].fillna("")
    panel.loc[panel["is_black_friday"] == 1, "holiday_name"] = "Black Friday"

    # 6) 排序与输出
    panel = panel.sort_values("interval_start_utc").reset_index(drop=True)
    order = [
        "operating_day", "hour_ending", "interval_start_utc", "interval_start_local",
        "year", "month", "day", "weekday", "weekday_name", "is_weekend",
        "season", "is_dst_transition", "dst_type",
        "is_holiday", "holiday_name", "is_thanksgiving", "is_black_friday",
        "is_christmas", "is_new_year", "is_independence", "is_labor",
        "is_memorial", "is_mlk", "is_presidents", "is_juneteenth",
        "is_competition_period",
        "load_dam_mw", "load_2da_mw", "load_7da_mw",
        "solar_dam_mw", "wind_dam_mw", "renewable_dam_mw",
        "residual_load_dam_mw", "residual_load_2da_mw",
        "lmp_dam_usd_mwh", "lmp_energy_usd_mwh", "lmp_congestion_usd_mwh",
        "lmp_loss_usd_mwh", "lmp_ghg_usd_mwh",
        "ren_dam_missing", "load_dam_provisional",
    ]
    panel = panel[order]
    csv_path = OUT / "panel_exogenous_da_2024_2026_no_fuel.csv"
    gz_path = OUT / "panel_exogenous_da_2024_2026_no_fuel.csv.gz"
    panel.to_csv(csv_path, index=False, encoding="utf-8-sig")
    panel.to_csv(gz_path, index=False, encoding="utf-8-sig", compression="gzip")

    # 7) 简单校验
    dup = int(panel.duplicated(subset=["operating_day", "hour_ending"]).sum())
    print(f"rows={len(panel)} days={panel['operating_day'].nunique()} dup={dup}")
    print("date range", panel["operating_day"].min(), panel["operating_day"].max())
    print("missing load_dam", int(panel["load_dam_mw"].isna().sum()))
    print("ren_dam_missing rows", int(panel["ren_dam_missing"].sum()))
    print("sorted", panel["interval_start_utc"].is_monotonic_increasing)
    print(f"WROTE {csv_path}")
    print(f"WROTE {gz_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
