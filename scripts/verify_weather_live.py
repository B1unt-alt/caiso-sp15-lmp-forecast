#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""直连 Open-Meteo Previous Runs API，核验 sp15_da_safe 天气原始值。"""
from __future__ import annotations

import json
import sys
from datetime import date

import numpy as np
import pandas as pd
import requests

ROOT = sys.path[0] if False else __import__("pathlib").Path(__file__).resolve().parents[1]
STATION = ROOT / "CAISO_SP15_weather" / "data" / "da_safe_forecast" / "sp15_da_safe_gfs_hourly_20240101_to_latest.csv"
OUT = ROOT / "outputs" / "live_oasis_check"
URL = "https://previous-runs-api.open-meteo.com/v1/forecast"

VARS = [
    ("temperature_2m", "temperature_2m_c"),
    ("relative_humidity_2m", "relative_humidity_2m_pct"),
    ("apparent_temperature", "apparent_temperature_c"),
    ("dew_point_2m", "dew_point_2m_c"),
    ("precipitation", "precipitation_mm"),
    ("pressure_msl", "pressure_msl_hpa"),
    ("surface_pressure", "surface_pressure_hpa"),
    ("cloud_cover", "cloud_cover_pct"),
    ("wind_speed_10m", "wind_speed_10m_ms"),
    ("wind_gusts_10m", "wind_gusts_10m_ms"),
    ("shortwave_radiation", "shortwave_radiation_wm2"),
]
LOCS = {
    "los_angeles": (34.0522, -118.2437),
    "san_diego": (32.7157, -117.1611),
    "palm_springs": (33.8303, -116.5453),
}
CASES = [
    ("los_angeles", "2026-11-18"),
    ("san_diego", "2026-11-18"),
    ("palm_springs", "2026-11-18"),
    ("los_angeles", "2025-11-02"),
    ("los_angeles", "2024-10-19"),
    ("los_angeles", "2024-03-10"),
]


def fetch(lat, lon, day):
    params = {
        "latitude": lat, "longitude": lon,
        "start_date": day, "end_date": day,
        "hourly": ",".join(f"{v}_previous_day2" for v, _ in VARS),
        "wind_speed_unit": "ms", "timeformat": "unixtime",
        "timezone": "America/Los_Angeles", "models": "gfs_seamless",
    }
    r = requests.get(URL, params=params, timeout=45)
    r.raise_for_status()
    return r.json()


def main():
    st = pd.read_csv(STATION)
    st["utc"] = pd.to_datetime(st["time_utc"], utc=True)
    rows = []
    for loc, day in CASES:
        j = fetch(*LOCS[loc], day)
        live = pd.DataFrame({"utc": pd.to_datetime(j["hourly"]["time"], unit="s", utc=True)})
        for v, col in VARS:
            live[col] = j["hourly"][f"{v}_previous_day2"]
        stored = st[(st["location_id"] == loc) & (st["delivery_date_local"] == day)]
        m = stored.merge(live, on="utc", how="inner")
        row = {"location": loc, "date": day, "hours": len(m)}
        for _, col in VARS:
            m2 = m[[col + "_x", col + "_y"]].dropna()
            row[col] = float(np.max(np.abs(m2[col + "_x"] - m2[col + "_y"]))) if len(m2) else np.nan
        rows.append(row)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"weather_live_{loc}_{day}.json").write_text(json.dumps(j), encoding="utf-8")
        print(loc, day, "hours", len(m), "maxdiff", round(float(np.nanmax([row[c] for _, c in VARS])), 6))
    res = pd.DataFrame(rows)
    res.to_csv(ROOT / "outputs" / "catboost_rolling" / "WEATHER_LIVE_CHECK.csv", index=False, encoding="utf-8-sig")
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
