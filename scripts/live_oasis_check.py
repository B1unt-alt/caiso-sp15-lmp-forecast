#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""直连 CAISO OASIS 官网，抓取指定日期的 LMP/负荷 2DA/7DA/风光 DAM，与面板逐值核对。

注意：本机证书链异常，使用 verify=False 仅用于核对公开数据；请求仍走 oasis.caiso.com。
输出：
  outputs/live_oasis_check/*.zip
  outputs/catboost_rolling/data_audit_live.csv
  outputs/catboost_rolling/LIVE_OASIS_CHECK.md
"""
from __future__ import annotations

import io
import sys
import time
import zipfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import urllib3

urllib3.disable_warnings()

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import download_caiso_data as d  # noqa: E402

PANEL = ROOT / "data_raw" / "panel" / "panel_exogenous_da_2024_2026_processed.csv"
OUT = ROOT / "outputs" / "live_oasis_check"
REPORT = ROOT / "outputs" / "catboost_rolling"
DAYS = [date(2026, 11, 18), date(2026, 8, 15), date(2026, 6, 10), date(2025, 11, 2), date(2024, 10, 19), date(2024, 3, 10)]
QUERIES = {
    "lmp": dict(queryname="PRC_LMP", market_run_id="DAM", node="TH_SP15_GEN-APND"),
    "load_2da": dict(queryname="SLD_FCST", market_run_id="2DA"),
    "load_7da": dict(queryname="SLD_FCST", market_run_id="7DA"),
    "ren_dam": dict(queryname="SLD_REN_FCST", market_run_id="DAM", trading_hub="SP15"),
}


def fetch(query: dict, day: date) -> bytes:
    params = {
        "queryname": query["queryname"], "version": "1", "resultformat": "6",
        "startdatetime": d.fmt_oasis_gmt(d.local_midnight_utc(day)),
        "enddatetime": d.fmt_oasis_gmt(d.local_midnight_utc(day + timedelta(days=1))),
    }
    params.update({k: v for k, v in query.items() if k != "queryname"})
    last = None
    for attempt in range(3):
        try:
            r = requests.get("https://oasis.caiso.com/oasisapi/SingleZip", params=params,
                             timeout=45, verify=False, headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            return r.content
        except Exception as e:
            last = e
            time.sleep(5 * (attempt + 1))
    raise last


def read_zip(content: bytes) -> pd.DataFrame:
    z = zipfile.ZipFile(io.BytesIO(content))
    frames = []
    for n in z.namelist():
        if n.lower().endswith(".csv"):
            frames.append(pd.read_csv(z.open(n)))
    if not frames:
        raise ValueError("ZIP 内没有 CSV: " + str(z.namelist()))
    return pd.concat(frames, ignore_index=True)


def parse(kind: str, df: pd.DataFrame, day: date) -> pd.DataFrame:
    if kind == "lmp":
        df = df[(df["NODE"] == "TH_SP15_GEN-APND") & (df["MARKET_RUN_ID"] == "DAM")
                & (df["LMP_TYPE"] == "LMP")]
        df = df[pd.to_datetime(df["OPR_DT"]).dt.date == day]
        return df[["OPR_HR", "MW"]].rename(columns={"OPR_HR": "hour_ending", "MW": "live_lmp"})
    if kind.startswith("load"):
        df = df[df["TAC_AREA_NAME"] == "CA ISO-TAC"]
        df = df[pd.to_datetime(df["OPR_DT"]).dt.date == day]
        col = "live_load_2da" if kind == "load_2da" else "live_load_7da"
        return df[["OPR_HR", "MW"]].rename(columns={"OPR_HR": "hour_ending", "MW": col})
    if kind == "ren_dam":
        df = df[df["TRADING_HUB"] == "SP15"]
        df = df[pd.to_datetime(df["OPR_DT"]).dt.date == day]
        return df.pivot_table(index="OPR_HR", columns="RENEWABLE_TYPE", values="MW",
                              aggfunc="first").reset_index().rename(
            columns={"OPR_HR": "hour_ending", "Solar": "live_solar", "Wind": "live_wind"})
    raise ValueError(kind)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    p = pd.read_csv(PANEL)
    t = pd.to_datetime(p["interval_start_local"], utc=True)
    p["operating_day"] = t.dt.tz_convert("America/Los_Angeles").dt.date

    rows = []
    for day in DAYS:
        panel_day = p[p["operating_day"] == day]
        merged = panel_day[["hour_ending", "lmp_dam_usd_mwh", "load_2da_mw",
                            "load_7da_mw", "solar_dam_mw", "wind_dam_mw"]].copy()
        status = {}
        for kind, q in QUERIES.items():
            try:
                content = fetch(q, day)
                (OUT / f"{day.isoformat()}_{kind}.zip").write_bytes(content)
                live = parse(kind, read_zip(content), day)
                merged = merged.merge(live, on="hour_ending", how="left")
                status[kind] = "ok"
            except Exception as e:
                status[kind] = f"{type(e).__name__}: {str(e)[:80]}"
            time.sleep(2)
        row = {"operating_day": day.isoformat(), "panel_hours": len(panel_day)}
        for kind, q in QUERIES.items():
            row[f"{kind}_status"] = status.get(kind, "missing")
        for pcol, lcol in [("lmp_dam_usd_mwh", "live_lmp"), ("load_2da_mw", "live_load_2da"),
                           ("load_7da_mw", "live_load_7da"), ("solar_dam_mw", "live_solar"),
                           ("wind_dam_mw", "live_wind")]:
            if lcol in merged.columns:
                m = merged[pcol].notna() & merged[lcol].notna()
                row[f"{pcol}_maxdiff"] = float(np.max(np.abs(
                    merged.loc[m, pcol].to_numpy(float) - merged.loc[m, lcol].to_numpy(float)))) if m.any() else np.nan
                row[f"{pcol}_n"] = int(m.sum())
            else:
                row[f"{pcol}_maxdiff"] = np.nan
                row[f"{pcol}_n"] = 0
        rows.append(row)
        print(day, status)

    res = pd.DataFrame(rows)
    res.to_csv(REPORT / "data_audit_live.csv", index=False, encoding="utf-8-sig")

    # 简洁报告
    lines = ["# CAISO 官网实时核对（2026-11-19）\n",
             "直连 `oasis.caiso.com/oasisapi/SingleZip`，逐小时对比面板。",
             "本机证书链异常，使用 `verify=False`；仅用于公开数据核对。\n",
             res.to_markdown(index=False)]
    (REPORT / "LIVE_OASIS_CHECK.md").write_text("\n".join(lines), encoding="utf-8")
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
