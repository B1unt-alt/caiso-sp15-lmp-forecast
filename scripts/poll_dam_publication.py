#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
实测 CAISO `SLD_FCST` 日前负荷预测（market_run_id=DAM）的发布时间。

背景
----
比赛提交截止是加州 D-1 日 10:00。`SLD_FCST` DAM 的 CSV 没有发布时间字段，
所以无法从历史文件判断它是否在 10:00 前已经发布。这个脚本在 D-1 日按指定
加州时间轮询 OASIS，记录每个时点是否已经能拿到 `OPR_DT = D` 的数据。

用法
----
# 测明天（默认 target-day = 明天 PT，probe-date = 今天 PT）
python scripts/poll_dam_publication.py

# 指定运行日 D，在 D-1 的 09:00/09:30/10:00/13:00 各查一次
python scripts/poll_dam_publication.py --target-day 2026-11-20

# 现在就查一次（测试脚本用，不等时间）
python scripts/poll_dam_publication.py --target-day 2026-11-20 --now

# 已经过了某些时点，仍想立即补测
python scripts/poll_dam_publication.py --target-day 2026-11-20 --allow-past

# 需要代理
python scripts/poll_dam_publication.py --target-day 2026-11-20 --proxy http://127.0.0.1:7890
"""

from __future__ import annotations

import argparse
import csv
import io
import re
import sys
import time
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

LA = ZoneInfo("America/Los_Angeles")
UTC = ZoneInfo("UTC")
OASIS = "https://oasis.caiso.com/oasisapi/SingleZip"
DEFAULT_TIMES = "09:00,09:30,10:00,13:00"
DEFAULT_OUT = "data_raw/experiments/dam_publication_probe.csv"
FIELDS = [
    "probe_time_pt", "target_day", "scheduled_time",
    "query_start_utc", "query_end_utc",
    "http_status", "bytes", "csv_member",
    "has_csv", "rows_total", "rows_target_day", "unique_hours",
    "first_interval_gmt", "last_interval_gmt",
    "load_has_csv", "load_rows_target_day", "load_hours",
    "ren_has_csv", "ren_rows_target_day", "ren_hours",
    "residual_available", "residual_hours",
    "residual_min_mw", "residual_max_mw", "residual_mean_mw",
    "load_error", "ren_error", "error", "fetched_at_utc",
]


def fmt_oasis(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y%m%dT%H:%M-0000")


def local_midnight(d: date) -> datetime:
    return datetime(d.year, d.month, d.day, tzinfo=LA)


def parse_times(s: str) -> list[tuple[int, int]]:
    out = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        hh, mm = part.split(":")
        out.append((int(hh), int(mm)))
    return out


def read_csv_from_zip(zf: zipfile.ZipFile) -> tuple[str | None, pd.DataFrame | None, str]:
    names = zf.namelist()
    csvs = [n for n in names if n.lower().endswith(".csv")]
    if not csvs:
        text = ""
        for n in names:
            if n.lower().endswith((".xml", ".txt", ".html")):
                text = zf.read(n).decode("utf-8", "replace")
                break
        if not text and names:
            text = zf.read(names[0]).decode("utf-8", "replace")
        m = re.search(r"<ERR_DESC>(.*?)</ERR_DESC>", text, re.S | re.I)
        return None, None, (m.group(1) if m else text[:500])

    member = csvs[0]
    raw = zf.read(member).decode("utf-8-sig", "replace").splitlines()
    header_idx = None
    for i, line in enumerate(raw):
        if "INTERVALSTARTTIME_GMT" in line.upper():
            header_idx = i
            break
    if header_idx is None:
        return member, None, "CSV 中找不到 INTERVALSTARTTIME_GMT"
    try:
        df = pd.read_csv(io.StringIO("\n".join(raw[header_idx:])), on_bad_lines="skip")
    except Exception as e:
        return member, None, f"CSV 解析失败：{e}"
    return member, df, ""


def query_oasis(queryname: str, extra: dict, target_day: date,
                timeout: int, proxy: str | None):
    start = local_midnight(target_day)
    end = local_midnight(target_day + timedelta(days=1))
    params = {
        "queryname": queryname,
        "version": "1",
        "resultformat": "6",
        "startdatetime": fmt_oasis(start),
        "enddatetime": fmt_oasis(end),
    }
    params.update(extra)
    proxies = {"http": proxy, "https": proxy} if proxy else None
    try:
        r = requests.get(OASIS, params=params, timeout=timeout, proxies=proxies,
                         headers={"User-Agent": "caiso-publication-probe/1.0"})
        if r.status_code != 200:
            return None, r.status_code, len(r.content), "", f"HTTP {r.status_code}: {r.text[:300]}"
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            member, df, err = read_csv_from_zip(zf)
        return df, r.status_code, len(r.content), member or "", err
    except Exception as e:
        return None, "", "", "", f"{type(e).__name__}: {e}"


def probe(target_day: date, timeout: int, proxy: str | None) -> dict:
    start = local_midnight(target_day)
    end = local_midnight(target_day + timedelta(days=1))
    row = {
        "target_day": target_day.isoformat(),
        "query_start_utc": start.astimezone(UTC).isoformat(),
        "query_end_utc": end.astimezone(UTC).isoformat(),
        "probe_time_pt": datetime.now(LA).strftime("%Y-%m-%d %H:%M:%S"),
        "fetched_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "http_status": "", "bytes": "", "csv_member": "",
        "has_csv": "", "rows_total": "", "rows_target_day": "",
        "unique_hours": "", "first_interval_gmt": "", "last_interval_gmt": "",
        "load_has_csv": "", "load_rows_target_day": "", "load_hours": "",
        "ren_has_csv": "", "ren_rows_target_day": "", "ren_hours": "",
        "residual_available": "", "residual_hours": "",
        "residual_min_mw": "", "residual_max_mw": "", "residual_mean_mw": "",
        "load_error": "", "ren_error": "", "error": "",
    }

    # 1) 日前负荷预测
    ld, status, nbytes, member, err = query_oasis(
        "SLD_FCST", {"market_run_id": "DAM"}, target_day, timeout, proxy)
    row["http_status"], row["bytes"], row["csv_member"] = status, nbytes, member
    row["load_error"] = err
    load_series = None
    if ld is not None:
        row["load_has_csv"] = True
        row["has_csv"] = True
        row["rows_total"] = len(ld)
        if "OPR_DT" in ld.columns:
            sub = ld[ld["OPR_DT"].astype(str) == target_day.isoformat()].copy()
            row["rows_target_day"] = len(sub)
            row["load_rows_target_day"] = len(sub)
            if "TAC_AREA_NAME" in sub.columns:
                sub = sub[sub["TAC_AREA_NAME"].astype(str).str.upper()
                          .str.replace(" ", "", regex=False) == "CAISO-TAC"]
            if "XML_DATA_ITEM" in sub.columns:
                sub = sub[sub["XML_DATA_ITEM"].astype(str) == "SYS_FCST_DA_MW"]
            if "OPR_HR" in sub.columns and "MW" in sub.columns:
                sub["MW"] = pd.to_numeric(sub["MW"], errors="coerce")
                load_series = sub.groupby("OPR_HR")["MW"].first()
                row["unique_hours"] = int(load_series.notna().sum())
                row["load_hours"] = row["unique_hours"]
        if "INTERVALSTARTTIME_GMT" in ld.columns:
            s = pd.to_datetime(ld["INTERVALSTARTTIME_GMT"], utc=True, errors="coerce")
            row["first_interval_gmt"] = str(s.min())
            row["last_interval_gmt"] = str(s.max())
    else:
        row["load_has_csv"] = False
        row["has_csv"] = False
        row["error"] = err

    # 2) 风光 DAM（SP15）
    ren, status2, nbytes2, member2, err2 = query_oasis(
        "SLD_REN_FCST",
        {"market_run_id": "DAM", "trading_hub": "SP15"},
        target_day, timeout, proxy)
    row["ren_error"] = err2
    ren_series = None
    if ren is not None:
        row["ren_has_csv"] = True
        sub = ren[ren["OPR_DT"].astype(str) == target_day.isoformat()].copy() if "OPR_DT" in ren.columns else ren.copy()
        row["ren_rows_target_day"] = len(sub)
        if "TRADING_HUB" in sub.columns:
            sub = sub[sub["TRADING_HUB"].astype(str).str.upper() == "SP15"]
        if "RENEWABLE_TYPE" in sub.columns and "MW" in sub.columns and "OPR_HR" in sub.columns:
            sub["MW"] = pd.to_numeric(sub["MW"], errors="coerce")
            piv = sub.pivot_table(index="OPR_HR", columns="RENEWABLE_TYPE",
                                  values="MW", aggfunc="sum")
            if len(piv.columns):
                ren_series = piv.sum(axis=1, min_count=1)
                row["ren_hours"] = int(ren_series.notna().sum())
    else:
        row["ren_has_csv"] = False

    # 3) 残余负荷 = load_dam - SP15 风光
    if load_series is not None and ren_series is not None:
        common = load_series.index.intersection(ren_series.index)
        if len(common):
            resid = (load_series.loc[common] - ren_series.loc[common]).dropna()
            if len(resid):
                row["residual_available"] = True
                row["residual_hours"] = len(resid)
                row["residual_min_mw"] = float(resid.min())
                row["residual_max_mw"] = float(resid.max())
                row["residual_mean_mw"] = float(resid.mean())
            else:
                row["residual_available"] = False
        else:
            row["residual_available"] = False
    else:
        row["residual_available"] = False

    if not row["error"]:
        row["error"] = "; ".join(x for x in [row["load_error"], row["ren_error"]] if x)
    return row


def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if not exists:
            w.writeheader()
        w.writerow(row)


def wait_until(target: datetime) -> None:
    while True:
        now = datetime.now(LA)
        sec = (target - now).total_seconds()
        if sec <= 0:
            return
        # 长等待分段，避免一次性 sleep 很久
        time.sleep(min(sec, 60))


def main() -> int:
    ap = argparse.ArgumentParser(description="实测 SLD_FCST DAM 发布时间")
    ap.add_argument("--target-day", default=None,
                    help="运行日 D，YYYY-MM-DD；默认明天（PT）")
    ap.add_argument("--probe-date", default=None,
                    help="在哪天轮询，默认 target-day 前一天（PT）")
    ap.add_argument("--times", default=DEFAULT_TIMES,
                    help=f"加州时间列表，默认 {DEFAULT_TIMES}")
    ap.add_argument("--out", default=DEFAULT_OUT, help="输出 CSV")
    ap.add_argument("--now", action="store_true", help="立即查一次，不等时间")
    ap.add_argument("--allow-past", action="store_true",
                    help="错过时间也立即补测，不跳过")
    ap.add_argument("--timeout", type=int, default=90)
    ap.add_argument("--proxy", default=None)
    args = ap.parse_args()

    today_pt = datetime.now(LA).date()
    target_day = (date.fromisoformat(args.target_day) if args.target_day
                  else today_pt + timedelta(days=1))
    probe_date = (date.fromisoformat(args.probe_date) if args.probe_date
                  else target_day - timedelta(days=1))
    out = Path(args.out)

    if probe_date < today_pt and not (args.now or args.allow_past):
        print(f"probe-date {probe_date} 已过去；用 --now 或 --allow-past 补测。")
        return 1

    times = parse_times(args.times)
    if args.now:
        row = probe(target_day, args.timeout, args.proxy)
        row["scheduled_time"] = "now"
        append_row(out, row)
        print(f"[now] target={target_day} has_csv={row['has_csv']} "
              f"rows_target_day={row['rows_target_day']} error={row['error'][:80]}")
        return 0

    for hh, mm in times:
        scheduled = datetime(probe_date.year, probe_date.month, probe_date.day,
                             hh, mm, tzinfo=LA)
        now = datetime.now(LA)
        if scheduled < now and not args.allow_past:
            print(f"跳过已过去的 {scheduled:%Y-%m-%d %H:%M} PT")
            continue
        if scheduled > now:
            print(f"等待 {scheduled:%Y-%m-%d %H:%M} PT ...")
            wait_until(scheduled)
        row = probe(target_day, args.timeout, args.proxy)
        row["scheduled_time"] = f"{hh:02d}:{mm:02d}"
        append_row(out, row)
        print(f"[{row['probe_time_pt']}] target={target_day} "
              f"has_csv={row['has_csv']} rows_target_day={row['rows_target_day']} "
              f"error={row['error'][:80]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
