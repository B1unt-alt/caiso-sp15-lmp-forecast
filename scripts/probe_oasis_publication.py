#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""实测 CAISO 5 个数据集的发布时间（面向运行日 D）。

数据集：
  lmp_dam  PRC_LMP DAM node=TH_SP15_GEN-APND
  load_dam SLD_FCST DAM   CA ISO-TAC
  load_2da SLD_FCST 2DA   CA ISO-TAC
  load_7da SLD_FCST 7DA   CA ISO-TAC
  ren_dam  SLD_REN_FCST DAM trading_hub=SP15

每次运行给每个数据集追加一行到 CSV，并打印一行简报。
"""
from __future__ import annotations

import argparse
import io
import os
import re
import sys
import time
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import urllib3

urllib3.disable_warnings()
LA = ZoneInfo("America/Los_Angeles")
BJ = ZoneInfo("Asia/Shanghai")
UTC = ZoneInfo("UTC")
OASIS = "https://oasis.caiso.com/oasisapi/SingleZip"
OUT = Path("data_raw/experiments/oasis_publication_probe.csv")
FIELDS = ["probe_time_pt", "probe_time_bj", "target_day", "dataset",
          "http_status", "bytes", "has_csv", "rows_target", "hours",
          "expected_hours", "complete", "error", "fetched_at_utc"]
DATASETS = {
    "lmp_dam": {"queryname": "PRC_LMP", "market_run_id": "DAM", "node": "TH_SP15_GEN-APND"},
    "load_dam": {"queryname": "SLD_FCST", "market_run_id": "DAM"},
    "load_2da": {"queryname": "SLD_FCST", "market_run_id": "2DA"},
    "load_7da": {"queryname": "SLD_FCST", "market_run_id": "7DA"},
    "ren_dam": {"queryname": "SLD_REN_FCST", "market_run_id": "DAM", "trading_hub": "SP15"},
}


def fmt(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y%m%dT%H:%M-0000")


def expected_hours(d: date) -> int:
    start = datetime(d.year, d.month, d.day, tzinfo=LA)
    end = start + timedelta(days=1)
    return int((end.astimezone(UTC) - start.astimezone(UTC)).total_seconds() / 3600)


_SESSION: requests.Session | None = None


def session() -> requests.Session:
    """OASIS 请求会话：系统 DNS 不可用时用 Google DoH 解析并直连 IP。

    与 download_caiso_data.py 的 --doh 同一套 HostSSLAdapter，保留 Host/SNI。
    可用环境变量 OASIS_NO_DOH=1 关闭兜底。
    """
    global _SESSION
    if _SESSION is not None:
        return _SESSION
    s = requests.Session()
    s.headers.update({"User-Agent": "Mozilla/5.0"})
    if not os.environ.get("OASIS_NO_DOH"):
        try:
            from download_caiso_data import HostSSLAdapter, resolve_doh
            ips = resolve_doh("oasis.caiso.com")
            if ips:
                s.mount("https://oasis.caiso.com/", HostSSLAdapter("oasis.caiso.com", ips[0]))
        except Exception:
            pass
    _SESSION = s
    return s


def fetch(query: dict, target: date, timeout: int = 20) -> tuple[int, bytes]:
    start = datetime(target.year, target.month, target.day, tzinfo=LA)
    end = start + timedelta(days=1)
    params = {"queryname": query["queryname"], "version": "1", "resultformat": "6",
              "startdatetime": fmt(start), "enddatetime": fmt(end)}
    params.update({k: v for k, v in query.items() if k != "queryname"})
    last = None
    for attempt in range(4):
        try:
            r = session().get(OASIS, params=params, timeout=timeout, verify=False)
            return r.status_code, r.content
        except Exception as e:
            last = e
            time.sleep(5 * (attempt + 1))
    raise last


def parse_zip(content: bytes) -> tuple[bool, pd.DataFrame | None, str]:
    try:
        z = zipfile.ZipFile(io.BytesIO(content))
    except Exception as e:
        return False, None, f"not a zip: {e}"
    csvs = [n for n in z.namelist() if n.lower().endswith(".csv")]
    if not csvs:
        text = ""
        for n in z.namelist():
            if n.lower().endswith((".xml", ".txt", ".html")):
                text = z.read(n).decode("utf-8", "replace")
                break
        m = re.search(r"<ERR_DESC>(.*?)</ERR_DESC>", text, re.S | re.I)
        return False, None, (m.group(1) if m else "no csv in zip")
    raw = z.read(csvs[0]).decode("utf-8-sig", "replace").splitlines()
    hi = next((i for i, line in enumerate(raw) if "INTERVALSTARTTIME_GMT" in line.upper()), None)
    if hi is None:
        return False, None, "no header"
    return True, pd.read_csv(io.StringIO("\n".join(raw[hi:])), on_bad_lines="skip"), ""


def evaluate(name: str, df: pd.DataFrame | None, target: date) -> tuple[int, str]:
    if df is None:
        return 0, ""
    d = df.copy()
    if "OPR_DT" in d.columns:
        d = d[pd.to_datetime(d["OPR_DT"], errors="coerce").dt.date == target]
    if name == "lmp_dam":
        d = d[(d.get("NODE") == "TH_SP15_GEN-APND") & (d.get("LMP_TYPE") == "LMP")]
    elif name.startswith("load"):
        d = d[d.get("TAC_AREA_NAME") == "CA ISO-TAC"]
    elif name == "ren_dam":
        d = d[d.get("TRADING_HUB") == "SP15"]
    hours = int(d["OPR_HR"].nunique()) if "OPR_HR" in d.columns else 0
    return len(d), str(hours)


def probe(target: date) -> list[dict]:
    exp = expected_hours(target)
    now_pt = datetime.now(LA)
    now_bj = now_pt.astimezone(BJ)
    rows = []
    for name, q in DATASETS.items():
        time.sleep(2)  # 尊重 OASIS 限速
        status, content, err = None, b"", ""
        try:
            status, content = fetch(q, target)
            has_csv, df, perr = parse_zip(content)
            err = perr
            n, hours = evaluate(name, df, target)
            hours_i = int(hours) if hours else 0
            complete = bool(hours_i >= exp)
        except Exception as e:
            has_csv, n, hours_i, complete = False, 0, 0, False
            err = f"{type(e).__name__}: {str(e)[:160]}"
        rows.append({
            "probe_time_pt": now_pt.isoformat(timespec="seconds"),
            "probe_time_bj": now_bj.isoformat(timespec="seconds"),
            "target_day": target.isoformat(), "dataset": name,
            "http_status": status, "bytes": len(content),
            "has_csv": bool(has_csv), "rows_target": n, "hours": hours_i,
            "expected_hours": exp, "complete": complete, "error": err,
            "fetched_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        })
        print(f"{name:9s} has_csv={has_csv} rows={n:4d} hours={hours_i:2d}/{exp} "
              f"complete={complete} {err[:80]}", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-day", default=None, help="运行日 D；默认明天 PT")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    if args.target_day:
        target = date.fromisoformat(args.target_day)
    else:
        target = (datetime.now(LA) + timedelta(days=1)).date()
    print(f"target_day={target} expected_hours={expected_hours(target)} "
          f"probe_time_pt={datetime.now(LA).isoformat(timespec='seconds')}", flush=True)
    rows = probe(target)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_header = not out.exists()
    pd.DataFrame(rows, columns=FIELDS).to_csv(out, mode="a", header=write_header,
                                              index=False, encoding="utf-8-sig")
    done = sum(1 for r in rows if r["complete"])
    print(f"SUMMARY {done}/{len(rows)} complete; saved {out}", flush=True)
    return 0 if done == len(rows) else 2


if __name__ == "__main__":
    sys.exit(main())
