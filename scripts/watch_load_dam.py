#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""轮询 OASIS 某数据集，直到目标运行日 24 小时全部出现后立即退出。

默认盯 `load_dam`；用 `--dataset lmp_dam` 可盯 DA LMP 出清。
用途：数据一出就触发宽表更新，不等截止。

退出码：0 = 已就绪；1 = 超时仍未就绪；2 = 参数/异常。
"""
from __future__ import annotations

import argparse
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
LOG = ROOT / "data_raw" / "experiments" / "watch_load_dam.log"


def emit(msg: str) -> None:
    line = f"{datetime.now(LA).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def check(target: date, dataset: str = "load_dam") -> tuple[int, int, str]:
    """返回 (rows, hours, err)。"""
    try:
        _, content = fetch(DATASETS[dataset], target, timeout=25)
        has_csv, df, perr = parse_zip(content)
        if not has_csv or df is None:
            return 0, 0, perr
        d = df[pd.to_datetime(df["OPR_DT"], errors="coerce").dt.date == target]
        if dataset == "lmp_dam":
            if "NODE" in d.columns:
                d = d[d["NODE"] == "TH_SP15_GEN-APND"]
            if "LMP_TYPE" in d.columns:
                d = d[d["LMP_TYPE"] == "LMP"]
        elif dataset.startswith("load"):
            d = d[d["TAC_AREA_NAME"] == "CA ISO-TAC"]
        elif dataset == "ren_dam":
            d = d[d["TRADING_HUB"] == "SP15"]
        return len(d), int(d["OPR_HR"].nunique()), ""
    except Exception as e:  # noqa: BLE001
        return 0, 0, f"{type(e).__name__}: {str(e)[:120]}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-day", default=None, help="运行日 D；默认明天 PT")
    ap.add_argument("--dataset", default="load_dam",
                    help="load_dam / lmp_dam / atc_dam / as_req / ren_dam / load_2da ...")
    ap.add_argument("--interval", type=float, default=120, help="轮询间隔秒")
    ap.add_argument("--max-hours", type=float, default=4, help="最长等待小时")
    args = ap.parse_args()

    target = (date.fromisoformat(args.target_day) if args.target_day
              else (datetime.now(LA) + timedelta(days=1)).date())
    exp = expected_hours(target)
    deadline = datetime.now(LA) + timedelta(hours=args.max_hours)
    cutoff = datetime(target.year, target.month, target.day, 10, 0, tzinfo=LA) - timedelta(days=1)
    emit(f"WATCH start target={target} dataset={args.dataset} expected_hours={exp} "
         f"cutoff_pt={cutoff.isoformat(timespec='seconds')} "
         f"interval={args.interval}s max_hours={args.max_hours}")

    last = ""
    while datetime.now(LA) < deadline:
        rows, hours, err = check(target, args.dataset)
        now = datetime.now(LA)
        status = f"rows={rows} hours={hours}/{exp} "
        mins = (cutoff - now).total_seconds() / 60
        status += f"minutes_to_cutoff={mins:+.1f} {err[:80]}"
        if status != last:
            emit(status)
            last = status
        if hours >= exp:
            emit(f"READY {args.dataset} {hours}/{exp} for {target} at {now.isoformat(timespec='seconds')} "
                 f"({mins:+.1f} min to cutoff)")
            return 0
        time.sleep(args.interval)

    emit(f"TIMEOUT after {args.max_hours}h; last state: {last}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
