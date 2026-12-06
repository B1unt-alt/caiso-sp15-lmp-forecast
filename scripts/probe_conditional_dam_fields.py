#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""实测「条件可用」字段在 D-1 10:00 PT 截止前是否可得。

对应 `data_raw/combined/field_availability.md` 第 2 节的 18 列：
  load_dam_mw                      -> SLD_FCST DAM, CA ISO-TAC
  atc_*        (11 列)             -> TRNS_ATC  DAM
  as_req_*     (4 列)              -> AS_REQ    DAM, as_type=ALL, as_region=ALL
  outage_n / outage_curtailed_mw   -> TRNS_OUTAGE（无 market_run_id）

另外带一个对照：
  lmp_dam      (标签, 不应可用)     -> PRC_LMP DAM, TH_SP15_GEN-APND

每个数据集每次运行写一行到 CSV；连续跑即可还原「首次可得时刻」。
截止定义：运行日 D 的预测必须在加州 D-1 10:00 PT 前提交。
"""
from __future__ import annotations

import argparse
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from probe_oasis_publication import expected_hours, fetch, parse_zip  # noqa: E402

LA = ZoneInfo("America/Los_Angeles")
BJ = ZoneInfo("Asia/Shanghai")
UTC = ZoneInfo("UTC")

OUT = ROOT / "data_raw" / "experiments" / "conditional_fields_probe.csv"
LOG = ROOT / "data_raw" / "experiments" / "conditional_fields_probe.log"

# 宽表列 -> OASIS 查询
DATASETS = {
    "load_dam": {"queryname": "SLD_FCST", "market_run_id": "DAM"},
    "atc_dam": {"queryname": "TRNS_ATC", "market_run_id": "DAM"},
    "as_req": {"queryname": "AS_REQ", "market_run_id": "DAM",
               "as_type": "ALL", "as_region": "ALL"},
    "outage": {"queryname": "TRNS_OUTAGE"},
    "lmp_dam": {"queryname": "PRC_LMP", "market_run_id": "DAM",
                "node": "TH_SP15_GEN-APND"},
}

FIELDS = [
    "probe_time_pt", "probe_time_bj", "target_day",
    "cutoff_pt", "minutes_to_cutoff", "before_cutoff",
    "dataset", "http_status", "bytes", "has_csv",
    "rows_target", "hours", "expected_hours", "complete", "available",
    "detail", "error", "fetched_at_utc",
]


def _dates(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce").dt.date


def eval_hourly(name: str, df: pd.DataFrame, target: date) -> tuple[int, int, str]:
    """返回 (rows_target, hours, detail)。"""
    d = df
    if "OPR_DT" in d.columns:
        d = d[_dates(d["OPR_DT"]) == target]
    if name == "load_dam" and "TAC_AREA_NAME" in d.columns:
        d = d[d["TAC_AREA_NAME"] == "CA ISO-TAC"]
    elif name == "lmp_dam":
        if "NODE" in d.columns:
            d = d[d["NODE"] == "TH_SP15_GEN-APND"]
        if "LMP_TYPE" in d.columns:
            d = d[d["LMP_TYPE"] == "LMP"]
    hours = int(d["OPR_HR"].nunique()) if "OPR_HR" in d.columns else 0
    detail = ""
    if name == "as_req" and "ANC_TYPE" in d.columns and len(d):
        detail = "types=" + ",".join(sorted(d["ANC_TYPE"].dropna().unique()))
    if name == "atc_dam" and "TI_ID" in d.columns and len(d):
        detail = f"ties={d['TI_ID'].nunique()}"
    return len(d), hours, detail


def eval_outage(df: pd.DataFrame, target: date) -> tuple[int, int, str]:
    """TRNS_OUTAGE 没有 OPR_HR；按记录的有效期是否覆盖 target 判断。"""
    sd, ed = _dates(df.get("START_DATE")), _dates(df.get("END_DATE"))
    if sd is None or ed is None:
        return 0, 0, "no START_DATE/END_DATE"
    sel = (sd <= target) & (ed >= target)
    d = df[sel]
    n = len(d)
    if not n:
        return 0, 0, "no outage record covers target day"
    upd = pd.to_datetime(d.get("UPD_DATE"), errors="coerce")
    latest = upd.max()
    curt = pd.to_numeric(d.get("CURTAILED_OTC_MW"), errors="coerce")
    audit = d["AUDIT_TYPE"].value_counts().to_dict() if "AUDIT_TYPE" in d.columns else {}
    detail = (f"records={n}; distinct_ti={d.get('TI_ID', pd.Series()).nunique()}; "
              f"audit={audit}; n_with_curtail={int((curt > 0).sum())}; "
              f"max_curtail_mw={0 if curt.isna().all() else round(float(curt.max()), 1)}; "
              + (f"latest_upd={latest.isoformat(timespec='seconds')}" if pd.notna(latest)
                 else "latest_upd=NA"))
    return n, 24 if n else 0, detail


def _emit(msg: str, log_path: Path) -> None:
    """同时打印到 stdout 并追加到日志（任务计划器调用时无控制台）。"""
    print(msg, flush=True)
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(msg + "\n")
    except Exception:  # noqa: BLE001
        pass


def probe(target: date, timeout: int = 25, log_path: Path | None = None) -> list[dict]:
    exp = expected_hours(target)
    now_pt = datetime.now(LA)
    cutoff = datetime(target.year, target.month, target.day, 10, 0, tzinfo=LA) - timedelta(days=1)
    minutes = round((cutoff - now_pt).total_seconds() / 60, 1)
    rows = []
    for name, q in DATASETS.items():
        status, content, err = None, b"", ""
        has_csv, n, hours_i, detail = False, 0, 0, ""
        try:
            status, content = fetch(q, target, timeout=timeout)
            has_csv, df, perr = parse_zip(content)
            err = perr
            if has_csv and df is not None:
                if name == "outage":
                    n, hours_i, detail = eval_outage(df, target)
                else:
                    n, hours_i, detail = eval_hourly(name, df, target)
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {str(e)[:160]}"
        rows.append({
            "probe_time_pt": now_pt.isoformat(timespec="seconds"),
            "probe_time_bj": now_pt.astimezone(BJ).isoformat(timespec="seconds"),
            "target_day": target.isoformat(),
            "cutoff_pt": cutoff.isoformat(timespec="seconds"),
            "minutes_to_cutoff": minutes,
            "before_cutoff": bool(now_pt <= cutoff),
            "dataset": name,
            "http_status": status, "bytes": len(content),
            "has_csv": bool(has_csv), "rows_target": int(n), "hours": int(hours_i),
            "expected_hours": exp, "complete": bool(hours_i >= exp),
            "available": bool(has_csv and n > 0),
            "detail": detail, "error": err,
            "fetched_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        })
        _emit(f"{now_pt.isoformat(timespec='seconds')} {name:9s} has_csv={str(has_csv):5s} "
              f"rows={n:4d} hours={hours_i:2d}/{exp} avail={rows[-1]['available']} "
              f"{detail[:110]} {err[:70]}", log_path or LOG)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-day", default=None, help="运行日 D（加州日期）；默认明天 PT")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--timeout", type=int, default=25)
    args = ap.parse_args()

    target = (date.fromisoformat(args.target_day) if args.target_day
              else (datetime.now(LA) + timedelta(days=1)).date())
    now_pt = datetime.now(LA)
    cutoff = datetime(target.year, target.month, target.day, 10, 0, tzinfo=LA) - timedelta(days=1)
    print(f"target_day={target} expected_hours={expected_hours(target)} "
          f"now_pt={now_pt.isoformat(timespec='seconds')} "
          f"cutoff_pt={cutoff.isoformat(timespec='seconds')} "
          f"minutes_to_cutoff={round((cutoff - now_pt).total_seconds() / 60, 1)}", flush=True)

    rows = probe(target, timeout=args.timeout)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=FIELDS).to_csv(
        out, mode="a", header=not out.exists(), index=False, encoding="utf-8-sig")

    avail = [r["dataset"] for r in rows if r["available"]]
    print(f"SUMMARY available={','.join(avail) if avail else 'none'} saved={out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
