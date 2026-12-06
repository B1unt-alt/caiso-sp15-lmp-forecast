#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
随机抽样验证面板：直接查 OASIS 官方数据，逐小时比对 SP15 LMP、
日前负荷预测、2DA/7DA、SP15 风光 DAM 预测。

用法：
python scripts/verify_panel_sample.py --n 4 --seed 42
python scripts/verify_panel_sample.py --dates 2024-06-15,2025-01-15,2026-08-27,2026-11-18
"""

from __future__ import annotations

import argparse
import io
import random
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

ROOT = Path(__file__).resolve().parent.parent
PANEL = ROOT / "data_raw" / "panel" / "panel_exogenous_da_2024_2026_no_fuel.csv.gz"
OUT = ROOT / "data_raw" / "panel" / "sample_verification.md"
OASIS = "https://oasis.caiso.com/oasisapi/SingleZip"
LA = ZoneInfo("America/Los_Angeles")
UTC = ZoneInfo("UTC")


def fmt(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y%m%dT%H:%M-0000")


def local_midnight(d: date) -> datetime:
    return datetime(d.year, d.month, d.day, tzinfo=LA)


def read_zip_csv(content: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        csvs = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csvs:
            text = ""
            for n in zf.namelist():
                if n.lower().endswith((".xml", ".txt", ".html")):
                    text = zf.read(n).decode("utf-8", "replace")
                    break
            raise ValueError(f"OASIS 无 CSV：{text[:300]}")
        raw = zf.read(csvs[0]).decode("utf-8-sig", "replace").splitlines()
    idx = next((i for i, l in enumerate(raw) if "INTERVALSTARTTIME_GMT" in l.upper()), None)
    if idx is None:
        raise ValueError("CSV 无 INTERVALSTARTTIME_GMT")
    return pd.read_csv(io.StringIO("\n".join(raw[idx:])), on_bad_lines="skip")


def query(queryname: str, params: dict, d: date, timeout: int,
          proxy: str | None, delay: float) -> pd.DataFrame:
    p = {
        "queryname": queryname,
        "version": "1",
        "resultformat": "6",
        "startdatetime": fmt(local_midnight(d)),
        "enddatetime": fmt(local_midnight(d + timedelta(days=1))),
    }
    p.update(params)
    proxies = {"http": proxy, "https": proxy} if proxy else None
    last = None
    for attempt in range(4):
        try:
            r = requests.get(OASIS, params=p, timeout=timeout,
                             proxies=proxies,
                             headers={"User-Agent": "caiso-panel-verify/1.0"})
            if r.status_code == 429:
                time.sleep(10)
                continue
            r.raise_for_status()
            df = read_zip_csv(r.content)
            time.sleep(delay)
            return df
        except Exception as e:
            last = e
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"{queryname} {d} 查询失败：{last}")


def compare(label: str, panel_s: pd.Series, oasis_s: pd.Series,
            out_rows: list) -> None:
    idx = panel_s.index.intersection(oasis_s.index)
    p = panel_s.loc[idx].astype(float)
    o = oasis_s.loc[idx].astype(float)
    diff = (p - o).abs()
    out_rows.append({
        "variable": label,
        "panel_rows": len(panel_s),
        "oasis_rows": len(oasis_s),
        "matched_hours": len(idx),
        "max_abs_diff": float(diff.max()) if len(diff) else None,
        "mismatch_gt_1e-6": int((diff > 1e-6).sum()) if len(diff) else None,
    })


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dates", default=None,
                    help="逗号分隔；不给就随机抽")
    ap.add_argument("--timeout", type=int, default=90)
    ap.add_argument("--proxy", default=None)
    ap.add_argument("--delay", type=float, default=5.2)
    args = ap.parse_args()

    panel = pd.read_csv(PANEL, parse_dates=["interval_start_utc"])
    panel["operating_day"] = panel["operating_day"].astype(str)

    if args.dates:
        dates = [x.strip() for x in args.dates.split(",") if x.strip()]
    else:
        ok = (panel.groupby("operating_day")
              .agg(ren_missing=("ren_dam_missing", "max"),
                   dst=("is_dst_transition", "max"))
              .reset_index())
        ok = ok[(ok["ren_missing"] == 0) & (ok["dst"] == 0)]["operating_day"].tolist()
        random.seed(args.seed)
        dates = random.sample(ok, min(args.n, len(ok)))
        # 总是加入最新一天，确保“昨天”的数据也被验证
        latest = panel["operating_day"].max()
        if latest not in dates:
            dates.append(latest)
        dates = sorted(dates)

    print("验证日期：", dates)
    lines = ["# 面板抽样验证（对 OASIS 官方数据）", "",
             f"- 生成时间：{pd.Timestamp.now():%Y-%m-%d %H:%M:%S}",
             f"- 日期：{', '.join(dates)}", ""]

    all_rows = []
    for ds in dates:
        d = date.fromisoformat(ds)
        print(f"\n=== {ds} ===")
        p = panel[panel["operating_day"] == ds].set_index("hour_ending")
        rows: list[dict] = []

        # LMP
        lmp = query("PRC_LMP",
                    {"market_run_id": "DAM", "node": "TH_SP15_GEN-APND"},
                    d, args.timeout, args.proxy, args.delay)
        lmp = lmp[lmp["OPR_DT"].astype(str) == ds]
        piv = lmp.pivot_table(index="OPR_HR", columns="XML_DATA_ITEM",
                              values="MW", aggfunc="first")
        mapping = {
            "LMP_PRC": "lmp_dam_usd_mwh",
            "LMP_ENE_PRC": "lmp_energy_usd_mwh",
            "LMP_CONG_PRC": "lmp_congestion_usd_mwh",
            "LMP_LOSS_PRC": "lmp_loss_usd_mwh",
            "LMP_GHG_PRC": "lmp_ghg_usd_mwh",
        }
        for src, col in mapping.items():
            if src in piv.columns and col in p.columns:
                compare(f"{src}", p[col], piv[src], rows)

        # load DAM/2DA/7DA
        for run, item, col in [
            ("DAM", "SYS_FCST_DA_MW", "load_dam_mw"),
            ("2DA", "SYS_FCST_2DA_MW", "load_2da_mw"),
            ("7DA", "SYS_FCST_7DA_MW", "load_7da_mw"),
        ]:
            ld = query("SLD_FCST", {"market_run_id": run}, d,
                       args.timeout, args.proxy, args.delay)
            ld = ld[ld["OPR_DT"].astype(str) == ds]
            ld = ld[ld["TAC_AREA_NAME"].astype(str).str.upper()
                    .str.replace(" ", "", regex=False) == "CAISO-TAC"]
            ld = ld[ld["XML_DATA_ITEM"].astype(str) == item]
            s = ld.groupby("OPR_HR")["MW"].first()
            compare(f"SLD_FCST {run}", p[col], s, rows)

        # renewable DAM
        ren = query("SLD_REN_FCST",
                    {"market_run_id": "DAM", "trading_hub": "SP15"},
                    d, args.timeout, args.proxy, args.delay)
        ren = ren[ren["OPR_DT"].astype(str) == ds]
        ren = ren[ren["TRADING_HUB"].astype(str).str.upper() == "SP15"]
        rp = ren.pivot_table(index="OPR_HR", columns="RENEWABLE_TYPE",
                             values="MW", aggfunc="sum")
        for src, col in [("Solar", "solar_dam_mw"), ("Wind", "wind_dam_mw")]:
            if src in rp.columns and col in p.columns:
                compare(f"REN DAM {src}", p[col], rp[src], rows)

        for r in rows:
            r["date"] = ds
            all_rows.append(r)
            print(f"{r['variable']:<20} matched={r['matched_hours']:>3} "
                  f"max_diff={r['max_abs_diff']:.6g} bad={r['mismatch_gt_1e-6']}")

        lines.append(f"## {ds}")
        lines.append("")
        lines.append("| 变量 | panel 行数 | OASIS 行数 | 匹配小时 | max abs diff | >1e-6 行数 |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for r in rows:
            lines.append(f"| {r['variable']} | {r['panel_rows']} | {r['oasis_rows']} | "
                         f"{r['matched_hours']} | {r['max_abs_diff']:.6g} | "
                         f"{r['mismatch_gt_1e-6']} |")
        lines.append("")

    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWROTE {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
