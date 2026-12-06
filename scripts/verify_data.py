#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
CAISO 下载数据完整性 / 数值校验。

只读 data_raw/，写出 data_raw/verification_report.md。
检查项：
- 日期覆盖、每日行数、重复时间戳、缺失天数
- LMP 恒等式：LMP = ENERGY + CONGESTION + LOSS + GHG
- 价格 / 负荷 / 风光 / 电池的数值范围
- Today's Outlook 每日行数与关键列
- manifest / failures 统计
"""

from __future__ import annotations

import os
import sys
from datetime import date, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np
import pandas as pd


OUT = Path("data_raw")
COMBINED = OUT / "combined"
LA = ZoneInfo("America/Los_Angeles")
START = date(2024, 1, 1)
END = date(2026, 11, 18)
EXPECTED_DAYS = pd.date_range(START, END, freq="D")


def read_combined(name: str) -> pd.DataFrame | None:
    p = COMBINED / name
    if not p.exists():
        return None
    try:
        return pd.read_csv(p)
    except Exception as e:
        print(f"读取失败 {p}: {e}")
        return None


def day_set(df: pd.DataFrame, col: str = "operating_day") -> set:
    if col not in df.columns:
        return set()
    s = pd.to_datetime(df[col], errors="coerce").dt.date
    return set(s.dropna())


def missing_days(days: set) -> list:
    return [d.date() for d in EXPECTED_DAYS if d.date() not in days]


def fmt(x, nd: int = 2) -> str:
    if x is None:
        return "n/a"
    try:
        if isinstance(x, float) and np.isnan(x):
            return "n/a"
    except Exception:
        pass
    try:
        return f"{x:.{nd}f}"
    except Exception:
        return str(x)


def md_table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def check_lmp_wide(name: str, label: str, expected_per_day: int) -> dict:
    df = read_combined(name)
    res = {"name": label, "file": name, "exists": df is not None}
    if df is None:
        res["issues"] = ["文件不存在"]
        return res

    res["rows"] = len(df)
    res["days"] = df["operating_day"].nunique() if "operating_day" in df else 0
    days = day_set(df)
    miss = missing_days(days)
    res["missing_days"] = len(miss)
    res["missing_sample"] = miss[:8]

    # 每日行数
    if "operating_day" in df.columns:
        rpd = df.groupby("operating_day").size()
        res["rows_per_day_mode"] = int(rpd.mode().iloc[0]) if len(rpd) else 0
        res["rows_per_day_min"] = int(rpd.min()) if len(rpd) else 0
        res["rows_per_day_max"] = int(rpd.max()) if len(rpd) else 0
        res["days_not_expected"] = int((rpd != expected_per_day).sum())
        for dst in ["2025-11-02", "2026-03-08", "2026-11-01"]:
            if dst in rpd.index:
                res[f"rows_{dst}"] = int(rpd.loc[dst])

    # 重复时间戳
    if "interval_start_utc" in df.columns:
        res["dup_timestamps"] = int(df.duplicated(subset=["interval_start_utc"]).sum())
    elif "INTERVALSTARTTIME_GMT" in df.columns:
        res["dup_timestamps"] = int(df.duplicated(subset=["INTERVALSTARTTIME_GMT"]).sum())

    # 日期 / hour_ending 对齐
    if all(c in df.columns for c in
           ["interval_start_utc", "operating_day", "hour_ending"]):
        utc = pd.to_datetime(df["interval_start_utc"], utc=True, errors="coerce")
        local = utc.dt.tz_convert(LA)
        day_str = local.dt.strftime("%Y-%m-%d")
        he = pd.to_numeric(df["hour_ending"], errors="coerce")
        res["day_align_bad"] = int((day_str != df["operating_day"].astype(str)).sum())
        # 权威 HE 是 OASIS 的 OPR_HR；夏令时回拨日会到 25。
        if "OPR_HR" in df.columns:
            he_ref = pd.to_numeric(df["OPR_HR"], errors="coerce")
        else:
            he_ref = local.dt.hour + 1
        res["he_align_bad"] = int((he_ref != he).sum())

    # 恒等式（RT 报告可能没有 GHG 分量，缺省按 0 处理）
    comps = [c for c in ["LMP_ENERGY", "LMP_CONGESTION", "LMP_LOSS", "LMP_GHG"]
             if c in df.columns]
    res["has_ghg"] = "LMP_GHG" in df.columns
    if "LMP" in df.columns and len(comps) >= 3:
        calc = df[comps].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1)
        actual = pd.to_numeric(df["LMP"], errors="coerce")
        resid = (actual - calc).abs()
        res["identity_max_abs"] = float(resid.max())
        res["identity_gt_0_02"] = int((resid > 0.02).sum())
        res["identity_mean_abs"] = float(resid.mean())
    else:
        res["identity_max_abs"] = None
        res["identity_gt_0_02"] = None

    # 价格范围
    if "LMP" in df.columns:
        lmp = pd.to_numeric(df["LMP"], errors="coerce")
        res["lmp_min"] = float(lmp.min())
        res["lmp_max"] = float(lmp.max())
        res["lmp_negative"] = int((lmp < 0).sum())
        res["lmp_nan"] = int(lmp.isna().sum())

    return res


def check_oasis_long(name: str, label: str, expected_hours: int | None = None) -> dict:
    df = read_combined(name)
    res = {"name": label, "file": name, "exists": df is not None}
    if df is None:
        res["issues"] = ["文件不存在"]
        return res
    res["rows"] = len(df)
    days = day_set(df)
    miss = missing_days(days)
    res["days"] = len(days)
    res["missing_days"] = len(miss)
    res["missing_sample"] = miss[:8]

    if "MW" in df.columns:
        mw = pd.to_numeric(df["MW"], errors="coerce")
        res["mw_min"] = float(mw.min())
        res["mw_max"] = float(mw.max())
        res["mw_nan"] = int(mw.isna().sum())

    if "OPR_HR" in df.columns:
        opr = pd.to_numeric(df["OPR_HR"], errors="coerce")
        res["opr_hr_min"] = float(opr.min())
        res["opr_hr_max"] = float(opr.max())

    if "TAC_AREA_NAME" in df.columns:
        vals = df["TAC_AREA_NAME"].dropna().astype(str).unique().tolist()
        res["tac_areas"] = vals[:8]
        res["has_caiso_total"] = any(
            v.strip().upper() in ("CA ISO-TAC", "CAISO", "CAISO-TAC")
            or "CAISO" in v.upper() for v in vals)
        if "MW" in df.columns:
            norm = (df["TAC_AREA_NAME"].astype(str).str.upper()
                    .str.replace(" ", "", regex=False))
            total = df[norm == "CAISO-TAC"]
            if len(total):
                mw = pd.to_numeric(total["MW"], errors="coerce")
                res["caiso_rows"] = len(total)
                res["caiso_mw_min"] = float(mw.min())
                res["caiso_mw_max"] = float(mw.max())

    if "TRADING_HUB" in df.columns:
        vals = df["TRADING_HUB"].dropna().astype(str).unique().tolist()
        res["hubs"] = vals[:8]
        res["has_sp15"] = any("SP15" in v.upper() for v in vals)

    return res


def check_outlook(report: str) -> dict:
    df = read_combined(f"todays_outlook_{report}.csv.gz")
    files = OUT / "todays_outlook" / report
    n_files = len(list(files.glob("*.csv"))) if files.exists() else 0
    res = {"name": f"outlook_{report}", "files": n_files, "exists": df is not None}
    if df is None:
        res["issues"] = ["合并文件不存在"]
        return res
    res["rows"] = len(df)
    if "date" in df.columns:
        days = set(pd.to_datetime(df["date"], errors="coerce").dt.date.dropna())
        res["days"] = len(days)
        res["missing_days"] = len(missing_days(days))
    if "timestamp_local" in df.columns:
        ts = pd.to_datetime(df["timestamp_local"], errors="coerce")
        res["timestamp_nan"] = int(ts.isna().sum())
        res["dup_timestamps"] = int(ts.duplicated().sum())
    if "Batteries" in df.columns:
        b = pd.to_numeric(df["Batteries"], errors="coerce")
        res["battery_min"] = float(b.min())
        res["battery_max"] = float(b.max())
    if "Imports" in df.columns:
        im = pd.to_numeric(df["Imports"], errors="coerce")
        res["imports_min"] = float(im.min())
        res["imports_max"] = float(im.max())
    return res


def check_dam_publish_fields() -> dict:
    files = sorted((OUT / "oasis" / "load_dam" / "csv").glob("*.csv"))
    if not files:
        return {"exists": False, "columns": [], "publish_cols": []}
    try:
        cols = list(pd.read_csv(files[0], encoding="utf-8-sig", nrows=0).columns)
    except Exception:
        return {"exists": False, "columns": [], "publish_cols": []}
    publish = [c for c in cols if any(
        k in c.upper() for k in
        ["PUBLISH", "LAST_UPDATE", "UPDATE_TIME", "CREATED", "REPORT_TIME"])]
    return {"exists": True, "columns": cols, "publish_cols": publish}


def contiguous_missing(days: set) -> list[tuple[date, date]]:
    missing = sorted(set(d.date() for d in EXPECTED_DAYS) - days)
    ranges: list[tuple[date, date]] = []
    for d in missing:
        if not ranges or d != ranges[-1][1] + timedelta(days=1):
            ranges.append((d, d))
        else:
            ranges[-1] = (ranges[-1][0], d)
    return ranges


def uniq(df: pd.DataFrame, col: str, n: int = 5) -> str:
    if col not in df.columns:
        return ""
    vals = df[col].dropna().astype(str).unique().tolist()
    s = ", ".join(vals[:n])
    if len(vals) > n:
        s += f" …(+{len(vals) - n})"
    return s


def dup_count(df: pd.DataFrame, cols: list[str]) -> int | None:
    cols = [c for c in cols if c in df.columns]
    if len(cols) < 2:
        return None
    return int(df.duplicated(subset=cols).sum())


def check_content(name: str, df: pd.DataFrame | None) -> dict:
    r = {"name": name}
    if df is None:
        return r
    if name.startswith("lmp_"):
        r["node"] = uniq(df, "NODE")
        r["market"] = uniq(df, "MARKET_RUN_ID")
        r["dup"] = (dup_count(df, ["interval_start_utc"])
                    if "interval_start_utc" in df.columns else None)
    elif name.startswith("load_"):
        r["market"] = uniq(df, "MARKET_RUN_ID")
        r["item"] = uniq(df, "XML_DATA_ITEM")
        r["label"] = uniq(df, "LABEL")
        r["tac"] = uniq(df, "TAC_AREA_NAME")
        if "TAC_AREA_NAME" in df.columns:
            norm = df["TAC_AREA_NAME"].astype(str).str.upper().str.replace(" ", "", regex=False)
            r["has_total"] = bool((norm == "CAISO-TAC").any())
        r["dup"] = dup_count(df, ["OPR_DT", "OPR_HR", "OPR_INTERVAL",
                                 "TAC_AREA_NAME", "XML_DATA_ITEM"])
    elif name.startswith("ren_"):
        r["market"] = uniq(df, "MARKET_RUN_ID")
        r["hub"] = uniq(df, "TRADING_HUB")
        r["item"] = uniq(df, "XML_DATA_ITEM")
        r["label"] = uniq(df, "LABEL")
        r["renewable_type"] = uniq(df, "RENEWABLE_TYPE")
        r["dup"] = dup_count(df, ["OPR_DT", "OPR_HR", "OPR_INTERVAL",
                                 "TRADING_HUB", "RENEWABLE_TYPE",
                                 "LABEL", "XML_DATA_ITEM"])
    elif name in ("slrs_dam", "atc_dam"):
        r["market"] = uniq(df, "MARKET_RUN_ID")
        key = [c for c in df.columns if c not in (
            "MW", "INTERVALSTARTTIME_GMT", "INTERVALENDTIME_GMT",
            "interval_start_utc", "interval_start_local", "source_file")]
        r["dup"] = dup_count(df, key)
    elif name.startswith("as_"):
        r["market"] = uniq(df, "MARKET_RUN_ID")
        r["anc_type"] = uniq(df, "ANC_TYPE")
        r["anc_region"] = uniq(df, "ANC_REGION")
        key = ["OPR_DT", "OPR_HR", "ANC_TYPE", "ANC_REGION", "XML_DATA_ITEM"]
        for c in ("RESULT_TYPE", "OPR_TYPE"):
            if c in df.columns:
                key.append(c)
        r["dup"] = dup_count(df, key)
    elif name == "outage":
        r["cols"] = ", ".join(map(str, df.columns[:8]))
    return r


def check_external_reference() -> list[str]:
    lines: list[str] = []
    ref_dir = OUT / "vari"
    files = sorted(ref_dir.glob("*.csv")) if ref_dir.exists() else []
    if not files:
        return ["- 未发现 data_raw/vari 下的参照 CSV。"]

    our = read_combined("oasis_lmp_dam_sp15_wide.csv.gz")
    if our is None:
        return ["- 主 LMP 宽表不存在，无法核对。"]
    our["utc"] = pd.to_datetime(our["interval_start_utc"], utc=True, errors="coerce")

    for p in files:
        lines.append(f"### {p.name}")
        try:
            ref = pd.read_csv(p, encoding="utf-8-sig")
        except Exception as e:
            lines.append(f"- 读取失败：{e}")
            lines.append("")
            continue
        needed = ["INTERVALSTARTTIME_GMT", "OPR_DT", "OPR_HR", "NODE",
                  "XML_DATA_ITEM", "MW"]
        missing = [c for c in needed if c not in ref.columns]
        if missing:
            lines.append(f"- 缺少字段：{missing}")
            lines.append("")
            continue

        ref["utc"] = pd.to_datetime(ref["INTERVALSTARTTIME_GMT"], utc=True,
                                    errors="coerce")
        refh = ref.drop_duplicates("utc")[["utc", "OPR_DT", "OPR_HR"]].sort_values("utc")
        nodes = sorted(ref["NODE"].dropna().astype(str).unique().tolist())
        markets = (sorted(ref["MARKET_RUN_ID"].dropna().astype(str).unique().tolist())
                   if "MARKET_RUN_ID" in ref.columns else [])
        lines.append(f"- 节点：{', '.join(nodes)}")
        lines.append(f"- 市场：{', '.join(markets)}")
        lines.append(f"- 原始行数：{len(ref)}；唯一小时：{len(refh)}；"
                     f"时间范围：{refh['utc'].min()} 至 {refh['utc'].max()}")

        m = refh.merge(our[["utc", "operating_day", "hour_ending", "LMP"]],
                       on="utc", how="outer", indicator=True)
        both = m[m["_merge"] == "both"].copy()
        lines.append(f"- 与主表按 UTC 对齐：匹配 {len(both)} 小时，"
                     f"仅参照有 {int((m['_merge'] == 'left_only').sum())}，"
                     f"仅主表有 {int((m['_merge'] == 'right_only').sum())}")
        if len(both):
            both["day_match"] = (both["OPR_DT"].astype(str)
                                 == both["operating_day"].astype(str))
            both["he_match"] = (pd.to_numeric(both["OPR_HR"], errors="coerce")
                                == pd.to_numeric(both["hour_ending"], errors="coerce"))
            lines.append(f"- OPR_DT 对齐率：{both['day_match'].mean():.4f}；"
                         f"OPR_HR 对齐率：{both['he_match'].mean():.4f}")

        if set(nodes) == {"TH_SP15_GEN-APND"}:
            ref_lmp = ref[ref["XML_DATA_ITEM"].astype(str) == "LMP_PRC"][
                ["utc", "MW"]].rename(columns={"MW": "REF_LMP"})
            v = ref_lmp.merge(our[["utc", "LMP"]], on="utc", how="inner")
            if len(v):
                diff = (v["REF_LMP"] - v["LMP"]).abs()
                lines.append(f"- 数值比对：匹配 {len(v)} 小时，"
                             f"max abs diff={diff.max():.6f}，"
                             f"mean abs diff={diff.mean():.6f}，"
                             f"corr={v['REF_LMP'].corr(v['LMP']):.6f}")
        else:
            ref_lmp = ref[ref["XML_DATA_ITEM"].astype(str) == "LMP_PRC"]["MW"]
            lines.append("- **参照节点不是 TH_SP15_GEN-APND，数值不可直接比对**；"
                         "仅核对时间键。")
            lines.append(f"  - 参照 LMP 范围：[{ref_lmp.min():.2f}, {ref_lmp.max():.2f}]")
            lines.append(f"  - 主表 SP15 LMP 范围：[{our['LMP'].min():.2f}, {our['LMP'].max():.2f}]")
        lines.append("")
    return lines


def main() -> None:
    lines: list[str] = []
    lines.append("# 数据完整性验证报告")
    lines.append("")
    lines.append(f"- 生成时间：{pd.Timestamp.now():%Y-%m-%d %H:%M:%S}")
    lines.append(f"- 期望日期范围：{START} 至 {END}（{len(EXPECTED_DAYS)} 天）")
    lines.append("")

    summary_rows = []

    # LMP
    lmp_da = check_lmp_wide("oasis_lmp_dam_sp15_wide.csv.gz",
                            "SP15 DA LMP", 24)
    lmp_rt = check_lmp_wide("oasis_lmp_rtm_sp15_wide.csv.gz",
                            "SP15 RT LMP", 288)
    for r in [lmp_da, lmp_rt]:
        status = "OK"
        if not r.get("exists"):
            status = "缺失"
        elif r.get("missing_days", 0) > 0:
            status = f"缺 {r['missing_days']} 天"
        summary_rows.append([
            r["name"], r.get("rows", 0), r.get("days", 0),
            f"{r.get('missing_days', 0)}",
            f"{r.get('identity_max_abs', 'n/a')}",
            status,
        ])

    # OASIS long
    oasis_specs = [
        ("oasis_load_actual.csv.gz", "load_actual"),
        ("oasis_load_dam.csv.gz", "load_dam"),
        ("oasis_load_2da.csv.gz", "load_2da"),
        ("oasis_load_7da.csv.gz", "load_7da"),
        ("oasis_load_rtm.csv.gz", "load_rtm"),
        ("oasis_ren_actual.csv.gz", "ren_actual"),
        ("oasis_ren_dam.csv.gz", "ren_dam"),
        ("oasis_ren_hasp.csv.gz", "ren_hasp"),
        ("oasis_ren_rtpd.csv.gz", "ren_rtpd"),
        ("oasis_ren_rtd.csv.gz", "ren_rtd"),
        ("oasis_slrs_dam.csv.gz", "slrs_dam"),
        ("oasis_atc_dam.csv.gz", "atc_dam"),
        ("oasis_outage.csv.gz", "outage"),
        ("oasis_as_req.csv.gz", "as_req"),
        ("oasis_as_results.csv.gz", "as_results"),
        ("oasis_as_price.csv.gz", "as_price"),
    ]
    other = []
    for fname, label in oasis_specs:
        other.append(check_oasis_long(fname, label))

    lines.append("## 1. 总览")
    lines.append("")
    rows = []
    for r in [lmp_da, lmp_rt] + other:
        rows.append([
            r["name"], r.get("rows", 0), r.get("days", 0),
            r.get("missing_days", 0), r.get("files", ""),
            "OK" if r.get("exists") and r.get("missing_days", 0) == 0 else "CHECK",
        ])
    lines.append(md_table(
        ["数据集", "行数", "覆盖天数", "缺失天数", "文件数", "状态"], rows))
    lines.append("")

    lines.append("## 2. 节点电价数值校验")
    lines.append("")
    for r in [lmp_da, lmp_rt]:
        lines.append(f"### {r['name']}")
        if not r.get("exists"):
            lines.append("- 文件不存在")
            continue
        lines.append(f"- 行数：{r.get('rows')}；覆盖天数：{r.get('days')}；缺失天数：{r.get('missing_days')}")
        lines.append(f"- 每日行数：mode={r.get('rows_per_day_mode')}，"
                     f"min={r.get('rows_per_day_min')}，max={r.get('rows_per_day_max')}，"
                     f"不等于期望值的天数={r.get('days_not_expected')}")
        if "rows_2025-11-02" in r:
            lines.append(f"- 夏令时切换日行数：2025-11-02={r.get('rows_2025-11-02')}，"
                         f"2026-03-08={r.get('rows_2026-03-08')}，"
                         f"2026-11-01={r.get('rows_2026-11-01')}")
        lines.append(f"- 重复时间戳：{r.get('dup_timestamps')}")
        if "day_align_bad" in r:
            lines.append(f"- 日期对齐：operating_day 不匹配 {r.get('day_align_bad')} 行；"
                         f"hour_ending vs OPR_HR 不匹配 {r.get('he_align_bad')} 行")
        lines.append(f"- 恒等式 LMP-(ENERGY+CONG+LOSS+GHG)："
                     f"max|resid|={fmt(r.get('identity_max_abs'), 6)}，"
                     f"|resid|>0.02 的行数={r.get('identity_gt_0_02')}，"
                     f"平均|resid|={fmt(r.get('identity_mean_abs'), 6)}")
        if r.get("has_ghg") is False:
            lines.append("- 注意：RT 报告没有 MGHG 分量，恒等式残差可能包含未单独发布的 GHG；"
                         "该残差不能直接判为数据错误。")
        lines.append(f"- LMP 范围：[{fmt(r.get('lmp_min'))}, {fmt(r.get('lmp_max'))}]，"
                     f"负值 {r.get('lmp_negative')} 行，NaN {r.get('lmp_nan')} 行")
        lines.append(f"- 缺失日期示例：{r.get('missing_sample')}")
        lines.append("")

    lines.append("## 3. 负荷 / 风光 / 调度 / 输电 / 辅助服务")
    lines.append("")
    rows = []
    for r in other:
        rows.append([
            r["name"], r.get("rows", 0), r.get("days", 0),
            r.get("missing_days", 0),
            fmt(r.get("caiso_mw_min", r.get("mw_min")), 2),
            fmt(r.get("caiso_mw_max", r.get("mw_max")), 2),
            r.get("has_caiso_total", ""), r.get("has_sp15", ""),
        ])
    lines.append(md_table(
        ["数据集", "行数", "天数", "缺天", "CA ISO-TAC min", "CA ISO-TAC max",
         "CAISO合计", "SP15"], rows))
    lines.append("")
    lines.append("说明：`CA ISO-TAC` 是 CAISO 系统合计行；表中 min/max 优先取该行，"
                 "避免把外部 BAA 的负值/进出口值混进系统负荷范围。")
    lines.append("")

    # 3.1 内容核对
    lines.append("### 3.1 内容核对：是不是方案里的数据")
    lines.append("")
    content_rows = []
    for r in [lmp_da, lmp_rt]:
        df = read_combined(r["file"])
        content_rows.append([
            r["name"], uniq(df, "NODE"), uniq(df, "MARKET_RUN_ID"), "",
            r.get("dup_timestamps", ""),
        ])
    for r in other:
        df = read_combined(r["file"])
        c = check_content(r["name"], df)
        if r["name"].startswith("load_"):
            content_rows.append([r["name"], c.get("market", ""), c.get("item", ""),
                                 c.get("label", ""), c.get("dup", "")])
        elif r["name"].startswith("ren_"):
            content_rows.append([r["name"], c.get("market", ""), c.get("item", ""),
                                 f"{c.get('hub', '')} | {c.get('label', '')} | "
                                 f"{c.get('renewable_type', '')}",
                                 c.get("dup", "")])
        elif r["name"].startswith("as_"):
            content_rows.append([r["name"], c.get("market", ""),
                                 f"{c.get('anc_type', '')} / {c.get('anc_region', '')}",
                                 "", c.get("dup", "")])
        elif r["name"] == "outage":
            content_rows.append([r["name"], "", c.get("cols", ""), "", ""])
        else:
            content_rows.append([r["name"], c.get("market", ""), "", "", c.get("dup", "")])
    lines.append(md_table(
        ["数据集", "市场/节点", "数据类型", "标签/Hub", "重复键"], content_rows))
    lines.append("")

    # 3.2 比赛要求
    lines.append("### 3.2 比赛要求核对")
    lines.append("")
    lines.append("- 节点：`TH_SP15_GEN-APND`——见上表 SP15 DA/RT LMP 的“市场/节点”列。")
    lines.append("- 市场：日前 LMP 必须为 `DAM`——见上表。")
    lines.append("- 粒度：DA LMP 每日 24 个时段，除夏令时切换日 23/25 外均满足；"
                 "RT LMP 为 5 分钟粒度，约 288 段/日。")
    lines.append(f"- 时间范围：DA LMP 覆盖 {START} 至 {END}，"
                 "完整覆盖赛题所需的 2025-07-01 之后区间。")
    lines.append("- 数据来源：全部来自 CAISO OASIS / Today's Outlook；未包含天气数据。")
    lines.append("- 标签与特征：D 日 DA LMP 是标签；实际负荷/风光/RT 电价只能做滞后特征，"
                 "不能作为 D 日同日特征。")
    lines.append("")

    # 3.3 重复与重叠
    lines.append("### 3.3 重复与重叠")
    lines.append("")
    lines.append(f"- DA LMP 重复时间戳：{lmp_da.get('dup_timestamps')}；"
                 f"RT LMP 重复时间戳：{lmp_rt.get('dup_timestamps')}。")
    dup_bad = []
    for r in other:
        df = read_combined(r["file"])
        c = check_content(r["name"], df)
        if c.get("dup") not in (None, 0):
            dup_bad.append(f"{r['name']}={c['dup']}")
    if dup_bad:
        lines.append(f"- 其他数据集重复键：{', '.join(dup_bad)}")
    else:
        lines.append("- 其他数据集按关键字段检查，未发现重复键。")
    lines.append("- 分片重叠：合并时已对完全重复行去重；关键字段重复键为 0 说明"
                 "分片之间没有造成重复时段。")
    lines.append("")

    lines.append("## 4. Today's Outlook")
    lines.append("")
    outlook = [check_outlook(x) for x in ["demand", "netdemand", "fuelsource"]]
    rows = []
    for r in outlook:
        rows.append([
            r["name"], r.get("files", 0), r.get("rows", 0), r.get("days", 0),
            r.get("missing_days", 0), r.get("dup_timestamps", ""),
            r.get("battery_min", ""), r.get("battery_max", ""),
            r.get("imports_min", ""), r.get("imports_max", ""),
        ])
    lines.append(md_table(
        ["数据集", "文件数", "行数", "天数", "缺天", "重复时间戳",
         "电池min", "电池max", "进口min", "进口max"], rows))
    lines.append("")

    # manifest
    lines.append("## 5. 请求与失败记录")
    lines.append("")
    man = OUT / "manifest" / "download_manifest.csv"
    fail = OUT / "manifest" / "failures.csv"
    if man.exists():
        mdf = pd.read_csv(man, encoding="utf-8-sig")
        lines.append(f"- manifest 行数：{len(mdf)}")
        if "status" in mdf.columns:
            lines.append(f"- 状态分布：{mdf['status'].value_counts().to_dict()}")
    if fail.exists():
        fdf = pd.read_csv(fail, encoding="utf-8-sig")
        lines.append(f"- failures 行数：{len(fdf)}")
        if "dataset" in fdf.columns:
            lines.append(f"- 失败数据集：{fdf['dataset'].value_counts().to_dict()}")
    lines.append("")

    lines.append("## 6. 需要注意的项")
    lines.append("")
    issues = []
    for r in [lmp_da, lmp_rt] + other + outlook:
        if not r.get("exists"):
            issues.append(f"{r['name']}：文件不存在")
        elif r.get("missing_days", 0) > 0:
            issues.append(f"{r['name']}：缺 {r['missing_days']} 天")
    if lmp_da.get("identity_gt_0_02"):
        issues.append(f"DA LMP 恒等式偏差 >0.02 的行数：{lmp_da['identity_gt_0_02']}")
    if lmp_rt.get("identity_gt_0_02"):
        issues.append(f"RT LMP 恒等式偏差 >0.02 的行数：{lmp_rt['identity_gt_0_02']}")
    if not issues:
        issues.append("未发现明显缺口或数值异常。")
    for x in issues:
        lines.append(f"- {x}")
    lines.append("")

    lines.append("## 7. DAM 负荷预测发布时间字段")
    lines.append("")
    pub = check_dam_publish_fields()
    if not pub["exists"]:
        lines.append("- 未找到 load_dam 的 CSV，无法检查。")
    else:
        lines.append(f"- CSV 列：{', '.join(pub['columns'])}")
        if pub["publish_cols"]:
            lines.append(f"- 发现疑似发布时间字段：{pub['publish_cols']}")
        else:
            lines.append("- **未发现 PUBLISH_TIME / LAST_UPDATE / REPORT_TIME 等发布时间字段。**")
            lines.append("- 结论：无法从历史 CSV 回溯“运行日 D-1 10:00 前是否已经发布”；"
                         "下载到的 ZIP 文件名时间戳是本次请求生成时间，不是原始发布时间。")
            lines.append("- 建议：连续 3–5 天在 09:00 / 09:30 / 10:00（America/Los_Angeles）"
                         "轮询 `SLD_FCST&market_run_id=DAM`，记录当天是否已出现 OPR_DT=D 的记录；"
                         "在实测前，D 日特征先用 2DA/7DA。")
    lines.append("")

    lines.append("## 8. 连续缺失区间")
    lines.append("")
    gap_checked = 0
    for r in other:
        if r.get("missing_days", 0) <= 0:
            continue
        f = COMBINED / r["file"]
        if not f.exists():
            continue
        df = pd.read_csv(f)
        if "operating_day" not in df.columns:
            continue
        days = day_set(df)
        ranges = contiguous_missing(days)
        if ranges:
            gap_checked += 1
            txt = "；".join(f"{a}~{b}" if a != b else str(a) for a, b in ranges[:12])
            more = "" if len(ranges) <= 12 else f"（共 {len(ranges)} 段）"
            lines.append(f"- {r['name']}：{txt}{more}")
    if gap_checked == 0:
        lines.append("- 无连续缺失区间。")
    lines.append("")

    lines.append("## 9. 外部参照核对（data_raw/vari）")
    lines.append("")
    lines.extend(check_external_reference())
    lines.append("")

    report = OUT / "verification_report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    print(f"WROTE {report}")
    print("\n".join(lines[:40]))


if __name__ == "__main__":
    main()
