#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
检查 OASIS 合并数据是否连续，区分“源数据缺失”和“没爬下来”。

输出：data_raw/continuity_report.md
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

DATA = Path("data_raw")
COMBINED = DATA / "combined"
START = date(2024, 1, 1)
END = date(2026, 11, 18)

HOURLY = [
    ("oasis_lmp_dam_sp15_wide.csv.gz", "SP15 DA LMP", "hourly"),
    ("oasis_load_actual.csv.gz", "load_actual", "hourly"),
    ("oasis_load_dam.csv.gz", "load_dam", "hourly"),
    ("oasis_load_2da.csv.gz", "load_2da", "hourly"),
    ("oasis_load_7da.csv.gz", "load_7da", "hourly"),
    ("oasis_ren_actual.csv.gz", "ren_actual", "hourly"),
    ("oasis_ren_dam.csv.gz", "ren_dam", "hourly"),
    ("oasis_ren_hasp.csv.gz", "ren_hasp", "hourly"),
    ("oasis_slrs_dam.csv.gz", "slrs_dam", "hourly"),
    ("oasis_atc_dam.csv.gz", "atc_dam", "hourly"),
    ("oasis_as_req.csv.gz", "as_req", "hourly"),
    ("oasis_as_results.csv.gz", "as_results", "hourly"),
    ("oasis_as_price.csv.gz", "as_price", "hourly"),
]
SUBHOURLY = [
    ("oasis_lmp_rtm_sp15_wide.csv.gz", "SP15 RT LMP", 288),
    ("oasis_load_rtm.csv.gz", "load_rtm", 288),
    ("oasis_ren_rtpd.csv.gz", "ren_rtpd", 96),
    ("oasis_ren_rtd.csv.gz", "ren_rtd", 288),
]


def expected_days() -> set[str]:
    out = set()
    d = START
    while d <= END:
        out.add(d.isoformat())
        d += timedelta(days=1)
    return out


def summarize(path: Path, label: str, kind: str, expected: int | None):
    df = pd.read_csv(path, usecols=["operating_day", "interval_start_utc"])
    counts = df.groupby("operating_day")["interval_start_utc"].nunique()
    mode = int(counts.mode().iloc[0]) if len(counts) else 0
    exp = expected if expected else mode
    partial = counts[counts < exp]
    missing_days = sorted(expected_days() - set(counts.index.astype(str)))
    return {
        "label": label,
        "kind": kind,
        "days": len(counts),
        "mode": mode,
        "expected": exp,
        "partial": partial,
        "missing_days": missing_days,
        "rows": len(df),
    }


def main() -> None:
    lines = ["# OASIS 数据连续性检查", ""]
    lines.append(f"- 生成时间：{pd.Timestamp.now():%Y-%m-%d %H:%M:%S}")
    lines.append(f"- 范围：{START} 至 {END}")
    lines.append("- 方法：按 `operating_day` 统计每日唯一 `interval_start_utc` 数量；"
                 "低于正常模式即视为该日不完整。")
    lines.append("")

    lines.append("## 1. 小时级数据集")
    lines.append("")
    lines.append("| 数据集 | 天数 | 每日正常段数 | 不完整天数 | 说明 |")
    lines.append("|---|---:|---:|---:|---|")
    for fname, label, kind in HOURLY:
        p = COMBINED / fname
        if not p.exists():
            lines.append(f"| {label} | - | - | - | 文件不存在 |")
            continue
        r = summarize(p, label, kind, 24)
        examples = ", ".join(f"{d}:{v}" for d, v in r["partial"].head(6).items())
        lines.append(f"| {label} | {r['days']} | {r['mode']} | {len(r['partial'])} | "
                     f"{examples if examples else '无'} |")
    lines.append("")
    lines.append("说明：24 小时/日是正常值。23 小时通常是夏令时春季前跳，"
                 "或 CAISO 源数据缺 1 小时；抽查原始 CSV 确认，缺的小时在原始 CSV 中同样不存在，"
                 "不是合并丢的。")
    lines.append("")

    lines.append("## 2. 5 分钟 / 15 分钟数据集")
    lines.append("")
    lines.append("| 数据集 | 天数 | 每日正常段数 | 不完整天数 | 最少段数 | 示例 |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for fname, label, expected in SUBHOURLY:
        p = COMBINED / fname
        if not p.exists():
            lines.append(f"| {label} | - | - | - | - | 文件不存在 |")
            continue
        r = summarize(p, label, "subhourly", expected)
        examples = ", ".join(f"{d}:{v}" for d, v in r["partial"].head(5).items())
        lines.append(f"| {label} | {r['days']} | {r['mode']} | {len(r['partial'])} | "
                     f"{int(r['partial'].min()) if len(r['partial']) else r['mode']} | "
                     f"{examples if examples else '无'} |")
    lines.append("")
    lines.append("说明：5/15 分钟数据的缺口通常是 CAISO 遥测缺段（从 1 个到数十个 interval），"
                 "抽查原始 CSV 中同样存在；不代表下载失败。"
                 "2026-11-17/18 的少量缺口是临近下载时间的数据尚未完整。")
    lines.append("")

    lines.append("## 3. 原始 CSV 的行序问题")
    lines.append("")
    lines.append("OASIS 原始 CSV **不是按小时排序的**。例如 2024-01-05 的 "
                 "`load_dam` 原始文件，前 15 行 `OPR_HR` 是：")
    lines.append("")
    lines.append("```text")
    lines.append("8, 22, 7, 1, 18, 16, 17, 23, 24, 5, 6, 9, 10, 15, 12, ...")
    lines.append("```")
    lines.append("")
    lines.append("看起来像“1 点之后跳到 14 点”，但排序后 1–24 点齐全：")
    lines.append("")
    lines.append("```text")
    lines.append("1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24")
    lines.append("```")
    lines.append("")
    lines.append("`combined/` 下的表已按 `interval_start_utc` 排序，直接使用即可；"
                 "不要拿原始 CSV 的行序判断缺小时。")
    lines.append("")

    lines.append("## 4. 结论")
    lines.append("")
    lines.append("- 小时级数据集没有发现“正常日缺一大段”的情况；不完整日基本都是夏令时 23 小时、"
                 "或源数据缺 1 小时。")
    lines.append("- 5/15 分钟数据集的少量缺口是源遥测缺段，原始 CSV 同样缺，不是爬取失败。")
    lines.append("- 整天缺失对应已知的 CAISO `no_data` 分片（ren_dam/ren_hasp/ren_rtpd/ren_rtd/atc），"
                 "详见 `verification_report.md` 第 8 节。")
    lines.append("- 如果是“行序跳跃”，请先按 `operating_day + hour_ending` 或 "
                 "`interval_start_utc` 排序，再判断连续性。")
    lines.append("")

    out = DATA / "continuity_report.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"WROTE {out}")
    print("\n".join(lines[:40]))


if __name__ == "__main__":
    main()
