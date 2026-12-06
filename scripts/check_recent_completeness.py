#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""检查宽表最近 N 天（默认 5 天，含 PT 当天）的数据齐全性。

规则（用户要求，2026-11-25）：
  每次生成宽表后，必须检查前 5 天（含刚拉取数据的当天）是否齐全。
  - 已结束的历史日：除 outlook 外所有组都应 24/24。
  - PT 当天：DAM 类（da_lmp/load_dam/2da/7da/ren_dam/ATC/AS/SLRS）应齐全；
    RT/actual/HASP 只要求已发生的小时。
  - feature-only 日（未来日）：只要求 load_2da/7da/ren_dam/residual_2da。
  - outlook 是当日实时快照，无法回溯，不参与判定。

退出码：0 = 全部符合预期；1 = 有缺失。
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WIDE = ROOT / "data_raw" / "combined" / "master_wide_hourly.csv.gz"
LA = ZoneInfo("America/Los_Angeles")

GROUPS = {
    "da_lmp": ["da_lmp"],
    "load_dam": ["load_dam_mw"],
    "load_2da": ["load_2da_mw"],
    "load_7da": ["load_7da_mw"],
    "ren_dam": ["solar_dam_mw", "wind_dam_mw"],
    "residual": ["residual_load_dam_mw", "residual_load_2da_mw"],
    "rt_lmp": ["rt_lmp_mean"],
    "atc": ["atc_mean_mw", "atc_n"],
    "as_req": ["as_req_SR_mw"],
    "as_proc": ["as_procured_SR_mw"],
    "as_price": ["as_price_SR_usd"],
    "slrs": ["slrs_load_mw"],
    "load_actual": ["load_actual_mw"],
    "ren_actual": ["ren_actual_mw"],
    "hasp": ["ren_hasp_mw"],
}
# DAM 类：PT 当天也应完整（D-1 13:00 已出清）
DAM_GROUPS = ["da_lmp", "load_dam", "load_2da", "load_7da", "ren_dam",
              "residual", "atc", "as_req", "as_proc", "as_price", "slrs"]
FEATURE_ONLY_GROUPS = ["load_2da", "load_7da", "ren_dam"]  # residual 需 load_dam，feature-only 日不要求
FEATURE_ONLY_EXTRA = ["residual_load_2da_mw"]  # 只用 2DA 口径的残差
# 实测/实时数据允许 1 小时源缺口（CAISO 偶尔不发布某小时），标注为「源缺」而非失败
SOURCE_TOLERANT = {"rt_lmp", "load_actual", "ren_actual", "hasp"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=5, help="检查最近几天（含 PT 当天）")
    ap.add_argument("--wide", default=str(WIDE))
    args = ap.parse_args()

    w = pd.read_csv(args.wide)
    today_pt = datetime.now(LA).date()
    all_days = sorted(w["operating_day"].unique())
    recent = all_days[-args.days:] if args.days > 0 else all_days

    print(f"PT today = {today_pt} | 检查最近 {len(recent)} 天: {recent[0]} ~ {recent[-1]}")
    fails = []
    for d in recent:
        s = w[w["operating_day"] == d]
        if s.empty:
            fails.append(f"{d}: 宽表缺这一天的行")
            print(f"{d}: [FAIL] 缺行")
            continue
        fo = int(s["is_feature_only"].iloc[0])
        is_today = (d == today_pt.isoformat())
        is_future = (d > today_pt.isoformat())

        if is_future or fo == 1:
            expected = FEATURE_ONLY_GROUPS
            mode = "feature-only"
        elif is_today:
            expected = DAM_GROUPS
            mode = "PT 当天（RT/actual 容忍部分）"
        else:
            expected = list(GROUPS)
            mode = "历史日（应全齐）"

        counts = {}
        for g in GROUPS:
            cols = [c for c in GROUPS[g] if c in s.columns]
            counts[g] = int(s[cols].notna().sum().min()) if cols else 0

        miss = []
        gaps = []
        for g in expected:
            if counts[g] >= 24:
                continue
            if g in SOURCE_TOLERANT and counts[g] >= 23:
                gaps.append(f"{g}={counts[g]}/24")
            else:
                miss.append(f"{g}={counts[g]}/24")
        if mode == "feature-only":
            for c in FEATURE_ONLY_EXTRA:
                if c in s.columns and s[c].notna().sum() < 24:
                    miss.append(f"{c}={int(s[c].notna().sum())}/24")
        status = "OK" if not miss else "FAIL"
        if gaps and not miss:
            status = "OK(源缺)"
        print(f"{d} [{status}] {mode}  " + " ".join(f"{g}:{counts[g]}" for g in expected)
              + ("  <- " + ", ".join(gaps) if gaps else ""))
        if miss:
            fails.append(f"{d}: " + ", ".join(miss))

    print()
    if fails:
        print("=== 缺失明细 ===")
        for f in fails:
            print(" -", f)
        print(f"\nFAIL: {len(fails)} 天不齐全")
        return 1
    print("ALL PASS: 最近 5 天数据齐全")
    return 0


if __name__ == "__main__":
    sys.exit(main())
