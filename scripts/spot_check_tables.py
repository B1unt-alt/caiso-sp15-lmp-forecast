#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""更新宽表 / 面板后，随机抽几个 (运行日, 小时) 回查 combined 原始数据。

规则（用户要求）：每次更新 `master_wide_hourly.csv.gz` 或
`面板回归-最终确定版本 (2)(2).csv` 后，必须跑这个脚本并全部 PASS。

用法：
  python scripts/spot_check_tables.py                          # 最近一天抽 6 行 + 全表随机 3 行
  python scripts/spot_check_tables.py --day 2026-11-22 --n 8   # 指定更新日
  python scripts/spot_check_tables.py --table panel --day 2026-11-22
  python scripts/spot_check_tables.py --table both --n 6 --random-n 4 --seed 7

退出码：0 = 全部通过；1 = 有任一 FAIL。
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COMB = ROOT / "data_raw" / "combined"
WIDE = COMB / "master_wide_hourly.csv.gz"
PANEL = ROOT / "data_raw" / "panel" / "面板回归-最终确定版本 (2)(2).csv"
LOG = ROOT / "data_raw" / "experiments" / "spot_check_log.csv"
LA = ZoneInfo("America/Los_Angeles")

TOL_ABS = 1e-6
TOL_REL = 1e-6


def close(a, b) -> bool:
    if pd.isna(a) and pd.isna(b):
        return True
    if pd.isna(a) or pd.isna(b):
        return False
    d = abs(float(a) - float(b))
    return d <= max(TOL_ABS, TOL_REL * abs(float(b)))


def pick(rows: list[tuple[str, int]], n: int, seed: int) -> list[tuple[str, int]]:
    if not rows:
        return []
    rng = random.Random(seed)
    return rng.sample(rows, min(n, len(rows)))


class Sources:
    """按需读取 combined，并只保留抽样涉及的日子。"""

    def __init__(self, days: set[str]):
        self.days = days

    def _read(self, name: str, usecols=None) -> pd.DataFrame:
        df = pd.read_csv(COMB / f"oasis_{name}.csv.gz", usecols=usecols, low_memory=False)
        return df[df["operating_day"].isin(self.days)]

    def da_lmp(self) -> pd.DataFrame:
        d = self._read("lmp_dam_sp15_wide", ["operating_day", "hour_ending", "LMP"])
        return d.groupby(["operating_day", "hour_ending"])["LMP"].first()

    def load(self, v: str) -> pd.Series:
        d = self._read(f"load_{v}", ["operating_day", "hour_ending", "TAC_AREA_NAME", "MW"])
        d = d[d["TAC_AREA_NAME"] == "CA ISO-TAC"]
        return d.groupby(["operating_day", "hour_ending"])["MW"].mean()

    def ren(self, v: str) -> pd.DataFrame:
        d = self._read(f"ren_{v}", ["operating_day", "hour_ending", "TRADING_HUB",
                                    "RENEWABLE_TYPE", "MW"])
        d = d[d["TRADING_HUB"] == "SP15"]
        return d.pivot_table(index=["operating_day", "hour_ending"], columns="RENEWABLE_TYPE",
                             values="MW", aggfunc="mean")

    def atc_mean(self) -> pd.Series:
        d = self._read("atc_dam", ["operating_day", "hour_ending", "MW"])
        return d.groupby(["operating_day", "hour_ending"])["MW"].mean()

    def outage_n(self) -> pd.Series:
        d = self._read("outage", ["operating_day", "hour_ending"])
        return d.groupby(["operating_day", "hour_ending"]).size()


def add(res: list, table: str, day: str, he: int, field: str, got, want, note="") -> None:
    res.append({"table": table, "day": day, "he": he, "field": field,
                "value_in_table": got, "value_from_source": want,
                "ok": close(got, want), "note": note})


def check_wide(rows: list[tuple[str, int]]) -> list[dict]:
    if not rows:
        return []
    wide = pd.read_csv(WIDE, encoding="utf-8-sig")
    days = {d for d, _ in rows}
    src = Sources(days)
    da = src.da_lmp()
    load = {v: src.load(v) for v in ["dam", "2da", "7da"]}
    ren = src.ren("dam")
    atc = src.atc_mean()
    outn = src.outage_n()

    res: list[dict] = []
    for d, he in rows:
        key = (d, he)
        w = wide[(wide["operating_day"] == d) & (wide["hour_ending"] == he)]
        if w.empty:
            add(res, "wide", d, he, "ROW_PRESENT", np.nan, 1.0, "宽表缺这一行")
            continue
        w = w.iloc[0]

        add(res, "wide", d, he, "da_lmp", w["da_lmp"], da.get(key, np.nan))
        for v, col in [("dam", "load_dam_mw"), ("2da", "load_2da_mw"), ("7da", "load_7da_mw")]:
            add(res, "wide", d, he, col, w[col], load[v].get(key, np.nan))
        solar = ren["Solar"].get(key, np.nan) if "Solar" in ren else np.nan
        wind = ren["Wind"].get(key, np.nan) if "Wind" in ren else np.nan
        add(res, "wide", d, he, "solar_dam_mw", w["solar_dam_mw"], solar)
        add(res, "wide", d, he, "wind_dam_mw", w["wind_dam_mw"], wind)
        add(res, "wide", d, he, "ren_dam_mw", w["ren_dam_mw"],
             (solar + wind) if not (pd.isna(solar) or pd.isna(wind)) else np.nan)
        add(res, "wide", d, he, "atc_mean_mw", w["atc_mean_mw"], atc.get(key, np.nan))
        # 无检修记录时宽表是 NaN，语义等于 0
        got_out = 0.0 if pd.isna(w["outage_n"]) else float(w["outage_n"])
        add(res, "wide", d, he, "outage_n", got_out, float(outn.get(key, 0)))

        # 恒等式
        ld, rd = w["load_dam_mw"], w["ren_dam_mw"]
        add(res, "wide", d, he, "residual_load_dam_mw", w["residual_load_dam_mw"],
             ld - rd if not (pd.isna(ld) or pd.isna(rd)) else np.nan, "恒等式")
        l2, r2 = w["load_2da_mw"], w["ren_dam_mw"]
        add(res, "wide", d, he, "residual_load_2da_mw", w["residual_load_2da_mw"],
             l2 - r2 if not (pd.isna(l2) or pd.isna(r2)) else np.nan, "恒等式")

        # feature-only 标记必须与 DA LMP 是否为空一致
        want_fo = 1.0 if pd.isna(w["da_lmp"]) else 0.0
        add(res, "wide", d, he, "is_feature_only", float(w["is_feature_only"]), want_fo, "标记一致性")
    return res


def check_panel(rows: list[tuple[str, int]]) -> list[dict]:
    if not rows:
        return []
    p = pd.read_csv(PANEL, encoding="utf-8-sig")
    t = pd.to_datetime(p["interval_start_local"], utc=True).dt.tz_convert(LA)
    p["operating_day"] = t.dt.strftime("%Y-%m-%d")
    days = {d for d, _ in rows}
    src = Sources(days)
    da = src.da_lmp()
    l2, l7 = src.load("2da"), src.load("7da")
    ren = src.ren("dam")

    res: list[dict] = []
    for d, he in rows:
        key = (d, he)
        r = p[(p["operating_day"] == d) & (p["hour_ending"] == he)]
        if r.empty:
            add(res, "panel", d, he, "ROW_PRESENT", np.nan, 1.0, "面板缺这一行")
            continue
        r = r.iloc[0]
        row_dt = pd.to_datetime(r["interval_start_local"], utc=True).tz_convert(LA)

        add(res, "panel", d, he, "load_2da_mw", r["load_2da_mw"], l2.get(key, np.nan))
        add(res, "panel", d, he, "load_7da_mw", r["load_7da_mw"], l7.get(key, np.nan))
        solar = ren["Solar"].get(key, np.nan) if "Solar" in ren else np.nan
        wind = ren["Wind"].get(key, np.nan) if "Wind" in ren else np.nan
        add(res, "panel", d, he, "solar_dam_mw", r["solar_dam_mw"], solar)
        add(res, "panel", d, he, "wind_dam_mw", r["wind_dam_mw"], wind)
        add(res, "panel", d, he, "renewable_dam_mw", r["renewable_dam_mw"],
             (solar + wind) if not (pd.isna(solar) or pd.isna(wind)) else np.nan, "恒等式")
        add(res, "panel", d, he, "residual_load_2da_mw", r["residual_load_2da_mw"],
             r["load_2da_mw"] - r["renewable_dam_mw"], "恒等式")
        if pd.notna(r["lmp_dam_usd_mwh"]):
            add(res, "panel", d, he, "lmp_dam_usd_mwh", r["lmp_dam_usd_mwh"], da.get(key, np.nan))
        else:
            add(res, "panel", d, he, "lmp_dam_usd_mwh_blank_vs_source",
                 np.nan, np.nan, "面板留空（预期）")

        # 日历
        add(res, "panel", d, he, "month", r["month"], row_dt.month)
        add(res, "panel", d, he, "day", r["day"], row_dt.day)
        add(res, "panel", d, he, "weekday", r["weekday"], row_dt.weekday())
        add(res, "panel", d, he, "is_weekend", r["is_weekend"], 1 if row_dt.weekday() >= 5 else 0)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", choices=["wide", "panel", "both"], default="both")
    ap.add_argument("--day", default=None, help="指定更新日（逗号分隔）；默认用宽表最后一天")
    ap.add_argument("--n", type=int, default=6, help="更新日抽样行数")
    ap.add_argument("--random-n", type=int, default=3, help="全表随机抽样行数")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    seed = args.seed if args.seed is not None else random.randrange(1, 10**6)
    print(f"seed={seed}")

    wide_all = pd.read_csv(WIDE, usecols=["operating_day", "hour_ending", "is_feature_only"])
    wide_rows = list(zip(wide_all["operating_day"], wide_all["hour_ending"].astype(int)))

    panel_all = pd.read_csv(PANEL, usecols=["interval_start_local", "hour_ending"])
    pt = pd.to_datetime(panel_all["interval_start_local"], utc=True).dt.tz_convert(LA)
    panel_rows = list(zip(pt.dt.strftime("%Y-%m-%d"), panel_all["hour_ending"].astype(int)))

    if args.table == "wide":
        pool = wide_rows
    elif args.table == "panel":
        pool = panel_rows
    else:
        panel_set = set(panel_rows)
        pool = [r for r in wide_rows if r in panel_set]

    if args.day:
        focus_days = [d.strip() for d in args.day.split(",") if d.strip()]
    else:
        focus_days = [max(d for d, _ in pool)]
    focus_set = set(focus_days)
    focus_rows = [r for r in pool if r[0] in focus_set]
    if not focus_rows:
        print(f"WARN 抽样池里没有 {focus_days} 的行，退回全池随机")

    sample = pick(focus_rows, args.n, seed) + pick(pool, args.random_n, seed + 1)
    sample = list(dict.fromkeys(sample))  # 去重保序
    print(f"table={args.table} focus_days={focus_days} pool={len(pool)} sampled_rows={len(sample)}")
    for d, h in sample:
        print(f"  {d} HE{h}")

    results: list[dict] = []
    if args.table in ("wide", "both"):
        results += check_wide(sample)
    if args.table in ("panel", "both"):
        results += check_panel(sample)

    df = pd.DataFrame(results)
    fails = df[~df["ok"]]
    print(f"\nchecks={len(df)} pass={int(df['ok'].sum())} fail={len(fails)}")
    if len(fails):
        print(fails.to_string(index=False))
    else:
        print("ALL PASS")
        print(df.head(12).to_string(index=False))

    LOG.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out["checked_at"] = pd.Timestamp.now(tz="Asia/Shanghai").isoformat(timespec="seconds")
    out["seed"] = seed
    out.to_csv(LOG, mode="a", header=not LOG.exists(), index=False, encoding="utf-8-sig")
    print(f"log -> {LOG}")
    return 0 if len(fails) == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
