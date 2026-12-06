#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 combined/ 下所有数据集聚合成一张逐小时宽表。

主键：operating_day × hour_ending（DA LMP 的行）
聚合口径见 master_wide_README.md。

两种用法：
  整表重建（默认）：python scripts/build_master_wide.py
      默认 END = 今天 PT + 1，自动带上下一运行日的 feature-only 行。
  按天修补：python scripts/build_master_wide.py --patch-day 2026-11-22
      只重算该运行日并替换宽表里这一天，其余历史行原样保留。
      feature-only 日会跳过 RT/actual/HASP/RTPD/RTD/Outlook 等当天不可能有的数据源，
      因此比整表重建快得多；结果与整表重建逐值一致。
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COMB = ROOT / "data_raw" / "combined"
OUT = COMB / "master_wide_hourly.csv.gz"
README = COMB / "master_wide_README.md"
LA = ZoneInfo("America/Los_Angeles")
START = "2024-01-01"

KEYS = ["operating_day", "hour_ending", "interval_start_local", "month", "dom",
        "weekday", "is_weekend", "is_holiday", "is_feature_only"]
DA_COLS = ["da_lmp", "da_energy", "da_congestion", "da_loss", "da_ghg", "da_rt_spread"]

# feature-only 日（DA LMP 未出清）当天不可能存在的数据源
HEAVY_LOADS = ["rtm", "actual"]
HEAVY_RENS = ["hasp", "rtpd", "rtd", "actual"]
HEAVY_OUTLOOK = True


def _f(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    return df[(df["operating_day"] >= start) & (df["operating_day"] <= end)].copy()


def build(start: str, end: str, include_feature_only: bool = True,
          skip_heavy: bool = False) -> tuple[pd.DataFrame, dict]:
    """按 [start, end] 聚合宽表；返回 (wide, meta)。"""
    # 1) 基准：DA LMP wide
    base_all = pd.read_csv(COMB / "oasis_lmp_dam_sp15_wide.csv.gz")
    last_da = base_all["operating_day"].max()  # 未过滤，用于判断哪些天需要 feature-only
    base = _f(base_all, start, end)[["operating_day", "hour_ending", "interval_start_local",
                                     "LMP", "LMP_ENERGY", "LMP_CONGESTION", "LMP_LOSS", "LMP_GHG"]]
    base = base.rename(columns={"LMP": "da_lmp", "LMP_ENERGY": "da_energy",
                                "LMP_CONGESTION": "da_congestion", "LMP_LOSS": "da_loss",
                                "LMP_GHG": "da_ghg"})
    base["day"] = pd.to_datetime(base["operating_day"])
    base["month"] = base["day"].dt.month
    base["dom"] = base["day"].dt.day
    base["weekday"] = base["day"].dt.weekday
    base["is_weekend"] = (base["weekday"] >= 5).astype(int)
    base["is_feature_only"] = 0
    base = base.drop(columns=["day"])
    print("base", base.shape)

    # 2) RT LMP 5min -> hourly（feature-only 日跳过）
    if skip_heavy:
        rt = pd.DataFrame(columns=["operating_day", "hour_ending", "rt_lmp_mean", "rt_lmp_min",
                                   "rt_lmp_max", "rt_lmp_std", "rt_energy_mean",
                                   "rt_congestion_mean", "rt_loss_mean", "rt_n"])
    else:
        rt = pd.read_csv(COMB / "oasis_lmp_rtm_sp15_wide.csv.gz",
                         usecols=["operating_day", "hour_ending", "LMP", "LMP_ENERGY",
                                  "LMP_CONGESTION", "LMP_LOSS"])
        rt = _f(rt, start, end)
        rt = rt.groupby(["operating_day", "hour_ending"]).agg(
            rt_lmp_mean=("LMP", "mean"), rt_lmp_min=("LMP", "min"), rt_lmp_max=("LMP", "max"),
            rt_lmp_std=("LMP", "std"), rt_energy_mean=("LMP_ENERGY", "mean"),
            rt_congestion_mean=("LMP_CONGESTION", "mean"), rt_loss_mean=("LMP_LOSS", "mean"),
            rt_n=("LMP", "size")).reset_index()

    # 3) load 5 vintages, CA ISO-TAC
    loads = {}
    feat_src = None
    for v in ["dam", "2da", "7da", "rtm", "actual"]:
        if skip_heavy and v in HEAVY_LOADS:
            continue
        d = pd.read_csv(COMB / f"oasis_load_{v}.csv.gz",
                        usecols=["operating_day", "hour_ending", "interval_start_local",
                                 "TAC_AREA_NAME", "MW"])
        d = _f(d, start, end)
        d = d[d["TAC_AREA_NAME"] == "CA ISO-TAC"]
        if v == "2da":
            feat_src = d[["operating_day", "hour_ending", "interval_start_local"]].drop_duplicates()
        loads[f"load_{v}_mw"] = d.groupby(["operating_day", "hour_ending"])["MW"].mean().rename(f"load_{v}_mw")

    # 3b) 追加下一运行日的 feature-only 行（DA LMP 未出清时）
    if include_feature_only and feat_src is not None and len(feat_src):
        fo = feat_src[feat_src["operating_day"] > last_da].copy()
        fo = fo.drop_duplicates(["operating_day", "hour_ending"])
        known = set(zip(base["operating_day"], base["hour_ending"]))
        fo = fo[[(d, h) not in known for d, h in zip(fo["operating_day"], fo["hour_ending"])]]
        if len(fo):
            t = pd.to_datetime(fo["interval_start_local"], utc=True).dt.tz_convert(LA)
            fo["month"] = t.dt.month
            fo["dom"] = t.dt.day
            fo["weekday"] = t.dt.weekday
            fo["is_weekend"] = (fo["weekday"] >= 5).astype(int)
            for c in ["da_lmp", "da_energy", "da_congestion", "da_loss", "da_ghg"]:
                fo[c] = np.nan
            fo["is_feature_only"] = 1
            base = pd.concat([base, fo[base.columns]], ignore_index=True)
            print("feature-only rows", len(fo), "days", sorted(fo["operating_day"].unique()))
        base["_utc"] = pd.to_datetime(base["interval_start_local"], utc=True)
        base = base.sort_values("_utc").drop(columns="_utc").reset_index(drop=True)

    # 4) renewables 5 vintages, SP15
    rens = {}
    for v in ["dam", "hasp", "rtpd", "rtd", "actual"]:
        if skip_heavy and v in HEAVY_RENS:
            continue
        d = pd.read_csv(COMB / f"oasis_ren_{v}.csv.gz",
                        usecols=["operating_day", "hour_ending", "TRADING_HUB", "RENEWABLE_TYPE", "MW"])
        d = _f(d, start, end)
        d = d[d["TRADING_HUB"] == "SP15"]
        p = d.pivot_table(index=["operating_day", "hour_ending"], columns="RENEWABLE_TYPE",
                          values="MW", aggfunc="mean")
        solar = p["Solar"] if "Solar" in p.columns else pd.Series(dtype=float)
        wind = p["Wind"] if "Wind" in p.columns else pd.Series(dtype=float)
        rens[f"solar_{v}_mw"] = solar.rename(f"solar_{v}_mw")
        rens[f"wind_{v}_mw"] = wind.rename(f"wind_{v}_mw")
        rens[f"ren_{v}_mw"] = (solar + wind).rename(f"ren_{v}_mw")

    # 5) ATC
    atc = pd.read_csv(COMB / "oasis_atc_dam.csv.gz",
                      usecols=["operating_day", "hour_ending", "TI_ID", "MW"])
    atc = _f(atc, start, end)
    atc_sum = atc.groupby(["operating_day", "hour_ending"])["MW"].agg(
        atc_mean_mw="mean", atc_min_mw="min", atc_max_mw="max", atc_n="count")
    key_paths = ["CISO_NET_IMPORT_ITC", "CISO_NET_EXPORT_ITC", "ELDORADO_ITC",
                 "PALOVRDE_ITC", "IID-SCE_ITC", "IID-SDGE_ITC", "SYLMAR-AC_ITC"]
    atc_key = atc[atc["TI_ID"].isin(key_paths)].pivot_table(
        index=["operating_day", "hour_ending"], columns="TI_ID", values="MW", aggfunc="mean")
    atc_key.columns = ["atc_" + c.replace("-", "_") for c in atc_key.columns]

    # 6) outage（重叠记录只做计数/求和，谨慎使用）
    out = pd.read_csv(COMB / "oasis_outage.csv.gz",
                      usecols=["operating_day", "hour_ending", "CURTAILED_OTC_MW"])
    out = _f(out, start, end)
    out = out.groupby(["operating_day", "hour_ending"]).agg(
        outage_n=("CURTAILED_OTC_MW", "size"),
        outage_curtailed_mw=("CURTAILED_OTC_MW", "sum"))

    # 7) AS：AS_CAISO，需求取 Maximum，价格取清算价，结果取 AS_MW
    req = pd.read_csv(COMB / "oasis_as_req.csv.gz",
                      usecols=["operating_day", "hour_ending", "ANC_REGION", "ANC_TYPE", "LABEL", "MW"])
    req = _f(req, start, end)
    req = req[(req["ANC_REGION"] == "AS_CAISO") & req["LABEL"].str.contains("Maximum", na=False)]
    req = req.pivot_table(index=["operating_day", "hour_ending"], columns="ANC_TYPE",
                          values="MW", aggfunc="first")
    req.columns = ["as_req_" + c + "_mw" for c in req.columns]

    price = pd.read_csv(COMB / "oasis_as_price.csv.gz",
                        usecols=["operating_day", "hour_ending", "ANC_REGION", "ANC_TYPE", "MW"])
    price = _f(price, start, end)
    price = price[price["ANC_REGION"] == "AS_CAISO"]
    price = price.pivot_table(index=["operating_day", "hour_ending"], columns="ANC_TYPE",
                              values="MW", aggfunc="mean")
    price.columns = ["as_price_" + c + "_usd" for c in price.columns]

    res = pd.read_csv(COMB / "oasis_as_results.csv.gz",
                      usecols=["operating_day", "hour_ending", "ANC_REGION", "ANC_TYPE",
                               "RESULT_TYPE", "MW"])
    res = _f(res, start, end)
    res = res[(res["ANC_REGION"] == "AS_CAISO") & (res["RESULT_TYPE"] == "AS_MW")]
    res = res.pivot_table(index=["operating_day", "hour_ending"], columns="ANC_TYPE",
                          values="MW", aggfunc="mean")
    res.columns = ["as_procured_" + c + "_mw" for c in res.columns]

    # 8) SLRS：Caiso_Totals / ALL
    sl = pd.read_csv(COMB / "oasis_slrs_dam.csv.gz",
                     usecols=["operating_day", "hour_ending", "TAC_ZONE_NAME",
                              "SLRS_TYPE", "SCHEDULE", "MW"])
    sl = _f(sl, start, end)
    sl = sl[(sl["TAC_ZONE_NAME"] == "Caiso_Totals") & (sl["SLRS_TYPE"] == "ALL")]
    sl = sl.pivot_table(index=["operating_day", "hour_ending"], columns="SCHEDULE",
                        values="MW", aggfunc="mean")
    sl.columns = ["slrs_" + str(c).lower() + "_mw" for c in sl.columns]

    # 9) Outlook 5min -> hourly（feature-only 日跳过）
    outlook = {}
    if not (skip_heavy and HEAVY_OUTLOOK):
        for report, cols in {
            "demand": ["Day ahead forecast", "Hour ahead forecast", "Current demand", "Demand response"],
            "netdemand": ["Hour ahead forecast", "Current demand", "Net demand",
                          "Net demand forecast", "Demand response"],
            "fuelsource": ["Solar", "Wind", "Geothermal", "Biomass", "Biogas", "Small hydro",
                           "Coal", "Nuclear", "Natural Gas", "Large Hydro", "Batteries", "Imports", "Other"],
        }.items():
            d = pd.read_csv(COMB / f"todays_outlook_{report}.csv.gz")
            ts = pd.to_datetime(d["timestamp_local"], errors="coerce")
            d["day"] = ts.dt.date.astype(str)
            d["he"] = ts.dt.hour + 1
            d = d[(d["day"] >= start) & (d["day"] <= end)]
            for c in cols:
                if c in d.columns:
                    outlook[f"outlook_{report}_{c.lower().replace(' ', '_')}"] = (
                        d.groupby(["day", "he"])[c].mean())
    for k, s in outlook.items():
        s.index.names = ["operating_day", "hour_ending"]
        outlook[k] = s.rename(k)

    # 10) merge（单日过滤后某些源可能为空，跳过空对象避免 join 报错）
    def _join(left, right):
        if right is None or getattr(right, "empty", True):
            return left
        return left.join(right, how="left")

    wide = base.set_index(["operating_day", "hour_ending"])
    for s in [*loads.values(), *rens.values(), *outlook.values()]:
        wide = _join(wide, s)
    if len(rt):
        wide = _join(wide, rt.set_index(["operating_day", "hour_ending"]))
    wide = _join(wide, atc_sum)
    wide = _join(wide, atc_key)
    wide = _join(wide, out)
    wide = _join(wide, req)
    wide = _join(wide, price)
    wide = _join(wide, res)
    wide = _join(wide, sl)
    if "rt_lmp_mean" not in wide.columns:  # feature-only 日跳过了 RT
        wide["rt_lmp_mean"] = np.nan
    wide["da_rt_spread"] = wide["da_lmp"] - wide["rt_lmp_mean"]
    # 残余负荷：截止前可得的两种口径（load_dam 约 D-1 09:00，load_2da 更早）
    for c in ["load_dam_mw", "load_2da_mw", "ren_dam_mw"]:
        if c not in wide.columns:
            wide[c] = np.nan
    wide["residual_load_dam_mw"] = wide["load_dam_mw"] - wide["ren_dam_mw"]
    wide["residual_load_2da_mw"] = wide["load_2da_mw"] - wide["ren_dam_mw"]
    wide = wide.reset_index()

    # 11) is_holiday：旧全量面板覆盖 2024~11-21，生产面板补 11-22
    hol_frames = []
    for path in [
        ROOT / "data_raw" / "panel" / "面板回归-最终确定版本.fixed_2026-11-20.csv",
        ROOT / "data_raw" / "panel" / "面板回归-最终确定版本 (2)(2).csv",
    ]:
        if not path.exists():
            continue
        p = pd.read_csv(path, usecols=["interval_start_local", "hour_ending", "is_holiday"])
        p["operating_day"] = (pd.to_datetime(p["interval_start_local"], utc=True)
                              .dt.tz_convert("America/Los_Angeles").dt.strftime("%Y-%m-%d"))
        hol_frames.append(p[["operating_day", "hour_ending", "is_holiday"]])
    if hol_frames:
        hol = pd.concat(hol_frames).drop_duplicates(["operating_day", "hour_ending"], keep="last")
        wide = wide.merge(hol, on=["operating_day", "hour_ending"], how="left")
        wide["is_holiday"] = wide["is_holiday"].fillna(0).astype(int)
    else:
        wide["is_holiday"] = 0

    # order: keys, DA, calendar, load, ren, RT, ATC, outage, AS, SLRS, outlook
    ordered = KEYS + DA_COLS + [c for c in wide.columns if c not in KEYS + DA_COLS]
    wide = wide[ordered]
    return wide, {"last_da": last_da, "skipped_heavy": skip_heavy}


def sort_wide(wide: pd.DataFrame) -> pd.DataFrame:
    if "interval_start_local" not in wide.columns:
        return wide
    out = wide.copy()
    out["_utc"] = pd.to_datetime(out["interval_start_local"], utc=True)
    out = out.sort_values("_utc", kind="mergesort").drop(columns="_utc")
    return out.reset_index(drop=True)


def write_outputs(wide: pd.DataFrame) -> None:
    wide = sort_wide(wide)
    wide.to_csv(OUT, index=False, encoding="utf-8-sig", compression="gzip")
    print("wide", wide.shape, "range", wide.operating_day.min(), wide.operating_day.max())
    print("columns:", len(wide.columns))

    feat = wide[wide["is_feature_only"] == 1]
    if len(feat):
        feat_day = str(feat["operating_day"].max()).replace("-", "")
        feat_path = COMB / f"master_wide_features_{feat_day}.csv"
        feat.to_csv(feat_path, index=False, encoding="utf-8-sig")
        print("feature-only file", feat_path, feat.shape)

    groups = {
        "keys/calendar": KEYS,
        "DA LMP + components": DA_COLS,
        "load": [c for c in wide.columns if c.startswith(("load_", "residual_"))],
        "renewables": [c for c in wide.columns if c.startswith(("solar_", "wind_", "ren_"))],
        "RT LMP": [c for c in wide.columns if c.startswith("rt_")],
        "ATC": [c for c in wide.columns if c.startswith("atc_")],
        "outage": [c for c in wide.columns if c.startswith("outage_")],
        "AS": [c for c in wide.columns if c.startswith("as_")],
        "SLRS": [c for c in wide.columns if c.startswith("slrs_")],
        "Outlook": [c for c in wide.columns if c.startswith("outlook_")],
    }
    lines = ["# 全数据逐小时宽表 master_wide_hourly.csv.gz\n",
             f"- 行数 {len(wide)}，日期 {wide.operating_day.min()} ~ {wide.operating_day.max()}",
             "- 主键 `operating_day + hour_ending`；一行 = 运行日 × 小时",
             "- 列分组与聚合口径：\n"]
    for g, cols in groups.items():
        lines.append(f"## {g}（{len(cols)} 列）\n")
        lines.append(", ".join(f"`{c}`" for c in cols) + "\n")
    lines += [
        "## feature-only 行\n",
        "- `is_feature_only=1`：加州 13:00 前，下一运行日 DA LMP 尚未出清；这些行只有 load_2da/7da、ren_dam 等已发布特征，`da_lmp`/RT/actual 为空。",
        "- DA LMP 标签分析先筛 `is_feature_only == 0`；预测下一日时用 `is_feature_only == 1` 的行。",
        "",
        "## 聚合口径\n",
        "- `rt_*`：5 分钟 RT LMP 按小时取 mean/min/max/std；`da_rt_spread = da_lmp − rt_lmp_mean`。",
        "- `load_*`：各 vintage 的 `CA ISO-TAC` 合计，按小时取均值；rtm/actual 为 5 分钟聚合。",
        "- `residual_load_dam_mw = load_dam_mw − ren_dam_mw`；`residual_load_2da_mw = load_2da_mw − ren_dam_mw`。两种口径都可在截止前得到（load_dam 约 D-1 09:00 PT）；负值是真实现象，不要截断。",
        "- `solar_*/wind_*/ren_*`：各 vintage 的 SP15 Solar/Wind，按小时取均值。",
        "- `atc_*`：各 `TI_ID` 的 ATC；`atc_mean/min/max/n` 为全部路径汇总；关键路径单列。",
        "- `outage_*`：`n` 为记录数、`curtailed_mw` 为原始 `CURTAILED_OTC_MW` 求和；记录可能重叠，仅作代理。",
        "- `as_*`：`AS_CAISO`；需求取 `LABEL` 含 `Maximum`，价格取清算价，结果取 `RESULT_TYPE=AS_MW`。",
        "- `slrs_*`：`TAC_ZONE_NAME=Caiso_Totals`、`SLRS_TYPE=ALL`，按 `SCHEDULE` 的 MW。",
        "- `outlook_*`：Today's Outlook 5 分钟按小时取均值；`timestamp_local` 无时区，回拨日重复 01:00 会合并。",
        "- `is_holiday` 来自最终面板；缺失填 0。",
        "",
        "## 更新方式\n",
        "- 整表重建：`python scripts/build_master_wide.py`（幂等，会连同历史修订一起刷新）。",
        "- 按天修补：`python scripts/build_master_wide.py --patch-day YYYY-MM-DD`（只替换该日，feature-only 日自动跳过 RT/actual/outlook，结果与整表重建一致）。",
    ]
    README.write_text("\n".join(lines), encoding="utf-8")
    print("saved", OUT, README)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--end-day", default=None,
                    help="数据截止日；默认今天 PT + 1 天（13:00 前带下一运行日特征）")
    ap.add_argument("--start-day", default=START, help="起始日（默认 2024-01-01）")
    ap.add_argument("--no-feature-only", action="store_true",
                    help="不追加下一运行日的 feature-only 行")
    ap.add_argument("--patch-day", default=None,
                    help="只重算并替换该运行日，保留其余历史行")
    args = ap.parse_args()

    if args.patch_day:
        day = args.patch_day
        if not OUT.exists():
            raise SystemExit(f"{OUT} 不存在，先跑整表重建")
        old = pd.read_csv(OUT, encoding="utf-8-sig")
        has_da = pd.read_csv(COMB / "oasis_lmp_dam_sp15_wide.csv.gz",
                             usecols=["operating_day"])["operating_day"].eq(day).any()
        print(f"PATCH {day} has_da={has_da} old_rows={len(old)}")
        day_rows, _ = build(day, day, include_feature_only=True, skip_heavy=not has_da)
        day_rows = day_rows.reindex(columns=old.columns)
        kept = old[old["operating_day"] != day]
        wide = pd.concat([kept, day_rows], ignore_index=True)
        write_outputs(wide)
        print(f"patched {day}: {len(day_rows)} rows replaced, total {len(wide)}")
        return

    end = args.end_day or (datetime.now(LA).date() + timedelta(days=1)).isoformat()
    print("END", end, "feature_only", not args.no_feature_only)
    wide, _ = build(args.start_day, end, include_feature_only=not args.no_feature_only)
    write_outputs(wide)


if __name__ == "__main__":
    main()
