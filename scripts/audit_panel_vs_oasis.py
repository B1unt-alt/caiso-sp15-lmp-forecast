#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""面板数据审计：与 CAISO 合并表/OASIS 原始 CSV 核对，并检查外生/比赛合规。

输出：
  outputs/catboost_rolling/data_audit_full.csv        全量面板 vs 合并表
  outputs/catboost_rolling/data_audit_sample.csv      随机/边界日 vs 原始 OASIS
  outputs/catboost_rolling/DATA_AUDIT_2026-11-19.md   审计报告
"""
from __future__ import annotations

import re
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data_raw" / "panel" / "panel_exogenous_da_2024_2026_processed.csv"
PRE_WEATHER = ROOT / "data_raw" / "panel" / "panel_exogenous_da_2024_2026_processed.pre_weather.csv"
COMB = ROOT / "data_raw" / "combined"
OASIS = ROOT / "data_raw" / "oasis"
OUT = ROOT / "outputs" / "catboost_rolling"
TARGET = "lmp_dam_usd_mwh"
VARS = {
    "lmp": ("lmp_dam_usd_mwh", "LMP"),
    "load_2da": ("load_2da_mw", "load_2da"),
    "load_7da": ("load_7da_mw", "load_7da"),
    "solar": ("solar_dam_mw", "Solar"),
    "wind": ("wind_dam_mw", "Wind"),
}


def load_panel() -> pd.DataFrame:
    p = pd.read_csv(PANEL)
    t = pd.to_datetime(p["interval_start_local"], utc=True)
    p["operating_day"] = t.dt.tz_convert("America/Los_Angeles").dt.date
    p["utc"] = t
    return p


def combined_frame() -> pd.DataFrame:
    lmp = pd.read_csv(COMB / "oasis_lmp_dam_sp15_wide.csv.gz",
                      usecols=["operating_day", "hour_ending", "LMP"])
    lmp["operating_day"] = pd.to_datetime(lmp["operating_day"]).dt.date

    def load(kind):
        d = pd.read_csv(COMB / f"oasis_load_{kind}.csv.gz",
                        usecols=["operating_day", "hour_ending", "TAC_AREA_NAME", "MW"])
        d = d[d["TAC_AREA_NAME"] == "CA ISO-TAC"].copy()
        d["operating_day"] = pd.to_datetime(d["operating_day"]).dt.date
        return d[["operating_day", "hour_ending", "MW"]].rename(columns={"MW": f"load_{kind}"})

    ren = pd.read_csv(COMB / "oasis_ren_dam.csv.gz",
                      usecols=["operating_day", "hour_ending", "TRADING_HUB", "RENEWABLE_TYPE", "MW"])
    ren = ren[ren["TRADING_HUB"] == "SP15"].copy()
    ren["operating_day"] = pd.to_datetime(ren["operating_day"]).dt.date
    ren = ren.pivot_table(index=["operating_day", "hour_ending"],
                          columns="RENEWABLE_TYPE", values="MW", aggfunc="first").reset_index()

    out = lmp.merge(load("2da"), on=["operating_day", "hour_ending"], how="outer")
    out = out.merge(load("7da"), on=["operating_day", "hour_ending"], how="outer")
    out = out.merge(ren, on=["operating_day", "hour_ending"], how="outer")
    return out


def find_raw(dataset: str, day: date) -> Path | None:
    for f in sorted((OASIS / dataset / "csv").glob("*.csv")):
        m = re.match(r"(\d{4}-\d{2}-\d{2})_(\d{4}-\d{2}-\d{2})__", f.name)
        if m and date.fromisoformat(m.group(1)) <= day <= date.fromisoformat(m.group(2)):
            return f
    return None


def raw_lmp(day: date) -> pd.DataFrame:
    f = find_raw("lmp_dam_sp15", day)
    if f is None:
        return pd.DataFrame()
    d = pd.read_csv(f, usecols=["OPR_DT", "OPR_HR", "NODE", "MARKET_RUN_ID", "LMP_TYPE", "MW"])
    d = d[pd.to_datetime(d["OPR_DT"]).dt.date == day]
    d = d[(d["NODE"] == "TH_SP15_GEN-APND") & (d["MARKET_RUN_ID"] == "DAM") & (d["LMP_TYPE"] == "LMP")]
    return d.rename(columns={"OPR_HR": "hour_ending", "MW": "raw_lmp"})[["hour_ending", "raw_lmp"]]


def raw_load(kind: str, day: date) -> pd.DataFrame:
    f = find_raw(f"load_{kind}", day)
    if f is None:
        return pd.DataFrame()
    d = pd.read_csv(f, usecols=["OPR_DT", "OPR_HR", "TAC_AREA_NAME", "MW"])
    d = d[pd.to_datetime(d["OPR_DT"]).dt.date == day]
    d = d[d["TAC_AREA_NAME"] == "CA ISO-TAC"]
    return d.rename(columns={"OPR_HR": "hour_ending", "MW": f"raw_load_{kind}"})[["hour_ending", f"raw_load_{kind}"]]


def raw_ren(day: date) -> pd.DataFrame:
    f = find_raw("ren_dam", day)
    if f is None:
        return pd.DataFrame()
    d = pd.read_csv(f, usecols=["OPR_DT", "OPR_HR", "TRADING_HUB", "RENEWABLE_TYPE", "MW"])
    d = d[pd.to_datetime(d["OPR_DT"]).dt.date == day]
    d = d[d["TRADING_HUB"] == "SP15"]
    return d.pivot_table(index="OPR_HR", columns="RENEWABLE_TYPE", values="MW", aggfunc="first") \
            .rename(columns={"Solar": "raw_solar", "Wind": "raw_wind"}).reset_index() \
            .rename(columns={"OPR_HR": "hour_ending"})


def maxdiff(a: pd.Series, b: pd.Series) -> float:
    m = a.notna() & b.notna()
    if not m.any():
        return np.nan
    return float(np.max(np.abs(a[m].to_numpy(float) - b[m].to_numpy(float))))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    p = load_panel()
    c = combined_frame()
    m = p.merge(c, on=["operating_day", "hour_ending"], how="left", validate="one_to_one")

    # 1) 全量面板 vs 合并表
    full_rows = []
    for key, (pcol, ccol) in VARS.items():
        full_rows.append({
            "variable": key, "panel_col": pcol, "combined_col": ccol,
            "panel_nonnull": int(m[pcol].notna().sum()),
            "combined_nonnull": int(m[ccol].notna().sum()),
            "both_nonnull": int((m[pcol].notna() & m[ccol].notna()).sum()),
            "max_abs_diff": maxdiff(m[pcol], m[ccol]),
            "n_diff_gt_1e-6": int((np.abs(m[pcol] - m[ccol]) > 1e-6).sum()),
        })
    full = pd.DataFrame(full_rows)
    full.to_csv(OUT / "data_audit_full.csv", index=False, encoding="utf-8-sig")

    # 2) 面板基础列 vs 天气合并前备份
    pre = pd.read_csv(PRE_WEATHER)
    both = p.merge(pre, on=["hour_ending", "interval_start_local"], how="inner",
                   suffixes=("", "_pre"))
    pre_rows = []
    for col in pre.columns:
        if col in ("hour_ending", "interval_start_local") or col not in both.columns:
            continue
        if pd.api.types.is_numeric_dtype(pre[col]):
            pre_rows.append({"column": col, "max_abs_diff": maxdiff(both[col], both[col + "_pre"]),
                             "n_diff_gt_1e-9": int((np.abs(both[col] - both[col + "_pre"]) > 1e-9).sum())})
    pre_df = pd.DataFrame(pre_rows)

    # 3) 随机 + 边界日 vs 原始 OASIS
    days = sorted(p["operating_day"].unique())
    rng = np.random.default_rng(20261119)
    random_days = [days[i] for i in rng.choice(len(days), size=10, replace=False)]
    edge_days = [date(2024, 3, 10), date(2024, 11, 3), date(2025, 11, 2),
                 date(2026, 3, 8), date(2026, 11, 1), date(2026, 11, 18)]
    sample_days = sorted(set(random_days) | set(edge_days))

    sample_rows = []
    for day in sample_days:
        sub = p[p["operating_day"] == day].copy()
        sub_c = c[c["operating_day"] == day]
        sub = sub.merge(sub_c, on=["operating_day", "hour_ending"], how="left")
        rl = raw_lmp(day); r2 = raw_load("2da", day); r7 = raw_load("7da", day); rr = raw_ren(day)
        if not rl.empty:
            sub = sub.merge(rl, on="hour_ending", how="left")
        if not r2.empty:
            sub = sub.merge(r2, on="hour_ending", how="left")
        if not r7.empty:
            sub = sub.merge(r7, on="hour_ending", how="left")
        if not rr.empty:
            sub = sub.merge(rr, on="hour_ending", how="left")
        row = {
            "operating_day": day.isoformat(), "hours": len(sub),
            "raw_lmp_file": bool(find_raw("lmp_dam_sp15", day)),
            "raw_load2da_file": bool(find_raw("load_2da", day)),
            "raw_load7da_file": bool(find_raw("load_7da", day)),
            "raw_ren_file": bool(find_raw("ren_dam", day)),
        }
        for key, (pcol, ccol) in VARS.items():
            row[f"{key}_panel_vs_combined"] = maxdiff(sub[pcol], sub[ccol])
        for key, rawcol in [("lmp", "raw_lmp"), ("load_2da", "raw_load_2da"),
                            ("load_7da", "raw_load_7da"), ("solar", "raw_solar"), ("wind", "raw_wind")]:
            if rawcol in sub.columns:
                row[f"{key}_panel_vs_raw"] = maxdiff(sub[VARS[key][0]], sub[rawcol])
                row[f"{key}_n_compare"] = int((sub[VARS[key][0]].notna() & sub[rawcol].notna()).sum())
            else:
                row[f"{key}_panel_vs_raw"] = np.nan
                row[f"{key}_n_compare"] = 0
        sample_rows.append(row)
    sample = pd.DataFrame(sample_rows)
    sample.to_csv(OUT / "data_audit_sample.csv", index=False, encoding="utf-8-sig")

    # 4) 外生/合规检查
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_catboost_rolling import FEATURES
    bad_tokens = ("lmp", "actual", "rtm", "price")
    bad_features = [f for f in FEATURES if any(t in f.lower() for t in bad_tokens)]
    weather_cols = [c for c in p.columns if c.startswith("weather_")]
    weather_in_features = [c for c in FEATURES if c in weather_cols]
    weather_safe = bool(p["weather_cutoff_safe"].all()) if "weather_cutoff_safe" in p.columns else None
    weather_violation = (
        int((pd.to_datetime(p["weather_available_time_utc"], utc=True, format="mixed") >
             pd.to_datetime(p["weather_quote_cutoff_utc"], utc=True, format="mixed")).sum())
        if {"weather_available_time_utc", "weather_quote_cutoff_utc"} <= set(p.columns) else None
    )

    # 5) 写报告
    lines = []
    lines.append("# 面板数据审计（2026-11-19）\n")
    lines.append(f"审计文件：`{PANEL.relative_to(ROOT)}`（{len(p)} 行 × {len(p.columns)} 列）\n")
    lines.append("## 1. 全量面板 vs CAISO 合并表\n")
    lines.append(full.round(6).to_markdown(index=False))
    lines.append("\n判断：max_abs_diff 全为 0 表示面板与合并表逐值一致。\n")
    lines.append("## 2. 面板基础列 vs 天气合并前备份\n")
    if pre_df.empty:
        lines.append("备份文件不存在或无可比列。\n")
    else:
        lines.append(f"共比对 {len(pre_df)} 列；最大绝对差 {pre_df['max_abs_diff'].max():.3e}；"
                     f"超过 1e-9 的单元格数 {int(pre_df['n_diff_gt_1e-9'].sum())}。\n")
        lines.append(pre_df.round(9).to_markdown(index=False))
    lines.append("\n## 3. 随机/边界日 vs OASIS 原始 CSV\n")
    lines.append(f"抽样日期：{', '.join(d.isoformat() for d in sample_days)}（10 个随机 + 6 个 DST/最新边界日）\n")
    show_cols = ["operating_day", "hours",
                 "lmp_panel_vs_raw", "load_2da_panel_vs_raw", "load_7da_panel_vs_raw",
                 "solar_panel_vs_raw", "wind_panel_vs_raw"]
    lines.append(sample[show_cols].round(6).to_markdown(index=False))
    lines.append("\n说明：`nan` 表示该变量在原始 OASIS 中没有对应文件（例如 2024-03 风光 DAM 源缺口）或当天无值。\n")
    lines.append("## 4. 外生与比赛合规检查\n")
    lines.append(f"- 模型特征数：{len(FEATURES)}；特征列表：`{', '.join(FEATURES)}`")
    lines.append(f"- 含价格/实际值关键词的特征：`{bad_features or '无'}`")
    lines.append(f"- 天气列是否进入当前模型特征：`{weather_in_features or '否'}`")
    lines.append(f"- 面板天气列数：{len(weather_cols)}；`weather_cutoff_safe` 全 True：`{weather_safe}`；"
                 f"`available_time_utc > quote_cutoff_utc` 违规行数：`{weather_violation}`")
    lines.append("- 目标列：`lmp_dam_usd_mwh`，来自 OASIS `PRC_LMP`，NODE=`TH_SP15_GEN-APND`，MARKET_RUN_ID=`DAM`。")
    lines.append("- 特征来源：`load_2da`（SLD_FCST 2DA）、`load_7da`（SLD_FCST 7DA）、"
                 "`solar/wind_dam`（SLD_REN_FCST DAM，TRADING_HUB=SP15）、日历与派生量。")
    lines.append("- 未使用：D 日实际负荷/风光、RT 价格、燃料结构、LMP 滞后项。")
    lines.append("- 校准层：7 日滚动残差，只用 D-1 及更早的已实现 DA 价；不进入模型特征。")
    (OUT / "DATA_AUDIT_2026-11-19.md").write_text("\n".join(lines), encoding="utf-8")

    print("=== 全量面板 vs 合并表 ===")
    print(full.round(6).to_string(index=False))
    print("\n=== 基础列 vs 备份 ===")
    print(f"max abs diff {pre_df['max_abs_diff'].max():.3e}, n>1e-9 {int(pre_df['n_diff_gt_1e-9'].sum())}")
    print("\n=== 抽样 vs 原始 OASIS ===")
    print(sample[show_cols].round(6).to_string(index=False))
    print("\n=== 合规 ===")
    print("bad features:", bad_features, "| weather in features:", weather_in_features,
          "| weather safe:", weather_safe, "| violations:", weather_violation)
    print("\nsaved report", OUT / "DATA_AUDIT_2026-11-19.md")


if __name__ == "__main__":
    main()
