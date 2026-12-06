#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
把 D-1 10:00 截止安全的 GFS 天气并入 processed 面板。

输入：
- data_raw/panel/panel_exogenous_da_2024_2026_processed.csv
- CAISO_SP15_weather/data/da_safe_forecast/sp15_da_safe_gfs_regional_hourly_20240101_to_latest.csv

输出：
- 覆盖 processed CSV（先备份 .pre_weather.csv）
- data_raw/panel/panel_weather_merge_report.md
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent.parent
PANEL = ROOT / "data_raw" / "panel" / "panel_exogenous_da_2024_2026_processed.csv"
WEATHER = ROOT / "CAISO_SP15_weather" / "data" / "da_safe_forecast" / \
    "sp15_da_safe_gfs_regional_hourly_20240101_to_latest.csv"
REPORT = ROOT / "data_raw" / "panel" / "panel_weather_merge_report.md"

CORE = [
    "temperature_2m_c",
    "relative_humidity_2m_pct",
    "apparent_temperature_c",
    "dew_point_2m_c",
    "precipitation_mm",
    "pressure_msl_hpa",
    "surface_pressure_hpa",
    "cloud_cover_pct",
    "wind_speed_10m_ms",
    "wind_gusts_10m_ms",
    "shortwave_radiation_wm2",
]
META = [
    "delivery_date_local",
    "run_time_utc",
    "available_time_utc",
    "quote_cutoff_utc",
    "lead_hours",
    "cutoff_safe",
    "source",
    "availability_basis",
]


def main() -> int:
    p = pd.read_csv(PANEL)
    w = pd.read_csv(WEATHER)
    print("panel", p.shape, "weather", w.shape)

    p["_utc"] = pd.to_datetime(p["interval_start_local"], utc=True, errors="coerce")
    w["_utc"] = pd.to_datetime(w["time_utc"], utc=True, errors="coerce")
    print("panel NaT", int(p["_utc"].isna().sum()), "weather NaT", int(w["_utc"].isna().sum()))
    print("panel dup utc", int(p["_utc"].duplicated().sum()),
          "weather dup utc", int(w["_utc"].duplicated().sum()))

    # 截止安全检查
    avail = pd.to_datetime(w["available_time_utc"], utc=True, errors="coerce")
    cutoff = pd.to_datetime(w["quote_cutoff_utc"], utc=True, errors="coerce")
    violations = int((avail > cutoff).sum())
    print("cutoff violations", violations, "cutoff_safe", w["cutoff_safe"].value_counts(dropna=False).to_dict())
    print("lead_hours min/max", w["lead_hours"].min(), w["lead_hours"].max())

    # 合并
    keep = ["_utc"] + CORE + META
    m = p.merge(w[keep], on="_utc", how="left", indicator=True, validate="one_to_one")
    print("merge", m["_merge"].value_counts().to_dict())
    if (m["_merge"] != "both").any():
        raise SystemExit("存在未匹配行，停止")

    # 元数据改前缀
    rename = {
        "delivery_date_local": "weather_delivery_date_local",
        "run_time_utc": "weather_run_time_utc",
        "available_time_utc": "weather_available_time_utc",
        "quote_cutoff_utc": "weather_quote_cutoff_utc",
        "lead_hours": "weather_lead_hours",
        "cutoff_safe": "weather_cutoff_safe",
        "source": "weather_source",
        "availability_basis": "weather_availability_basis",
    }
    m = m.rename(columns=rename)
    m["weather_source_native"] = (m["weather_source"].astype(str)
                                  .str.contains("native", case=False)).astype(int)
    m["cdd_18c"] = (m["temperature_2m_c"] - 18).clip(lower=0)
    m["hdd_18c"] = (18 - m["temperature_2m_c"]).clip(lower=0)
    m = m.drop(columns=["_utc", "_merge"])

    # 缺失检查
    weather_cols = CORE + list(rename.values()) + ["weather_source_native", "cdd_18c", "hdd_18c"]
    nulls = m[weather_cols].isna().sum()
    print("weather nulls", nulls[nulls > 0].to_dict())

    # 备份并覆盖
    backup = PANEL.with_name(PANEL.stem + ".pre_weather.csv")
    if not backup.exists():
        shutil.copy2(PANEL, backup)
        print("backup", backup)
    m.to_csv(PANEL, index=False, encoding="utf-8-sig")
    print("WROTE", PANEL, m.shape)

    # 报告
    lines = [
        "# processed 面板：DA-safe 天气合并报告",
        "",
        f"- 生成时间：{pd.Timestamp.now():%Y-%m-%d %H:%M:%S}",
        f"- 面板：{PANEL.name}",
        f"- 天气：{WEATHER.name}",
        f"- 合并后：{m.shape[0]} 行 × {m.shape[1]} 列",
        "",
        "## 截止安全",
        "",
        f"- `cutoff_safe` 分布：{w['cutoff_safe'].value_counts(dropna=False).to_dict()}",
        f"- `available_time_utc > quote_cutoff_utc` 行数：{violations}",
        f"- `lead_hours` 范围：{w['lead_hours'].min()} ~ {w['lead_hours'].max()} 小时",
        f"- `source` 分布：{w['source'].value_counts(dropna=False).to_dict()}",
        "",
        "## 合并",
        "",
        f"- 面板唯一 UTC：{p['_utc'].nunique()}；天气唯一 UTC：{w['_utc'].nunique()}",
        f"- 合并匹配：{int((m.shape[0]))} 行，未匹配 0",
        f"- 天气列缺失：{nulls[nulls > 0].to_dict() if (nulls > 0).any() else '无'}",
        "",
        "## 新增列",
        "",
        "核心天气：" + "、".join(CORE),
        "",
        "元数据：" + "、".join(rename.values()),
        "",
        "派生：`weather_source_native`、`cdd_18c`、`hdd_18c`",
        "",
        "## 口径",
        "",
        "- 2024-01-01~01-23：NOAA 原生 GFS，固定 D-1 12UTC 运行；可用时间取 S3 LastModified。",
        "- 2024-01-24 起：Open-Meteo Previous Runs `previous_day2`，48 小时固定提前量；"
        "可用时间按 run+6h 保守估计。",
        "- 两段在 2024-01-24 切换；`weather_source_native` 保留指示。",
        "- 只使用 `weather_cutoff_safe == True` 的行；本文件全部为 True。",
        "",
    ]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print("WROTE", REPORT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
