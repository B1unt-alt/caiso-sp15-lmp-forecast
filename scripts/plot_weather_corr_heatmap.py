#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""天气 Pearson 相关矩阵热力图（19×19：13 天气 + 6 上下文）。"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "outputs" / "catboost_rolling" / "weather_pearson_corr.csv"
OUT = ROOT / "outputs" / "catboost_rolling" / "fig_weather_pearson_heatmap.png"

LABELS = {
    "temperature_2m_c": "温度",
    "relative_humidity_2m_pct": "相对湿度",
    "apparent_temperature_c": "体感温度",
    "dew_point_2m_c": "露点",
    "precipitation_mm": "降水",
    "pressure_msl_hpa": "海平面气压",
    "surface_pressure_hpa": "地面气压",
    "cloud_cover_pct": "云量",
    "wind_speed_10m_ms": "风速",
    "wind_gusts_10m_ms": "阵风",
    "shortwave_radiation_wm2": "短波辐射",
    "cdd_18c": "CDD",
    "hdd_18c": "HDD",
    "lmp_dam_usd_mwh": "LMP",
    "load_2da_mw": "负荷2DA",
    "load_7da_mw": "负荷7DA",
    "solar_dam_mw": "光伏",
    "wind_dam_mw": "风电",
    "residual_load_2da_mw": "残余负荷",
}


def main() -> None:
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]:
        if cand in installed:
            plt.rcParams["font.sans-serif"] = [cand]
            break
    plt.rcParams["axes.unicode_minus"] = False

    c = pd.read_csv(CSV, index_col=0)
    labels = [LABELS.get(x, x) for x in c.index]
    n = len(labels)
    fig, ax = plt.subplots(figsize=(13.5, 11.5))
    im = ax.imshow(c.values, cmap="RdBu_r", vmin=-1, vmax=1)

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)

    for i in range(n):
        for j in range(n):
            v = c.values[i, j]
            color = "white" if abs(v) > 0.6 else "black"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    fontsize=6.3, color=color)

    # 天气块与上下文块的分隔线
    ax.axhline(12.5, color="black", lw=1.2)
    ax.axvline(12.5, color="black", lw=1.2)

    ax.set_title("天气与上下文变量的 Pearson 相关矩阵（2024-01-01 ~ 2026-11-18，n=25,272）",
                 fontsize=13, pad=14)
    ax.set_xlabel("左上 13×13：天气特征；右下 6×6：上下文变量；其余为交叉相关", fontsize=9)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Pearson r", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("saved", OUT)


if __name__ == "__main__":
    main()
