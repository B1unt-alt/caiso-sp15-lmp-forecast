#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""两张「预测 vs 实际」两联图：

1. fig_predictions_overall_and_one_day.png  —— CatBoost MAE（校准后，主模型）
2. fig_predictions_fusion.png               —— CatBoost MAE + XGBoost 50/50 融合

上联：2026-10-20 ~ 11-18 全部小时；下联：2026-11-06 单日。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_catboost_rolling import TARGET, load_panel  # noqa: E402

MAIN = ROOT / "outputs" / "catboost_rolling"
XGB = ROOT / "outputs" / "xgboost_reference"
DAY = "2026-11-06"


def load_all() -> pd.DataFrame:
    a = pd.read_csv(MAIN / "predictions_calibrated.csv")
    b = pd.read_csv(XGB / "predictions_xgboost_reference.csv")
    a["operating_day"] = pd.to_datetime(a["operating_day"]).dt.date
    b["operating_day"] = pd.to_datetime(b["operating_day"]).dt.date
    m = a.merge(b[["operating_day", "hour_ending", "pred_xgb", "pred_xgb_cal"]],
                on=["operating_day", "hour_ending"], how="inner", validate="one_to_one")
    m["fusion"] = 0.5 * m["pred_mae_cal"] + 0.5 * m["pred_xgb_cal"]

    df = load_panel(ROOT / "data_raw" / "panel" / "panel_exogenous_da_2024_2026_processed.csv")
    t = df[["operating_day", "hour_ending", "interval_start_local"]].copy()
    t["ts"] = pd.to_datetime(t["interval_start_local"], utc=True).dt.tz_convert("America/Los_Angeles")
    m = m.merge(t[["operating_day", "hour_ending", "ts"]],
                on=["operating_day", "hour_ending"], how="left")
    return m.sort_values("ts").reset_index(drop=True)


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    installed = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]:
        if cand in installed:
            plt.rcParams["font.sans-serif"] = [cand]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def make_mae_plot(m: pd.DataFrame, plt) -> None:
    from matplotlib.dates import DateFormatter

    one = m[m["ts"].dt.date == pd.Timestamp(DAY).date()]
    fig, axs = plt.subplots(2, 1, figsize=(13, 7.2))

    ax = axs[0]
    ax.plot(m["ts"], m[TARGET], color="#111111", lw=1.1, label="实际")
    ax.plot(m["ts"], m["pred_mae"], color="#dd743f", lw=0.9, ls="--", alpha=0.55, label="MAE 未校准")
    ax.plot(m["ts"], m["pred_mae_cal"], color="#dd743f", lw=1.0, alpha=0.95, label="MAE 校准后")
    ax.set_title(f"SP15 日前电价：CatBoost MAE（校准后）  {m['ts'].min():%Y-%m-%d} ~ {m['ts'].max():%Y-%m-%d}")
    ax.set_ylabel("USD/MWh")
    ax.xaxis.set_major_formatter(DateFormatter("%m-%d", tz="America/Los_Angeles"))
    ax.grid(alpha=0.18)
    ax.legend(ncol=3, fontsize=8.5, frameon=False, loc="upper left")

    ax = axs[1]
    ax.plot(one["ts"], one[TARGET], color="#111111", marker="o", ms=3.4, lw=1.2, label="实际")
    ax.plot(one["ts"], one["pred_mae"], color="#dd743f", ls="--", lw=0.9, alpha=0.5, label="MAE 未校准")
    ax.plot(one["ts"], one["pred_mae_cal"], color="#dd743f", marker="o", ms=3, lw=1.6, label="MAE 校准后")
    e = one["pred_mae_cal"] - one[TARGET]
    ax.set_title(f"单日：{DAY}  |  官方日 RMSE = {np.sqrt(np.mean(e ** 2)):.2f} USD/MWh")
    ax.set_ylabel("USD/MWh")
    ax.set_xlabel("加州当地时间")
    ax.xaxis.set_major_formatter(DateFormatter("%H:%M", tz="America/Los_Angeles"))
    ax.tick_params(axis="x", labelrotation=25)
    ax.grid(alpha=0.18)
    ax.legend(ncol=3, fontsize=8.5, frameon=False, loc="upper left")

    fig.tight_layout()
    fig.savefig(MAIN / "fig_predictions_overall_and_one_day.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_fusion_plot(m: pd.DataFrame, plt) -> None:
    from matplotlib.dates import DateFormatter

    one = m[m["ts"].dt.date == pd.Timestamp(DAY).date()]
    fig, axs = plt.subplots(2, 1, figsize=(13, 7.2))

    ax = axs[0]
    ax.plot(m["ts"], m[TARGET], color="#111111", lw=1.1, label="实际")
    ax.plot(m["ts"], m["pred_mae_cal"], color="#dd743f", lw=0.8, alpha=0.5, label="CatBoost MAE")
    ax.plot(m["ts"], m["pred_xgb_cal"], color="#245b78", lw=0.8, alpha=0.5, label="XGBoost")
    ax.plot(m["ts"], m["fusion"], color="#3a7d87", lw=1.15, label="50/50 融合")
    ax.set_title(f"SP15 日前电价：CatBoost + XGBoost 融合（校准后）  {m['ts'].min():%Y-%m-%d} ~ {m['ts'].max():%Y-%m-%d}")
    ax.set_ylabel("USD/MWh")
    ax.xaxis.set_major_formatter(DateFormatter("%m-%d", tz="America/Los_Angeles"))
    ax.grid(alpha=0.18)
    ax.legend(ncol=4, fontsize=8.5, frameon=False, loc="upper left")

    ax = axs[1]
    ax.plot(one["ts"], one[TARGET], color="#111111", marker="o", ms=3.4, lw=1.2, label="实际")
    ax.plot(one["ts"], one["pred_mae_cal"], color="#dd743f", lw=1.0, alpha=0.55, label="CatBoost MAE")
    ax.plot(one["ts"], one["pred_xgb_cal"], color="#245b78", lw=1.0, alpha=0.55, label="XGBoost")
    ax.plot(one["ts"], one["fusion"], color="#3a7d87", marker="o", ms=3, lw=1.6, label="50/50 融合")
    e = one["fusion"] - one[TARGET]
    ax.set_title(f"单日：{DAY}  |  官方日 RMSE = {np.sqrt(np.mean(e ** 2)):.2f} USD/MWh")
    ax.set_ylabel("USD/MWh")
    ax.set_xlabel("加州当地时间")
    ax.xaxis.set_major_formatter(DateFormatter("%H:%M", tz="America/Los_Angeles"))
    ax.tick_params(axis="x", labelrotation=25)
    ax.grid(alpha=0.18)
    ax.legend(ncol=4, fontsize=8.5, frameon=False, loc="upper left")

    fig.tight_layout()
    fig.savefig(MAIN / "fig_predictions_fusion.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    m = load_all()
    plt = setup()
    make_mae_plot(m, plt)
    make_fusion_plot(m, plt)
    print("saved", MAIN / "fig_predictions_overall_and_one_day.png")
    print("saved", MAIN / "fig_predictions_fusion.png")


if __name__ == "__main__":
    main()
