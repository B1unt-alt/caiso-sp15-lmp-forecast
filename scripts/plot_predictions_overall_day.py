#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""测试区间「预测 vs 实际」两联图：全区间 + 任选一天。

风格参照 scripts/电价XGBoost_逐日滚动分步可视化.ipynb 的 08 图：
  上图 = 2026-10-20 ~ 11-18 全部小时
  下图 = PLOT_DAY 当天 24/25 小时（默认 2026-11-06）

默认画校准后的 MAE / Huber（如有 RMSE 对照也画上）；细虚线为未校准 MAE。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from train_catboost_rolling import TARGET, load_panel  # noqa: E402
from calibrate_predictions import calibrate, load_predictions  # noqa: E402

OUT = ROOT / "outputs" / "catboost_rolling"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default="2026-11-06")
    args = ap.parse_args()

    preds = load_predictions()
    preds, _ = calibrate(preds)

    df = load_panel(ROOT / "data_raw" / "panel" / "panel_exogenous_da_2024_2026_processed.csv")
    times = df[["operating_day", "hour_ending", "interval_start_local"]].copy()
    times["ts"] = pd.to_datetime(times["interval_start_local"], utc=True).dt.tz_convert("America/Los_Angeles")
    preds = preds.merge(times[["operating_day", "hour_ending", "ts"]],
                        on=["operating_day", "hour_ending"], how="left")
    preds = preds.sort_values("ts").reset_index(drop=True)

    models = [m for m in ["mae", "huber", "rmse"] if f"pred_{m}_cal" in preds]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.dates import DateFormatter

    installed = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]:
        if cand in installed:
            plt.rcParams["font.sans-serif"] = [cand]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    colors = {"mae": "#dd743f", "huber": "#245b78", "rmse": "#3a7d87"}
    labels = {"mae": "MAE", "huber": "Huber δ=10", "rmse": "RMSE 损失"}
    LOCAL_TZ = "America/Los_Angeles"

    day = pd.Timestamp(args.day)
    one = preds[preds["ts"].dt.date == day.date()]
    if one.empty:
        raise SystemExit(f"{args.day} 不在回测区间内")

    fig, axs = plt.subplots(2, 1, figsize=(13, 7.2))
    ax = axs[0]
    ax.plot(preds["ts"], preds[TARGET], color="#111111", lw=1.1, label="实际")
    for m in models:
        ax.plot(preds["ts"], preds[f"pred_{m}_cal"], color=colors[m], lw=0.95,
                alpha=0.9, label=f"{labels[m]}（校准后）")
    ax.set_title(f"SP15 日前电价：逐日滚动回测 {preds['ts'].min():%Y-%m-%d} ~ {preds['ts'].max():%Y-%m-%d}")
    ax.set_ylabel("USD/MWh")
    ax.xaxis.set_major_formatter(DateFormatter("%m-%d", tz=LOCAL_TZ))
    ax.grid(alpha=0.18)
    ax.legend(ncol=4, fontsize=8.5, frameon=False, loc="upper left")

    ax = axs[1]
    ax.plot(one["ts"], one[TARGET], color="#111111", marker="o", ms=3.2, lw=1.2, label="实际")
    for m in models:
        ax.plot(one["ts"], one[f"pred_{m}"], color=colors[m], ls="--", lw=0.9, alpha=0.45)
        ax.plot(one["ts"], one[f"pred_{m}_cal"], color=colors[m], marker="o", ms=3,
                lw=1.4, label=f"{labels[m]}（校准后）")
    from matplotlib.lines import Line2D
    handles, names = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], color="#888888", ls="--", lw=0.9, alpha=0.6))
    names.append("未校准（虚线）")
    if "mae" in models:
        e = one["pred_mae_cal"] - one[TARGET]
        ax.set_title(f"单日：{args.day}  |  MAE 校准后日 RMSE = {np.sqrt(np.mean(e ** 2)):.2f} USD/MWh")
    else:
        ax.set_title(f"单日：{args.day}")
    ax.set_ylabel("USD/MWh")
    ax.set_xlabel("加州当地时间")
    ax.xaxis.set_major_formatter(DateFormatter("%H:%M", tz=LOCAL_TZ))
    ax.tick_params(axis="x", labelrotation=25)
    ax.grid(alpha=0.18)
    ax.legend(handles, names, ncol=5, fontsize=8.5, frameon=False, loc="upper left")

    fig.tight_layout()
    path = OUT / "fig_predictions_overall_and_one_day.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


if __name__ == "__main__":
    main()
