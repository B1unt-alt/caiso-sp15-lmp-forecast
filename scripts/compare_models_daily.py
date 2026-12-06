#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""分天对比：CatBoost MAE / XGBoost / 融合，按官方日 RMSE 排序。

输出 outputs/catboost_rolling/
  daily_model_comparison.csv   30 天逐日 RMSE + 当天胜者
  model_win_counts.csv         各模型胜出天数
  fig_daily_winner.png         三条日 RMSE 曲线 + 胜者标记
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "outputs" / "catboost_rolling"
XGB = ROOT / "outputs" / "xgboost_reference"
TARGET = "lmp_dam_usd_mwh"

MODELS = {
    "cat_mae_cal": "CatBoost MAE（校准）",
    "xgb_cal": "XGBoost（校准）",
    "fusion": "50/50 融合（校准后）",
}


def main() -> None:
    a = pd.read_csv(MAIN / "predictions_calibrated.csv")
    b = pd.read_csv(XGB / "predictions_xgboost_reference.csv")
    a["od"] = pd.to_datetime(a["operating_day"]).dt.date
    b["od"] = pd.to_datetime(b["operating_day"]).dt.date
    m = a.merge(b[["od", "hour_ending", "pred_xgb", "pred_xgb_cal"]],
                on=["od", "hour_ending"], how="inner", validate="one_to_one")
    m["fusion"] = 0.5 * m["pred_mae_cal"] + 0.5 * m["pred_xgb_cal"]

    # 全部候选（含原始，便于看校准前后）
    candidates = {
        "cat_mae_raw": "pred_mae",
        "cat_mae_cal": "pred_mae_cal",
        "cat_huber_cal": "pred_huber_cal",
        "cat_rmse_cal": "pred_rmse_cal",
        "xgb_raw": "pred_xgb",
        "xgb_cal": "pred_xgb_cal",
        "fusion": "fusion",
    }

    daily = pd.DataFrame({"operating_day": sorted(m["od"].unique())})
    for name, col in candidates.items():
        daily[name] = (
            m.groupby("od").apply(
                lambda d: float(np.sqrt(np.mean((d[col] - d[TARGET]) ** 2))),
                include_groups=False,
            ).reindex(daily["operating_day"]).values
        )
    daily["n_hours"] = daily["operating_day"].map(m.groupby("od").size())
    main_names = list(MODELS)
    daily["winner"] = daily[main_names].idxmin(axis=1)
    daily["winner_label"] = daily["winner"].map(MODELS)
    daily["min_rmse"] = daily[main_names].min(axis=1)

    daily.to_csv(MAIN / "daily_model_comparison.csv", index=False, encoding="utf-8-sig")

    counts = pd.DataFrame([
        {"model": MODELS[n], "wins": int((daily["winner"] == n).sum()),
         "mean_daily_rmse": daily[n].mean(), "median_daily_rmse": daily[n].median()}
        for n in main_names
    ]).sort_values("wins", ascending=False)
    counts.to_csv(MAIN / "model_win_counts.csv", index=False, encoding="utf-8-sig")

    print("=== 30 天汇总（官方日 RMSE） ===")
    print(counts.round(3).to_string(index=False))
    print()
    print("=== 逐日 ===")
    show = daily[["operating_day", "n_hours"] + main_names + ["winner_label", "min_rmse"]]
    print(show.round(3).to_string(index=False))

    # 图：三条日 RMSE + 胜者标记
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

    colors = {"cat_mae_cal": "#dd743f", "xgb_cal": "#245b78", "fusion": "#3a7d87"}
    x = pd.to_datetime(daily["operating_day"])
    fig, ax = plt.subplots(figsize=(12.5, 4.4))
    for n in main_names:
        ax.plot(x, daily[n], marker="o", ms=3.2, lw=1.5, color=colors[n], label=MODELS[n])
    for n in main_names:
        mask = daily["winner"] == n
        ax.scatter(x[mask], daily.loc[mask, n] * 0.96, marker="v", s=55,
                   color=colors[n], edgecolor="black", linewidth=0.4, zorder=5)
    ax.set_title("逐日官方 RMSE：三条曲线的最低点（▼）为当天胜者")
    ax.set_ylabel("日 RMSE（USD/MWh）")
    ax.set_xlabel("运行日")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, ncol=3)
    fig.savefig(MAIN / "fig_daily_winner.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("\nsaved", MAIN / "fig_daily_winner.png")


if __name__ == "__main__":
    main()
