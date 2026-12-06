#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""用最终面板训练到 2026-11-19，预测 2026-11-20 的 24 小时 LMP。

- 数据：面板回归-最终确定版本.fixed_2026-11-20.csv（含 11-20 特征与真实 LMP，仅用于对比）
- 训练：operating_day < 2026-11-20；11-20 不进入训练
- 模型：CatBoost MAE，600 轮 / lr 0.05 / depth 6 / l2=20，与主模型一致
- 输出：11-20 原始预测 + 7 日滚动残差校准（残差取 11-13~11-19）
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_catboost_rolling import (  # noqa: E402
    TARGET, FEATURES, CAT_FEATURES, DEFAULT_PARAMS, load_panel,
)

PANEL = ROOT / "data_raw" / "panel" / "面板回归-最终确定版本.fixed_2026-11-20.csv"
OUT = ROOT / "outputs" / "catboost_rolling"
TARGET_DAY = pd.Timestamp("2026-11-20").date()
CAL_DAYS = [pd.Timestamp(f"2026-11-{d}").date() for d in range(13, 20)]


def main() -> None:
    from catboost import CatBoostRegressor, Pool

    df = load_panel(PANEL)
    print("panel", df.shape, "range", df.operating_day.min(), df.operating_day.max())

    days = [pd.Timestamp(f"2026-11-{d}").date() for d in range(13, 21)]
    frames = []
    for day in days:
        tr = df[df["operating_day"] < day]
        te = df[df["operating_day"] == day]
        model = CatBoostRegressor(loss_function="MAE", **DEFAULT_PARAMS)
        model.fit(tr[FEATURES], tr[TARGET], cat_features=CAT_FEATURES)
        p = model.predict(Pool(te[FEATURES], cat_features=CAT_FEATURES))
        part = te[["operating_day", "hour_ending", "interval_start_local", TARGET]].copy()
        part["pred_raw"] = p
        frames.append(part)
        rmse = float(np.sqrt(np.mean((p - te[TARGET].values) ** 2)))
        print(day, "train", len(tr), "test", len(te), "raw RMSE", round(rmse, 3))

    pred = pd.concat(frames, ignore_index=True)
    # 7 日校准：11-13~11-19 的日均残差
    hist = pred[pred["operating_day"].isin(CAL_DAYS)]
    c = float((hist[TARGET] - hist["pred_raw"]).groupby(hist["operating_day"]).mean().mean())
    pred["pred_cal"] = pred["pred_raw"] + c
    print("calibration c =", round(c, 3))

    day_df = pred[pred["operating_day"] == TARGET_DAY].copy()
    day_df["err_raw"] = day_df["pred_raw"] - day_df[TARGET]
    day_df["err_cal"] = day_df["pred_cal"] - day_df[TARGET]
    for name in ["raw", "cal"]:
        e = day_df[f"err_{name}"]
        print(f"11-20 {name}: RMSE {np.sqrt(np.mean(e**2)):.3f} MAE {e.abs().mean():.3f} bias {e.mean():.3f}")

    day_df.to_csv(OUT / "prediction_2026-11-20.csv", index=False, encoding="utf-8-sig")
    print(day_df[["hour_ending", "interval_start_local", TARGET, "pred_raw", "pred_cal",
                  "err_raw", "err_cal"]].round(3).to_string(index=False))

    # 图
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
    x = np.arange(1, len(day_df) + 1)
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.plot(x, day_df[TARGET], color="black", lw=2.2, marker="o", ms=4, label="真实 LMP")
    ax.plot(x, day_df["pred_raw"], color="#1f77b4", lw=1.6, marker="s", ms=3, label="CatBoost 原始")
    ax.plot(x, day_df["pred_cal"], color="#d62728", lw=1.6, marker="^", ms=3, label="7 日校准")
    ax.axhline(0, color="gray", lw=0.8, ls="--")
    ax.set_xticks(x); ax.set_xticklabels(day_df["hour_ending"], fontsize=8)
    ax.set_xlabel("hour_ending"); ax.set_ylabel("USD/MWh")
    ax.set_title("2026-11-20 SP15 DA LMP：CatBoost 预测 vs 真实")
    ax.grid(alpha=0.25); ax.legend(frameon=False)
    fig.savefig(OUT / "fig_prediction_2026-11-20.png", dpi=150, bbox_inches="tight")
    print("saved", OUT / "prediction_2026-11-20.csv", "and fig_prediction_2026-11-20.png")


if __name__ == "__main__":
    main()
