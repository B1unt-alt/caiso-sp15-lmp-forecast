#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""汇总 CatBoost 滚动回测结果：配对检验 + 特征组贡献。

输入 outputs/catboost_rolling/ 下的
  predictions_backtest.csv, metrics_by_day.csv, feature_contribution.csv
输出
  comparison_stats.csv        两种损失的配对日 RMSE 差异检验
  feature_contribution_groups.csv
  fig_contribution_groups.png
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OUT = Path(__file__).resolve().parents[1] / "outputs" / "catboost_rolling"

GROUPS = {
    "负荷预测": ["load_2da_mw", "load_7da_mw", "load_spread_mw"],
    "风光预测": ["solar_dam_mw", "wind_dam_mw"],
    "残余负荷": ["residual_load_2da_mw"],
    "时段": ["local_hour", "hour_sin", "hour_cos"],
    "日历": ["weekday", "is_weekend", "month", "doy_sin", "doy_cos", "is_holiday"],
    "数据质量": ["ren_missing"],
}


def paired_stats(by_day: pd.DataFrame) -> pd.DataFrame:
    d = by_day.dropna(subset=["rmse_huber", "rmse_mae"]).copy()
    diff = d["rmse_huber"] - d["rmse_mae"]  # <0 表示 Huber 更好
    rng = np.random.default_rng(42)
    boot = rng.choice(diff.values, size=(5000, len(diff)), replace=True).mean(axis=1)
    t, p = stats.ttest_rel(d["rmse_huber"], d["rmse_mae"])
    rows = [
        ("n_days", len(d)),
        ("mean_rmse_huber", d["rmse_huber"].mean()),
        ("mean_rmse_mae", d["rmse_mae"].mean()),
        ("mean_diff_huber_minus_mae", diff.mean()),
        ("median_diff", diff.median()),
        ("bootstrap_ci95_low", np.quantile(boot, 0.025)),
        ("bootstrap_ci95_high", np.quantile(boot, 0.975)),
        ("huber_better_days", int((diff < 0).sum())),
        ("mae_better_days", int((diff > 0).sum())),
        ("tie_days", int((diff == 0).sum())),
        ("paired_t", float(t)),
        ("paired_p", float(p)),
    ]
    return pd.DataFrame(rows, columns=["stat", "value"])


def group_contrib(contrib: pd.DataFrame) -> pd.DataFrame:
    mapped = {}
    for g, feats in GROUPS.items():
        for f in feats:
            mapped[f] = g
    unmapped = set(contrib["feature"]) - set(mapped)
    if unmapped:
        raise ValueError(f"未分组特征: {sorted(unmapped)}")
    contrib = contrib.copy()
    contrib["group"] = contrib["feature"].map(mapped)
    agg = contrib.groupby("group", as_index=False).agg(
        mean_abs_shap_huber=("mean_abs_shap_huber", "sum"),
        mean_abs_shap_mae=("mean_abs_shap_mae", "sum"),
    )
    for name in ["huber", "mae"]:
        agg[f"share_pct_{name}"] = 100 * agg[f"mean_abs_shap_{name}"] / agg[f"mean_abs_shap_{name}"].sum()
    return agg.sort_values("mean_abs_shap_huber", ascending=False).reset_index(drop=True)


def plot_groups(agg: pd.DataFrame) -> None:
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

    colors = {"huber": "#1f77b4", "mae": "#d62728"}
    order = agg.sort_values("mean_abs_shap_huber")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, name in zip(axes, ["huber", "mae"]):
        vals = order[f"share_pct_{name}"]
        ax.barh(order["group"], vals, color=colors[name], alpha=0.85)
        for y, v in enumerate(vals):
            ax.text(v + 0.8, y, f"{v:.1f}%", va="center", fontsize=9)
        ax.set_xlabel("占全部 mean |SHAP| 的比例（%）")
        ax.set_title(f"{name.upper()}")
        ax.set_xlim(0, max(60, vals.max() * 1.18))
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle("特征组贡献（2026-11-01 ~ 11-18 回测样本）")
    fig.savefig(OUT / "fig_contribution_groups.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    preds = pd.read_csv(OUT / "predictions_backtest.csv")
    by_day = pd.read_csv(OUT / "metrics_by_day.csv")
    contrib = pd.read_csv(OUT / "feature_contribution.csv")

    stats_df = paired_stats(by_day)
    stats_df.to_csv(OUT / "comparison_stats.csv", index=False, encoding="utf-8-sig")
    print(stats_df.to_string(index=False))

    agg = group_contrib(contrib)
    agg.to_csv(OUT / "feature_contribution_groups.csv", index=False, encoding="utf-8-sig")
    print()
    print(agg.to_string(index=False))
    plot_groups(agg)

    # 预测区间与覆盖率（辅助诊断）
    for name in ["huber", "mae"]:
        e = preds[f"pred_{name}"] - preds["lmp_dam_usd_mwh"]
        print(f"{name}: bias={e.mean():.3f}  MAE={e.abs().mean():.3f}  "
              f"underpred_share={(e < 0).mean():.3f}")


if __name__ == "__main__":
    main()
