#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""滚动残差校准 + 汇总（原始 vs 校准）。

校准口径（严格 as-of）：
  对运行日 D，用 D-1 及更早的已实现 DA LMP（D-1 的日前价在 D-2 13:00 已出清，
  早于 D-1 10:00 截止）计算最近 k 天的日均残差 mean(actual - pred)，
  加到 D 的预测上。k=7，至少需要 1 天历史；测试期第一天自动退化为不校准。

输入
  outputs/catboost_rolling/predictions_backtest.csv          （huber, mae）
  outputs/catboost_rolling_rmse/predictions_backtest.csv     （rmse，可选）
输出（写回 outputs/catboost_rolling/）
  predictions_calibrated.csv
  calibration_detail.csv
  metrics_summary_all.csv
  metrics_by_day_all.csv
  fig_daily_rmse_calibrated.png
  fig_error_by_hour_calibrated.png
  fig_sample_day_calibrated.png
  comparison_calibrated.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from train_catboost_rolling import TARGET, naive_benchmarks, load_panel  # noqa: E402

MAIN = ROOT / "outputs" / "catboost_rolling"
RMSE_DIR = ROOT / "outputs" / "catboost_rolling_rmse"
K = 7          # 校准回看天数
MIN_LAG = 1    # D-1 的日前价在 D-2 13:00 已出清，截止时已知


def load_predictions() -> pd.DataFrame:
    main = pd.read_csv(MAIN / "predictions_backtest.csv")
    if (RMSE_DIR / "predictions_backtest.csv").exists():
        r = pd.read_csv(RMSE_DIR / "predictions_backtest.csv")
        if set(r["operating_day"]) != set(main["operating_day"]):
            raise ValueError("RMSE 对照与主回测的测试日期不一致，先重跑对齐的区间")
        main = main.merge(
            r[["operating_day", "hour_ending", "pred_rmse"]],
            on=["operating_day", "hour_ending"], how="outer", validate="one_to_one",
        )
        if main["pred_rmse"].isna().any():
            raise ValueError("pred_rmse 存在缺失，检查 RMSE 回测是否完整")
    # 统一成 date，才能和 naive_benchmarks 的键对齐
    main["operating_day"] = pd.to_datetime(main["operating_day"]).dt.date
    return main


def calibrate(preds: pd.DataFrame, k: int = K, min_lag: int = MIN_LAG):
    preds = preds.copy()
    preds["day"] = pd.to_datetime(preds["operating_day"])
    days = sorted(preds["day"].unique())
    loss_names = [c[len("pred_"):] for c in preds.columns if c.startswith("pred_") and not c.endswith("_cal")]
    if preds[TARGET].isna().any():
        raise ValueError("目标列存在缺失：先剔除未结算日，再做校准")
    for name in loss_names:
        if preds[f"pred_{name}"].isna().any():
            raise ValueError(f"pred_{name} 存在缺失，不能做校准")

    detail = []
    for name in loss_names:
        daily_res = preds.groupby("day").apply(
            lambda d: float(np.mean(d[TARGET] - d[f"pred_{name}"])), include_groups=False
        )
        corr = []
        for D in days:
            hist = [daily_res[d] for d in days if d < D and (D - d).days >= min_lag][-k:]
            c = float(np.mean(hist)) if hist else 0.0
            corr.append((D, c, len(hist)))
        cmap = {d: c for d, c, _ in corr}
        preds[f"pred_{name}_cal"] = preds[f"pred_{name}"] + preds["day"].map(cmap)
        for d, c, n in corr:
            detail.append({"operating_day": d.date(), "model": name, "correction": c, "n_history_days": n})
    return preds, pd.DataFrame(detail)


def metrics(preds: pd.DataFrame, naive: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    m = preds.merge(
        naive[["operating_day", "local_hour", "naive_lag1", "naive_lag7"]],
        on=["operating_day", "local_hour"], how="left",
    ).drop_duplicates(subset=["operating_day", "hour_ending"]).reset_index(drop=True)

    cols = [c for c in m.columns if c.startswith("pred_")] + ["naive_lag1", "naive_lag7"]
    rows = []
    for col in cols:
        sub = m.dropna(subset=[col, TARGET])
        if sub.empty:
            continue
        dr = sub.groupby("operating_day").apply(
            lambda d: float(np.sqrt(np.mean((d[col] - d[TARGET]) ** 2))), include_groups=False
        )
        da = sub.groupby("operating_day").apply(
            lambda d: float(np.mean(np.abs(d[col] - d[TARGET]))), include_groups=False
        )
        rows.append({
            "model": col.replace("pred_", ""),
            "n_days": int(dr.size),
            "n_hours": int(len(sub)),
            "mean_daily_rmse": float(dr.mean()),
            "median_daily_rmse": float(dr.median()),
            "std_daily_rmse": float(dr.std(ddof=1)),
            "p90_daily_rmse": float(dr.quantile(0.90)),
            "max_daily_rmse": float(dr.max()),
            "pooled_rmse": float(np.sqrt(np.mean((sub[col] - sub[TARGET]) ** 2))),
            "mean_daily_mae": float(da.mean()),
            "pooled_mae": float(np.mean(np.abs(sub[col] - sub[TARGET]))),
            "bias_mean": float(np.mean(sub[col] - sub[TARGET])),
        })
    summary = pd.DataFrame(rows).sort_values("mean_daily_rmse").reset_index(drop=True)

    by_day = pd.DataFrame({"operating_day": sorted(m["operating_day"].unique())})
    for col in cols:
        name = col[len("pred_"):] if col.startswith("pred_") else col
        by_day[f"rmse_{name}"] = (
            m.dropna(subset=[col]).groupby("operating_day")
            .apply(lambda d: float(np.sqrt(np.mean((d[col] - d[TARGET]) ** 2))), include_groups=False)
            .reindex(by_day["operating_day"]).values
        )
    return summary, by_day


def paired(by_day: pd.DataFrame, a: str = "rmse_huber_cal", b: str = "rmse_mae_cal") -> pd.DataFrame:
    d = by_day.dropna(subset=[a, b])
    diff = d[a] - d[b]
    rng = np.random.default_rng(42)
    boot = rng.choice(diff.values, size=(5000, len(diff)), replace=True).mean(axis=1)
    t, p = stats.ttest_rel(d[a], d[b])
    return pd.DataFrame([
        ("n_days", len(d)), ("mean_a", d[a].mean()), ("mean_b", d[b].mean()),
        ("mean_diff_a_minus_b", diff.mean()), ("median_diff", diff.median()),
        ("ci95_low", np.quantile(boot, 0.025)), ("ci95_high", np.quantile(boot, 0.975)),
        ("a_better_days", int((diff < 0).sum())), ("b_better_days", int((diff > 0).sum())),
        ("paired_t", float(t)), ("paired_p", float(p)),
    ], columns=["stat", "value"])


def figures(preds, by_day, summary, outdir: Path) -> None:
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

    base_colors = {"mae": "#d62728", "huber": "#1f77b4", "rmse": "#2ca02c"}
    x = pd.to_datetime(by_day["operating_day"])

    # 1) 日 RMSE：原始（虚线淡）vs 校准（实线）
    models = [m for m in ["mae", "huber", "rmse"] if f"rmse_{m}" in by_day]
    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    for m in models:
        c = base_colors[m]
        ax.plot(x, by_day[f"rmse_{m}"], lw=1.0, ls="--", alpha=0.35, color=c)
        if f"rmse_{m}_cal" in by_day:
            ax.plot(x, by_day[f"rmse_{m}_cal"], lw=1.9, color=c, label=f"{m.upper()} 校准后")
    if "rmse_naive_lag1" in by_day:
        ax.plot(x, by_day["rmse_naive_lag1"], lw=1.3, color="gray", alpha=0.8, label="naive D-1")
    ax.set_title("日 RMSE：原始（虚线）vs 滚动残差校准后（实线）")
    ax.set_ylabel("日 RMSE（USD/MWh）")
    ax.set_xlabel("运行日")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    fig.savefig(outdir / "fig_daily_rmse_calibrated.png")
    plt.close(fig)

    # 2) 分时段 RMSE（校准后）
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for m in models:
        col = f"pred_{m}_cal" if f"pred_{m}_cal" in preds else f"pred_{m}"
        g = preds.groupby("local_hour")
        v = g.apply(lambda d: np.sqrt(np.mean((d[col] - d[TARGET]) ** 2)), include_groups=False)
        ax.plot(v.index, v.values, marker="o", ms=3.5, lw=1.8, color=base_colors[m], label=m.upper())
    ax.set_title("分时段 RMSE（校准后，本地小时）")
    ax.set_xlabel("本地小时")
    ax.set_ylabel("RMSE（USD/MWh）")
    ax.set_xticks(range(0, 24, 2))
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.savefig(outdir / "fig_error_by_hour_calibrated.png")
    plt.close(fig)

    # 3) 样例日（校准后，最优模型；若最优是基准则退回 MAE 校准）
    model_rows = summary[summary["model"].str.startswith(("mae", "huber", "rmse"))]
    best = model_rows.iloc[0]["model"]
    col = f"pred_{best}_cal" if f"pred_{best}_cal" in preds else f"pred_{best}"
    base = best.replace("_cal", "")
    dr = by_day[f"rmse_{best}"]
    day = by_day.iloc[(dr - dr.median()).abs().argsort()[:1]]["operating_day"].iloc[0]
    day_df = preds[preds["operating_day"] == day].sort_values("local_hour")
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    ax.plot(day_df["local_hour"], day_df[TARGET], color="black", lw=2.4, marker="o", ms=4, label="实际")
    for m in models:
        c = base_colors[m]
        ax.plot(day_df["local_hour"], day_df[f"pred_{m}"], color=c, lw=1.1, ls="--", alpha=0.45,
                label=f"{m.upper()} 原始")
        ax.plot(day_df["local_hour"], day_df[f"pred_{m}_cal"], color=c, lw=1.9, marker="s", ms=3,
                label=f"{m.upper()} 校准")
    ax.set_title(f"样例运行日 {day}：实际 vs 预测")
    ax.set_xlabel("本地小时")
    ax.set_ylabel("DA LMP（USD/MWh）")
    ax.set_xticks(range(0, 24, 2))
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=2, fontsize=8)
    fig.savefig(outdir / "fig_sample_day_calibrated.png")
    plt.close(fig)


def main() -> None:
    preds = load_predictions()
    preds, detail = calibrate(preds)
    df = load_panel(ROOT / "data_raw" / "panel" / "panel_exogenous_da_2024_2026_processed.csv")
    naive = naive_benchmarks(df)
    summary, by_day = metrics(preds, naive)

    preds.drop(columns=["day"]).to_csv(MAIN / "predictions_calibrated.csv", index=False, encoding="utf-8-sig")
    detail.to_csv(MAIN / "calibration_detail.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(MAIN / "metrics_summary_all.csv", index=False, encoding="utf-8-sig")
    by_day.to_csv(MAIN / "metrics_by_day_all.csv", index=False, encoding="utf-8-sig")

    cmp_rows = []
    for a, b in [
        ("rmse_huber_cal", "rmse_mae_cal"),
        ("rmse_rmse_cal", "rmse_mae_cal"),
        ("rmse_huber", "rmse_mae"),
        ("rmse_rmse", "rmse_mae"),
        ("rmse_mae_cal", "rmse_naive_lag1"),
    ]:
        if a in by_day and b in by_day:
            p = paired(by_day, a, b)
            p.insert(0, "comparison", f"{a} vs {b}")
            cmp_rows.append(p)
    pd.concat(cmp_rows).to_csv(MAIN / "comparison_calibrated.csv", index=False, encoding="utf-8-sig")

    figures(preds, by_day, summary, MAIN)
    print(summary.to_string(index=False))
    print()
    print(pd.concat(cmp_rows).to_string(index=False))


if __name__ == "__main__":
    main()
