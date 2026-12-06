#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SP15 日前电价：CatBoost 滚动逐日重训（Huber vs MAE）

协议
----
- 数据：data_raw/panel/panel_exogenous_da_2024_2026_processed.csv
- 目标：lmp_dam_usd_mwh（缺失行丢弃）
- 纯外生特征：负荷预测（2DA/7DA）、SP15 风光 DAM 预测、残余负荷、日历
  * 不使用任何 D 日或 D-1 下午之后的实际值
  * 不使用价格滞后项（“纯外生”口径；滞后价格可作为下一步消融）
- 滚动：对每个测试日 D，用 operating_day < D 的全部历史训练，只预测 D；
  逐日重训（expanding window）
- 损失：MAE / Huber(delta=10)
- 评价：官方日 RMSE
    RMSE_d = sqrt( mean_t (pred_dt - y_dt)^2 )
  报告日 RMSE 的均值/中位数、合并 RMSE、MAE；线上相对分无法离线复现

输出
----
outputs/catboost_rolling/
  predictions_backtest.csv
  metrics_summary.csv
  metrics_by_day.csv
  feature_contribution.csv
  fig_daily_rmse.png
  fig_feature_contribution.png
  fig_error_by_hour.png
  fig_sample_day.png
  README.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PANEL = PROJECT_ROOT / "data_raw" / "panel" / "panel_exogenous_da_2024_2026_processed.csv"
DEFAULT_OUT = PROJECT_ROOT / "outputs" / "catboost_rolling"

TARGET = "lmp_dam_usd_mwh"

# 只放截止前（加州 D-1 10:00）可得的变量；不含价格滞后
FEATURES = [
    "local_hour",
    "hour_sin",
    "hour_cos",
    "weekday",
    "is_weekend",
    "month",
    "doy_sin",
    "doy_cos",
    "is_holiday",
    "load_2da_mw",
    "load_7da_mw",
    "load_spread_mw",
    "solar_dam_mw",
    "wind_dam_mw",
    "residual_load_2da_mw",
    "ren_missing",
]
CAT_FEATURES = ["weekday", "month"]

WEATHER_SETS = {
    "core6": ["temperature_2m_c", "relative_humidity_2m_pct", "cloud_cover_pct",
              "shortwave_radiation_wm2", "wind_speed_10m_ms", "precipitation_mm"],
    "num11": ["temperature_2m_c", "relative_humidity_2m_pct", "apparent_temperature_c",
              "dew_point_2m_c", "precipitation_mm", "pressure_msl_hpa", "surface_pressure_hpa",
              "cloud_cover_pct", "wind_speed_10m_ms", "wind_gusts_10m_ms",
              "shortwave_radiation_wm2"],
    "all": ["temperature_2m_c", "relative_humidity_2m_pct", "apparent_temperature_c",
            "dew_point_2m_c", "precipitation_mm", "pressure_msl_hpa", "surface_pressure_hpa",
            "cloud_cover_pct", "wind_speed_10m_ms", "wind_gusts_10m_ms",
            "shortwave_radiation_wm2", "cdd_18c", "hdd_18c",
            "weather_source_native", "weather_lead_hours"],
    "final14": ["temperature_2m_c", "relative_humidity_2m_pct", "apparent_temperature_c",
                "dew_point_2m_c", "precipitation_mm", "pressure_msl_hpa", "surface_pressure_hpa",
                "cloud_cover_pct", "wind_speed_10m_ms", "wind_gusts_10m_ms",
                "shortwave_radiation_wm2", "cdd_18c", "hdd_18c",
                "weather_source_native"],
}

DEFAULT_PARAMS = dict(
    iterations=600,
    learning_rate=0.05,
    depth=6,
    # CatBoost 的 Huber 用 Newton 叶子估计，|残差|>delta 时 Hessian 为 0，
    # l2 太小会发散（实测 l2=3 时日 RMSE 达 46~86）。用 l2=20 稳定；
    # 为公平比较，MAE 也用同一正则。该选择只在 2026-10-06~10-19 上验证过。
    l2_leaf_reg=20.0,
    random_seed=42,
    thread_count=-1,
    verbose=False,
    allow_writing_files=False,
)

LOSSES = {
    "huber": "Huber:delta=10",
    "mae": "MAE",
    "rmse": "RMSE",
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_panel(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["dt_local"] = (
        pd.to_datetime(df["interval_start_local"], utc=True)
        .dt.tz_convert("America/Los_Angeles")
    )
    df["operating_day"] = df["dt_local"].dt.date
    df["local_hour"] = df["dt_local"].dt.hour
    df["day_of_year"] = df["dt_local"].dt.dayofyear

    df["hour_sin"] = np.sin(2 * np.pi * df["local_hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["local_hour"] / 24.0)
    df["doy_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365.25)

    df["load_spread_mw"] = df["load_2da_mw"] - df["load_7da_mw"]
    # 风光 DAM 源缺失（CAISO no_data）的小时；CatBoost 原生处理 NaN
    df["ren_missing"] = df["solar_dam_mw"].isna().astype(int)

    # 目标缺失的行直接丢弃
    before = len(df)
    df = df[df[TARGET].notna()].copy()
    if len(df) != before:
        log(f"丢弃目标缺失行 {before - len(df)}")

    df = df.sort_values(["dt_local"]).reset_index(drop=True)
    return df


def naive_benchmarks(df: pd.DataFrame) -> pd.DataFrame:
    """D-1 / D-7 同时段 LMP 朴素基准（仅用于报告对照）。"""
    prof = (
        df.groupby(["operating_day", "local_hour"], as_index=False)[TARGET].mean()
    )
    # 回拨日同一 local_hour 有两个值，取均值；仅影响 6 个 DST 日
    pivot = prof.pivot(index="operating_day", columns="local_hour", values=TARGET)
    pivot.index = pd.to_datetime(pivot.index)

    out = df[["operating_day", "local_hour", "dt_local", TARGET]].copy()
    idx = pd.to_datetime(out["operating_day"])
    for lag, name in [(1, "naive_lag1"), (7, "naive_lag7")]:
        vals = []
        for day, hour in zip(idx, out["local_hour"]):
            src = day - pd.Timedelta(days=lag)
            vals.append(pivot.at[src, hour] if src in pivot.index and hour in pivot.columns else np.nan)
        out[name] = vals
    return out


def daily_rmse(frame: pd.DataFrame, pred_col: str) -> pd.Series:
    g = frame.groupby("operating_day")
    return g.apply(
        lambda d: float(np.sqrt(np.mean((d[pred_col] - d[TARGET]) ** 2))),
        include_groups=False,
    )


def run_rolling(
    df: pd.DataFrame,
    test_start: str,
    test_end: str,
    losses: dict[str, str],
    params: dict,
) -> pd.DataFrame:
    days = sorted(df["operating_day"].unique())
    test_days = [d for d in days if pd.Timestamp(test_start).date() <= d <= pd.Timestamp(test_end).date()]
    if not test_days:
        raise SystemExit(f"测试区间 {test_start}~{test_end} 没有数据")

    log(f"滚动回测：{test_days[0]} ~ {test_days[-1]}，共 {len(test_days)} 天；损失 {list(losses)}")
    log(f"特征 {len(FEATURES)} 个：{FEATURES}")

    from catboost import CatBoostRegressor, Pool

    frames = []
    t0 = time.time()
    for i, day in enumerate(test_days, 1):
        tr = df[df["operating_day"] < day]
        te = df[df["operating_day"] == day]
        if len(tr) < 1000:
            continue

        Xtr, ytr = tr[FEATURES], tr[TARGET]
        Xte = te[FEATURES]
        preds = {}
        for name, loss in losses.items():
            model = CatBoostRegressor(loss_function=loss, **params)
            model.fit(Xtr, ytr, cat_features=CAT_FEATURES)
            preds[name] = model.predict(Pool(Xte, cat_features=CAT_FEATURES))

        part = te[["operating_day", "hour_ending", "local_hour", TARGET]].copy()
        for name in losses:
            part[f"pred_{name}"] = preds[name]
        frames.append(part)

        if i == 1 or i % 20 == 0 or i == len(test_days):
            elapsed = time.time() - t0
            log(f"  {i}/{len(test_days)} 天完成，累计 {elapsed/60:.1f} 分钟，训练行数 {len(tr)}")

    if not frames:
        raise RuntimeError("没有任何测试日完成预测")
    return pd.concat(frames, ignore_index=True)


def build_metrics(preds: pd.DataFrame, naive: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    merged = preds.merge(
        naive[["operating_day", "local_hour", "naive_lag1", "naive_lag7"]],
        on=["operating_day", "local_hour"],
        how="left",
    )
    # 回拨日同一 local_hour 会因 merge 产生重复：naive 在 prof 层已按均值聚合，
    # 但原始行键同样是 (day, hour) 重复，故先对 naive 去重
    merged = merged.drop_duplicates(subset=["operating_day", "hour_ending"]).reset_index(drop=True)

    pred_cols = [c for c in merged.columns if c.startswith("pred_")] + ["naive_lag1", "naive_lag7"]
    rows = []
    for col in pred_cols:
        sub = merged.dropna(subset=[col])
        if sub.empty:
            continue
        rmse_d = daily_rmse(sub, col)
        mae_d = sub.groupby("operating_day").apply(
            lambda d: float(np.mean(np.abs(d[col] - d[TARGET]))), include_groups=False
        )
        rows.append({
            "model": col.replace("pred_", ""),
            "n_days": int(rmse_d.size),
            "n_hours": int(len(sub)),
            "mean_daily_rmse": float(rmse_d.mean()),
            "median_daily_rmse": float(rmse_d.median()),
            "std_daily_rmse": float(rmse_d.std(ddof=1)),
            "p90_daily_rmse": float(rmse_d.quantile(0.90)),
            "max_daily_rmse": float(rmse_d.max()),
            "pooled_rmse": float(np.sqrt(np.mean((sub[col] - sub[TARGET]) ** 2))),
            "mean_daily_mae": float(mae_d.mean()),
            "pooled_mae": float(np.mean(np.abs(sub[col] - sub[TARGET]))),
            "bias_mean": float(np.mean(sub[col] - sub[TARGET])),
        })
    summary = pd.DataFrame(rows).sort_values("mean_daily_rmse").reset_index(drop=True)

    by_day = pd.DataFrame({"operating_day": sorted(merged["operating_day"].unique())})
    for col in pred_cols:
        name = col[len("pred_"):] if col.startswith("pred_") else col
        by_day[f"rmse_{name}"] = (
            daily_rmse(merged.dropna(subset=[col]), col)
            .reindex(by_day["operating_day"])
            .values
        )
    return summary, by_day


def feature_contribution(
    df: pd.DataFrame, losses: dict[str, str], params: dict, explain_start: str, explain_end: str
) -> pd.DataFrame:
    """用 explain_start 当天可用的模型（训练截止其前一天）解释整个回测区间。"""
    from catboost import CatBoostRegressor, Pool

    train_until = pd.Timestamp(explain_start).date()
    tr = df[df["operating_day"] < train_until]
    ex = df[(df["operating_day"] >= train_until) & (df["operating_day"] <= pd.Timestamp(explain_end).date())]
    if ex.empty:
        raise ValueError(f"解释区间 {explain_start}~{explain_end} 没有样本")
    log(f"贡献分析：训练至 {train_until}，解释 {ex['operating_day'].min()} ~ {ex['operating_day'].max()}（{len(ex)} 行）")

    out = pd.DataFrame({"feature": FEATURES})
    for name, loss in losses.items():
        model = CatBoostRegressor(loss_function=loss, **params)
        model.fit(tr[FEATURES], tr[TARGET], cat_features=CAT_FEATURES)
        sv = model.get_feature_importance(type="ShapValues", data=Pool(ex[FEATURES], cat_features=CAT_FEATURES))
        sv = np.asarray(sv)[:, :-1]  # 最后一列是基准值
        mean_abs = np.abs(sv).mean(axis=0)
        out[f"mean_abs_shap_{name}"] = mean_abs
        out[f"share_pct_{name}"] = 100.0 * mean_abs / mean_abs.sum()
        out[f"mean_shap_{name}"] = sv.mean(axis=0)
    first = next(iter(losses))
    out = out.sort_values(f"mean_abs_shap_{first}", ascending=False).reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    return out


def _setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    installed = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC"]:
        if cand in installed:
            plt.rcParams["font.sans-serif"] = [cand]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 130
    plt.rcParams["savefig.bbox"] = "tight"
    return plt


def make_figures(
    preds: pd.DataFrame, by_day: pd.DataFrame, contrib: pd.DataFrame, summary: pd.DataFrame, outdir: Path
) -> None:
    plt = _setup_matplotlib()
    loss_names = [c[len("pred_"):] for c in preds.columns if c.startswith("pred_")]
    palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
    colors = {name: palette[i % len(palette)] for i, name in enumerate(loss_names)}

    # 1) 日 RMSE 时间序列
    fig, ax = plt.subplots(figsize=(11, 4.2))
    x = pd.to_datetime(by_day["operating_day"])
    for name in loss_names:
        y = by_day[f"rmse_{name}"]
        ax.plot(x, y, lw=0.9, alpha=0.45, color=colors[name])
        ax.plot(x, y.rolling(14, min_periods=1).mean(), lw=2.2, color=colors[name],
                label=f"{name.upper()}（14 日均线）")
    ax.set_title("SP15 日前电价：滚动回测日 RMSE")
    ax.set_ylabel("日 RMSE（USD/MWh）")
    ax.set_xlabel("运行日")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.savefig(outdir / "fig_daily_rmse.png")
    plt.close(fig)

    # 2) 特征贡献（mean |SHAP|）
    first = loss_names[0]
    order = contrib.sort_values(f"mean_abs_shap_{first}", ascending=True)
    fig, axes = plt.subplots(1, len(loss_names), figsize=(6 * len(loss_names), 6.2), sharey=True, squeeze=False)
    for ax, name in zip(axes[0], loss_names):
        ax.barh(order["feature"], order[f"mean_abs_shap_{name}"], color=colors[name], alpha=0.85)
        ax.set_title(f"{name.upper()} 特征贡献（mean |SHAP|，USD/MWh）")
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle("CatBoost 特征贡献：回测样本", y=1.02)
    fig.savefig(outdir / "fig_feature_contribution.png")
    plt.close(fig)

    # 3) 分时段误差（本地小时）
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for name in loss_names:
        g = preds.groupby("local_hour")
        rmse_h = g.apply(lambda d: np.sqrt(np.mean((d[f"pred_{name}"] - d[TARGET]) ** 2)), include_groups=False)
        ax.plot(rmse_h.index, rmse_h.values, marker="o", ms=3.5, lw=1.8,
                color=colors[name], label=name.upper())
    ax.set_title("分时段 RMSE（本地小时，0 = 凌晨 0 点）")
    ax.set_xlabel("本地小时")
    ax.set_ylabel("RMSE（USD/MWh）")
    ax.set_xticks(range(0, 24, 2))
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.savefig(outdir / "fig_error_by_hour.png")
    plt.close(fig)

    # 4) 样例日：取最优模型日 RMSE 最接近中位数的一天
    best = summary.iloc[0]["model"]
    target_day = by_day.iloc[(by_day[f"rmse_{best}"] - by_day[f"rmse_{best}"].median()).abs().argsort()[:1]]["operating_day"].iloc[0]
    day_df = preds[preds["operating_day"] == target_day].sort_values("local_hour")
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    ax.plot(day_df["local_hour"], day_df[TARGET], color="black", lw=2.4, marker="o", ms=4, label="实际")
    for name in loss_names:
        ax.plot(day_df["local_hour"], day_df[f"pred_{name}"], color=colors[name], lw=1.8,
                marker="s", ms=3.5, alpha=0.85, label=name.upper())
    ax.set_title(f"样例运行日 {target_day}：实际 vs 预测")
    ax.set_xlabel("本地小时")
    ax.set_ylabel("DA LMP（USD/MWh）")
    ax.set_xticks(range(0, 24, 2))
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.savefig(outdir / "fig_sample_day.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--test-start", default="2026-10-20")
    ap.add_argument("--test-end", default="2026-11-18")
    ap.add_argument("--iterations", type=int, default=DEFAULT_PARAMS["iterations"])
    ap.add_argument("--learning-rate", type=float, default=DEFAULT_PARAMS["learning_rate"])
    ap.add_argument("--depth", type=int, default=DEFAULT_PARAMS["depth"])
    ap.add_argument("--quick-days", type=int, default=0,
                    help="只跑测试区间最后 N 天（调试用）")
    ap.add_argument("--losses", default="huber,mae",
                    help="逗号分隔：huber,mae,rmse")
    ap.add_argument("--weather", default="none", choices=["none", "core6", "num11", "all", "final14"],
                    help="追加的天气特征集")
    args = ap.parse_args()

    losses = {}
    for key in args.losses.split(","):
        key = key.strip()
        if key not in LOSSES:
            raise SystemExit(f"未知损失 {key}，可选 {list(LOSSES)}")
        losses[key] = LOSSES[key]

    if args.weather != "none":
        FEATURES.extend(WEATHER_SETS[args.weather])
        log(f"追加天气特征 {args.weather}: {WEATHER_SETS[args.weather]}")
    args.out.mkdir(parents=True, exist_ok=True)
    df = load_panel(args.panel)
    log(f"面板 {len(df)} 行 × {len(df.columns)} 列，{df['operating_day'].nunique()} 天")

    test_end = pd.Timestamp(args.test_end)
    test_start = pd.Timestamp(args.test_start)
    if args.quick_days:
        all_days = sorted(d for d in df["operating_day"].unique() if test_start.date() <= d <= test_end.date())
        if not all_days:
            raise SystemExit("测试区间没有数据")
        test_start = pd.Timestamp(all_days[-min(args.quick_days, len(all_days))])

    params = dict(DEFAULT_PARAMS)
    params.update(iterations=args.iterations, learning_rate=args.learning_rate, depth=args.depth)

    preds = run_rolling(df, str(test_start.date()), str(test_end.date()), losses, params)
    naive = naive_benchmarks(df)
    summary, by_day = build_metrics(preds, naive)

    # 先落盘回测结果，再做 SHAP；避免解释阶段出错时丢掉整轮回测
    preds.to_csv(args.out / "predictions_backtest.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(args.out / "metrics_summary.csv", index=False, encoding="utf-8-sig")
    by_day.to_csv(args.out / "metrics_by_day.csv", index=False, encoding="utf-8-sig")

    contrib = feature_contribution(
        df, losses, params, explain_start=str(test_start.date()), explain_end=str(test_end.date())
    )
    contrib.to_csv(args.out / "feature_contribution.csv", index=False, encoding="utf-8-sig")
    (args.out / "run_config.json").write_text(
        json.dumps({
            "panel": str(args.panel),
            "test_start": str(test_start.date()),
            "test_end": str(test_end.date()),
            "features": FEATURES,
            "cat_features": CAT_FEATURES,
            "losses": losses,
            "params": params,
            "target": TARGET,
            "naive_note": "lag1/lag7 为同时段 LMP 朴素基准；回拨日按 local_hour 均值聚合",
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    make_figures(preds, by_day, contrib, summary, args.out)

    log("完成。metrics_summary：")
    print(summary.to_string(index=False))
    log(f"输出目录 {args.out}")


if __name__ == "__main__":
    main()
