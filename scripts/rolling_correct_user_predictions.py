#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""对用户提供的 10-20~11-20 逐小时预测做 7 日滚动残差校正。

输入：data_raw/panel/10月20日至11月20日_逐小时预测(1).xlsx
真实值：面板回归-最终确定版本.fixed_2026-11-20.csv 的 lmp_dam_usd_mwh
输出：outputs/catboost_rolling/rolling_corrected_10-20_to_11-20.xlsx / .csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data_raw" / "panel" / "10月20日至11月20日_逐小时预测(1).xlsx"
PANEL = ROOT / "data_raw" / "panel" / "面板回归-最终确定版本.fixed_2026-11-20.csv"
OUT = ROOT / "outputs" / "catboost_rolling"
T = "lmp_dam_usd_mwh"
MODELS = ["原三模型均权", "CatBoost DA", "两路 50/50 融合"]
K = 7


def main() -> None:
    d = pd.read_excel(SRC)
    d["utc"] = pd.to_datetime(d["时间"], utc=True)
    d["day"] = d["utc"].dt.tz_convert("America/Los_Angeles").dt.date

    panel = pd.read_csv(PANEL)
    panel["utc"] = pd.to_datetime(panel["interval_start_local"], utc=True)
    m = d.merge(panel[["utc", T]], on="utc", how="left", validate="one_to_one")
    assert m[T].notna().all(), "真实值有缺失"

    days = sorted(m["day"].unique())
    out = m[["时间", "day", T]].copy()
    daily_rows = []
    summary_rows = []
    for col in MODELS:
        res = m.groupby("day").apply(lambda x: float(np.mean(x[T] - x[col])), include_groups=False)
        corr = {D: (float(np.mean([res[x] for x in days if x < D][-K:]))
                    if any(x < D for x in days) else 0.0) for D in days}
        out[f"{col}_原始"] = m[col].values
        out[f"{col}_校正量"] = m["day"].map(corr).values
        out[f"{col}_校正后"] = m[col].values + out[f"{col}_校正量"].values
        out[f"{col}_误差_原始"] = m[col].values - m[T].values
        out[f"{col}_误差_校正后"] = out[f"{col}_校正后"].values - m[T].values

        for suffix in ["原始", "校正后"]:
            c = f"{col}_{suffix}"
            daily = m.assign(p=out[c].values).groupby("day").apply(
                lambda x: float(np.sqrt(np.mean((x.p - x[T]) ** 2))), include_groups=False)
            for day, val in daily.items():
                daily_rows.append({"日期": day, "模型": col, "版本": suffix, "日RMSE": float(val)})
            summary_rows.append({
                "模型": col, "版本": suffix,
                "日均RMSE": daily.mean(), "日中位RMSE": daily.median(),
                "pooled_RMSE": float(np.sqrt(np.mean((out[c].values - m[T].values) ** 2))),
                "MAE": float(np.mean(np.abs(out[c].values - m[T].values))),
                "偏差": float(np.mean(out[c].values - m[T].values)),
            })
    daily_df = pd.DataFrame(daily_rows)
    summary = pd.DataFrame(summary_rows)

    # 每天胜者（校正后）
    cal_cols = [f"{c}_校正后" for c in MODELS]
    daily = out.groupby("day").apply(
        lambda x: pd.Series({c: float(np.sqrt(np.mean((x[c] - x[T]) ** 2))) for c in cal_cols}),
        include_groups=False)
    daily.columns = [c.replace("_校正后", "") for c in daily.columns]
    num_cols = list(daily.columns)
    daily["胜者"] = daily[num_cols].idxmin(axis=1)
    daily["最小日RMSE"] = daily[num_cols].min(axis=1)
    daily = daily.reset_index()

    with pd.ExcelWriter(OUT / "rolling_corrected_10-20_to_11-20.xlsx", engine="openpyxl") as w:
        out.to_excel(w, sheet_name="逐小时校正", index=False)
        summary.to_excel(w, sheet_name="汇总", index=False)
        daily.to_excel(w, sheet_name="逐日", index=False)
        daily_df.to_excel(w, sheet_name="逐日长表", index=False)
    out.to_csv(OUT / "rolling_corrected_10-20_to_11-20.csv", index=False, encoding="utf-8-sig")

    # 图：日 RMSE 原始 vs 校正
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
    colors = {"原三模型均权": "#9467bd", "CatBoost DA": "#1f77b4", "两路 50/50 融合": "#d62728"}
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for c in MODELS:
        s = daily_df[daily_df["模型"] == c]
        raw = s[s["版本"] == "原始"].set_index("日期")["日RMSE"]
        cal = s[s["版本"] == "校正后"].set_index("日期")["日RMSE"]
        ax.plot(pd.to_datetime(raw.index), raw.values, lw=0.9, ls="--", alpha=0.4, color=colors[c])
        ax.plot(pd.to_datetime(cal.index), cal.values, lw=1.8, color=colors[c], label=f"{c} 校正后")
    ax.set_title("10-20 ~ 11-20 日 RMSE：虚线=原始，实线=7 日滚动校正后")
    ax.set_ylabel("日 RMSE（USD/MWh）"); ax.set_xlabel("运行日")
    ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fig_rolling_corrected_user.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(summary.round(4).to_string(index=False))
    print("\n逐日胜者统计：")
    print(daily["胜者"].value_counts().to_string())
    print("\nsaved", OUT / "rolling_corrected_10-20_to_11-20.xlsx")


if __name__ == "__main__":
    main()
