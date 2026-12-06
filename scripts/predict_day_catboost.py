#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""单日严格样本外预测：训练到 target_day - 1，预测 target_day，再与真实值对比。

用法：
  python scripts/predict_day_catboost.py --target-day 2026-11-19
  python scripts/predict_day_catboost.py --target-day 2026-11-20
"""
from __future__ import annotations

import argparse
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-day", default="2026-11-19")
    ap.add_argument("--cal-days", type=int, default=7)
    args = ap.parse_args()
    target = pd.Timestamp(args.target_day).date()
    from catboost import CatBoostRegressor, Pool

    df = load_panel(PANEL)
    df = df[df["operating_day"] <= target].copy()
    print("panel through", df.operating_day.max(), "rows", len(df))

    def fit_predict(day):
        tr = df[df["operating_day"] < day]
        te = df[df["operating_day"] == day]
        m = CatBoostRegressor(loss_function="MAE", **DEFAULT_PARAMS)
        m.fit(tr[FEATURES], tr[TARGET], cat_features=CAT_FEATURES)
        p = m.predict(Pool(te[FEATURES], cat_features=CAT_FEATURES))
        return te, p

    # 校准用的过去 N 天：目标日前 N 天
    cal_days = [target - pd.Timedelta(days=i) for i in range(args.cal_days, 0, -1)]
    cal_days = [d.date() if hasattr(d, "date") else d for d in cal_days]
    residuals = []
    for d in cal_days:
        te, p = fit_predict(d)
        r = float(np.mean(te[TARGET].values - p))
        residuals.append(r)
        print("cal day", d, "residual", round(r, 3))
    c = float(np.mean(residuals))
    print("calibration c =", round(c, 3))

    te, p = fit_predict(target)
    out = te[["operating_day", "hour_ending", "interval_start_local", TARGET]].copy()
    out["pred_raw"] = p
    out["pred_cal"] = p + c
    out["err_raw"] = out["pred_raw"] - out[TARGET]
    out["err_cal"] = out["pred_cal"] - out[TARGET]

    for name in ["raw", "cal"]:
        e = out[f"err_{name}"]
        print(f"{target} {name}: RMSE {np.sqrt(np.mean(e**2)):.3f} MAE {e.abs().mean():.3f} bias {e.mean():.3f}")

    out.to_csv(OUT / f"prediction_{target}.csv", index=False, encoding="utf-8-sig")
    print(out[["hour_ending", "interval_start_local", TARGET, "pred_raw", "pred_cal",
               "err_raw", "err_cal"]].round(3).to_string(index=False))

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
    x = np.arange(1, len(out) + 1)
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.plot(x, out[TARGET], color="black", lw=2.2, marker="o", ms=4, label="真实 LMP")
    ax.plot(x, out["pred_raw"], color="#1f77b4", lw=1.6, marker="s", ms=3, label="CatBoost 原始")
    ax.plot(x, out["pred_cal"], color="#d62728", lw=1.6, marker="^", ms=3, label="7 日校准")
    ax.axhline(0, color="gray", lw=0.8, ls="--")
    ax.set_xticks(x); ax.set_xticklabels(out["hour_ending"], fontsize=8)
    ax.set_xlabel("hour_ending"); ax.set_ylabel("USD/MWh")
    ax.set_title(f"{target} SP15 DA LMP：CatBoost 预测 vs 真实（训练至前一天）")
    ax.grid(alpha=0.25); ax.legend(frameon=False)
    fig.savefig(OUT / f"fig_prediction_{target}.png", dpi=150, bbox_inches="tight")
    print("saved", OUT / f"prediction_{target}.csv", "and", OUT / f"fig_prediction_{target}.png")


if __name__ == "__main__":
    main()
