#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""影子模型现有特征：相关性 / 因子分析 / 消融。

三块：
  1) 静态分析：Pearson/Spearman、VIF、PCA、互信息、日内/日间去均值相关
  2) 模型重要性：CatBoost PredictionValuesChange + SHAP（抽样）
  3) 消融：逐日滚动（扩展窗口 2026-09-01 起），测试 2026-11-03~12-02，
     单种子 70% CatBoost + 30% LGB，与影子模型同口径

用法：
  python scripts/feature_analysis_shadow.py
  python scripts/feature_analysis_shadow.py --test-start 2026-11-03 --test-end 2026-12-02
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from lightgbm import LGBMRegressor
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_regression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data_raw" / "panel" / "面板回归-最终确定版本 (2)(2).csv"
OUT = ROOT / "outputs" / "feature_analysis"
TIME = "interval_start_local"
TARGET = "lmp_dam_usd_mwh"
LA = ZoneInfo("America/Los_Angeles")
TRAIN_START = "2026-09-01"

CAT_MAIN = dict(iterations=600, depth=4, learning_rate=0.08, l2_leaf_reg=3, rsm=1.0,
                loss_function="RMSE", random_seed=42, verbose=0, thread_count=2,
                allow_writing_files=False)
LGB_MAIN = dict(objective="regression", n_estimators=200, learning_rate=0.05, max_depth=3,
                num_leaves=8, min_child_samples=20, random_state=42, n_jobs=2,
                deterministic=True, force_col_wise=True, verbosity=-1)

SHORT = {
    "hour_ending": "HE", "month": "month", "day": "day", "weekday": "weekday",
    "is_weekend": "weekend", "is_holiday": "holiday",
    "load_2da_mw": "load_2da", "load_7da_mw": "load_7da",
    "solar_dam_mw": "solar", "wind_dam_mw": "wind",
    "renewable_dam_mw": "renewable", "residual_load_2da_mw": "residual",
    "timestamp_unix_s": "trend",
}


def load_frame() -> tuple[pd.DataFrame, list[str], np.ndarray]:
    panel = pd.read_csv(PANEL, encoding="utf-8-sig")
    local = pd.to_datetime(panel[TIME], utc=True).dt.tz_convert(LA)
    numeric = panel.drop(columns=[TIME]).apply(pd.to_numeric, errors="coerce")
    numeric["timestamp_unix_s"] = local.map(lambda t: np.nan if pd.isna(t) else int(t.timestamp()))
    numeric["operating_day"] = local.dt.strftime("%Y-%m-%d")
    feats = [c for c in numeric.columns if c not in (TARGET, "operating_day")]
    return numeric, feats, local.dt.strftime("%Y-%m-%d").to_numpy()


def static_analysis(df: pd.DataFrame, feats: list[str]) -> None:
    y = df[TARGET]
    X = df[feats]

    # 1) 相关矩阵
    pear = X.assign(**{TARGET: y}).corr(method="pearson")
    spear = X.assign(**{TARGET: y}).corr(method="spearman")
    pear.rename(index=SHORT, columns=SHORT).to_csv(OUT / "corr_pearson.csv", encoding="utf-8-sig")
    spear.rename(index=SHORT, columns=SHORT).to_csv(OUT / "corr_spearman.csv", encoding="utf-8-sig")

    # 2) 与目标的三种相关：全体 / 去掉小时均值 / 去掉日均值
    within_hour = X - X.groupby(df["hour_ending"]).transform("mean")
    y_within_hour = y - y.groupby(df["hour_ending"]).transform("mean")
    within_day = X - X.groupby(df["operating_day"]).transform("mean")
    y_within_day = y - y.groupby(df["operating_day"]).transform("mean")

    rows = []
    for c in feats:
        rows.append({
            "feature": SHORT[c],
            "pearson": float(np.corrcoef(X[c], y)[0, 1]),
            "spearman": float(pd.Series(X[c]).corr(pd.Series(y), method="spearman")),
            "pearson_within_hour": float(np.corrcoef(within_hour[c], y_within_hour)[0, 1]),
            "pearson_within_day": float(np.corrcoef(within_day[c], y_within_day)[0, 1]),
        })
    tcorr = pd.DataFrame(rows)

    # 互信息（非线性）
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
    mi = mutual_info_regression(X[ok], y[ok], random_state=42)
    tcorr = tcorr.merge(pd.DataFrame({"feature": [SHORT[c] for c in feats], "mutual_info": mi}),
                        on="feature")
    tcorr = tcorr.sort_values("mutual_info", ascending=False)
    tcorr.round(4).to_csv(OUT / "target_corr.csv", index=False, encoding="utf-8-sig")

    # 3) VIF
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    Xc = X.astype(float).copy()
    Xc = Xc.replace([np.inf, -np.inf], np.nan).fillna(Xc.mean())
    Xc = Xc.loc[:, Xc.std() > 0]
    with np.errstate(all="ignore"):
        vifs = [variance_inflation_factor(Xc.values, i) for i in range(Xc.shape[1])]
    vif = pd.DataFrame({"feature": [SHORT[c] for c in Xc.columns],
                        "VIF": [float(v) for v in vifs]}).sort_values("VIF", ascending=False)
    vif.round(2).to_csv(OUT / "vif.csv", index=False, encoding="utf-8-sig")

    # 4) PCA
    Z = StandardScaler().fit_transform(Xc.values)
    pca = PCA().fit(Z)
    ev = pca.explained_variance_ratio_
    pca_tab = pd.DataFrame({"component": [f"PC{i+1}" for i in range(len(ev))],
                            "explained_var": ev, "cumulative": np.cumsum(ev)})
    pca_tab.round(4).to_csv(OUT / "pca_explained.csv", index=False, encoding="utf-8-sig")
    load = pd.DataFrame(pca.components_[:4].T, index=[SHORT[c] for c in Xc.columns],
                        columns=[f"PC{i+1}" for i in range(4)])
    load.round(3).to_csv(OUT / "pca_loadings.csv", encoding="utf-8-sig")

    # 5) 日级相关（水平关系）
    daily = df.groupby("operating_day").agg({TARGET: "mean", **{c: "mean" for c in feats}})
    drows = []
    for c in feats:
        drows.append({"feature": SHORT[c],
                      "daily_corr": float(np.corrcoef(daily[c], daily[TARGET])[0, 1])})
    pd.DataFrame(drows).sort_values("daily_corr", key=lambda s: s.abs(), ascending=False) \
        .round(4).to_csv(OUT / "daily_level_corr.csv", index=False, encoding="utf-8-sig")

    print("\n[factors] 特征与目标相关（按互信息排序，前 10）")
    print(tcorr.head(10).round(3).to_string(index=False))
    print("\n[VIF] 前 8")
    print(vif.head(8).round(2).to_string(index=False))
    print("\n[PCA] 前 5 个主成分解释比例")
    print(pca_tab.head(5).round(3).to_string(index=False))
    print("\n[日级] 日均值与日均价的相关系数")
    print(pd.read_csv(OUT / "daily_level_corr.csv").round(3).to_string(index=False))


def importance_analysis(df: pd.DataFrame, feats: list[str]) -> None:
    train = df[np.isfinite(df[feats + [TARGET]]).all(axis=1)]
    X, y = train[feats], train[TARGET]
    model = CatBoostRegressor(**CAT_MAIN).fit(X, y)
    imp = pd.DataFrame({"feature": [SHORT[c] for c in feats],
                        "importance": model.get_feature_importance()}).sort_values(
        "importance", ascending=False)
    imp.round(3).to_csv(OUT / "catboost_importance.csv", index=False, encoding="utf-8-sig")

    pool = Pool(X.sample(min(400, len(X)), random_state=42), y.loc[X.sample(min(400, len(X)), random_state=42).index])
    shap = model.get_feature_importance(pool, type="ShapValues")
    shap_mean = np.abs(shap[:, :-1]).mean(axis=0)
    pd.DataFrame({"feature": [SHORT[c] for c in feats], "mean_abs_shap": shap_mean}) \
        .sort_values("mean_abs_shap", ascending=False) \
        .round(4).to_csv(OUT / "catboost_shap.csv", index=False, encoding="utf-8-sig")

    print("\n[importance] CatBoost PredictionValuesChange（前 10）")
    print(imp.head(10).round(3).to_string(index=False))
    print("[SHAP] 平均 |SHAP|（前 10）")
    print(pd.read_csv(OUT / "catboost_shap.csv").head(10).round(3).to_string(index=False))


ARMS = {
    "base": [],
    "no_trend": ["timestamp_unix_s"],
    "no_load7da": ["load_7da_mw"],
    "no_renewable": ["renewable_dam_mw"],
    "no_residual": ["residual_load_2da_mw"],
    "no_solarwind": ["solar_dam_mw", "wind_dam_mw"],
    "no_monthday": ["month", "day"],
    "no_load7da_renewable": ["load_7da_mw", "renewable_dam_mw"],
    "slim9": ["load_7da_mw", "renewable_dam_mw", "month", "day"],
}


def run_ablation(df: pd.DataFrame, feats: list[str], test_start: str, test_end: str) -> None:
    days = df["operating_day"].to_numpy()
    test_days = sorted(d for d in pd.unique(days) if test_start <= d <= test_end)
    rows = []
    for di, D in enumerate(test_days, 1):
        test_mask = (days == D)
        for arm, drop in ARMS.items():
            fs = [f for f in feats if f not in drop]
            train_mask = (days >= TRAIN_START) & (days < D) & np.isfinite(df[fs + [TARGET]]).all(axis=1)
            test_ok = test_mask & np.isfinite(df[fs]).all(axis=1)
            train, test = df[train_mask], df[test_ok]
            with threadpool_limits(limits=1, user_api="blas"):
                c = CatBoostRegressor(**CAT_MAIN).fit(train[fs], train[TARGET]).predict(test[fs])
                l = LGBMRegressor(**LGB_MAIN).fit(train[fs], train[TARGET]).predict(test[fs])
            pred = 0.7 * c + 0.3 * l
            for he, a, p in zip(test["hour_ending"].astype(int), test[TARGET], pred):
                rows.append({"operating_day": D, "hour_ending": int(he), "arm": arm,
                             "actual": float(a), "pred": float(p)})
        print(f"  [{di}/{len(test_days)}] {D}")

    h = pd.DataFrame(rows)
    h["err"] = h.pred - h.actual
    daily = (h.groupby(["arm", "operating_day"])
             .apply(lambda g: pd.Series({"rmse": float(np.sqrt((g.err ** 2).mean())),
                                         "mae": float(g.err.abs().mean()),
                                         "bias": float(g.err.mean())}), include_groups=False)
             .reset_index())
    summ = []
    for arm in ARMS:
        g = h[h.arm == arm]
        d = daily[daily.arm == arm]
        summ.append({"arm": arm, "drop": ",".join(SHORT[x] for x in ARMS[arm]) or "-",
                     "n_features": len(feats) - len(ARMS[arm]),
                     "daily_rmse_mean": d.rmse.mean(), "daily_rmse_median": d.rmse.median(),
                     "daily_rmse_worst": d.rmse.max(),
                     "pooled_rmse": float(np.sqrt((g.err ** 2).mean())),
                     "mae": float(g.err.abs().mean()), "bias": float(g.err.mean())})
    summ = pd.DataFrame(summ).sort_values("daily_rmse_mean")
    base = daily[daily.arm == "base"].set_index("operating_day").rmse
    summ["vs_base"] = summ.daily_rmse_mean - float(base.mean())
    summ["wins_vs_base"] = [
        int((daily[daily.arm == a].set_index("operating_day").rmse < base).sum()) for a in summ.arm]

    h.to_csv(OUT / f"ablation_hourly_{test_start}_to_{test_end}.csv", index=False, encoding="utf-8-sig")
    daily.to_csv(OUT / f"ablation_daily_{test_start}_to_{test_end}.csv", index=False, encoding="utf-8-sig")
    summ.round(4).to_csv(OUT / f"ablation_summary_{test_start}_to_{test_end}.csv",
                         index=False, encoding="utf-8-sig")
    print("\n[ablation] 日均 RMSE（单种子 70/30，滚动）")
    print(summ.round(3).to_string(index=False))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-start", default="2026-11-03")
    ap.add_argument("--test-end", default="2026-12-02")
    ap.add_argument("--skip-ablation", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    df, feats, _ = load_frame()
    print(f"panel {df.shape}  features {len(feats)}  target non-null {df[TARGET].notna().sum()}")
    static_analysis(df, feats)
    importance_analysis(df, feats)
    if not args.skip_ablation:
        run_ablation(df, feats, args.test_start, args.test_end)
    print(f"\nwritten {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
