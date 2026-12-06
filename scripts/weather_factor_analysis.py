#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""天气特征因子分析 + 去冗余。

选择窗口：训练 < 2026-06-01；验证 2026-06-01 ~ 2026-10-19。
留出测试：2026-10-20 ~ 2026-11-18（只用于最终确认，不参与选特征）。

产出：
  weather_factor_analysis.csv    相关性/VIF/重要性/留一增益/决策
  weather_lofo.csv               留一消融明细
  weather_ablation_selected.csv  基线 vs 全天气 vs 精简集（留出测试）
  fig_weather_factor_analysis.png
  WEATHER_FACTOR_ANALYSIS.md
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

OUT = ROOT / "outputs" / "catboost_rolling"
CORE = ["temperature_2m_c", "relative_humidity_2m_pct", "apparent_temperature_c",
        "dew_point_2m_c", "precipitation_mm", "pressure_msl_hpa", "surface_pressure_hpa",
        "cloud_cover_pct", "wind_speed_10m_ms", "wind_gusts_10m_ms", "shortwave_radiation_wm2"]
DERIVED = ["cdd_18c", "hdd_18c"]
W = CORE + DERIVED
SEL_TRAIN_END = pd.Timestamp("2026-06-01").date()
SEL_VAL_END = pd.Timestamp("2026-10-19").date()
TEST_START = pd.Timestamp("2026-10-20").date()
TEST_END = pd.Timestamp("2026-11-18").date()


def daily_rmse(df: pd.DataFrame, pred: np.ndarray) -> float:
    d = pd.DataFrame({"day": df["operating_day"].values, "y": df[TARGET].values, "p": pred})
    return float(d.groupby("day").apply(lambda x: np.sqrt(np.mean((x.p - x.y) ** 2)), include_groups=False).mean())


def vif_table(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    from sklearn.linear_model import LinearRegression
    X = df[cols].to_numpy(float)
    rows = []
    for j, c in enumerate(cols):
        y = X[:, j]
        Z = np.delete(X, j, axis=1)
        r2 = LinearRegression().fit(Z, y).score(Z, y)
        rows.append({"feature": c, "R2_vs_others": r2, "VIF": 1.0 / max(1e-9, 1.0 - r2)})
    return pd.DataFrame(rows).sort_values("VIF", ascending=False)


def pca_table(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    Z = StandardScaler().fit_transform(df[cols].to_numpy(float))
    p = PCA(n_components=min(6, len(cols))).fit(Z)
    ev = pd.DataFrame({
        "component": [f"PC{i+1}" for i in range(len(p.explained_variance_ratio_))],
        "explained_var_pct": 100 * p.explained_variance_ratio_,
        "cumulative_pct": 100 * np.cumsum(p.explained_variance_ratio_),
    })
    load = pd.DataFrame(p.components_[:3].T, index=cols, columns=["PC1", "PC2", "PC3"])
    return ev, load.round(3)


def main() -> None:
    from catboost import CatBoostRegressor, Pool

    df = load_panel(ROOT / "data_raw" / "panel" / "panel_exogenous_da_2024_2026_processed.csv")
    # 云量轻微越界，按物理范围裁剪
    df["cloud_cover_pct"] = df["cloud_cover_pct"].clip(0, 100)

    sel_tr = df[df["operating_day"] < SEL_TRAIN_END]
    sel_va = df[(df["operating_day"] >= SEL_TRAIN_END) & (df["operating_day"] <= SEL_VAL_END)]
    test = df[(df["operating_day"] >= TEST_START) & (df["operating_day"] <= TEST_END)]
    print("selection train", len(sel_tr), "val", len(sel_va), "test", len(test))

    def fit_eval(feats, tr, va, seed=42):
        m = CatBoostRegressor(loss_function="MAE", **{**DEFAULT_PARAMS, "random_seed": seed})
        m.fit(tr[feats], tr[TARGET], cat_features=CAT_FEATURES)
        p = m.predict(Pool(va[feats], cat_features=CAT_FEATURES))
        return daily_rmse(va, p), p, m

    # 基线 / 全天气
    base_rmse, base_pred, base_model = fit_eval(FEATURES, sel_tr, sel_va)
    full_rmse, full_pred, full_model = fit_eval(FEATURES + W, sel_tr, sel_va)
    print("selection: baseline", round(base_rmse, 3), "full weather", round(full_rmse, 3))

    # 留一消融
    lofo_rows = []
    for f in W:
        r, _, _ = fit_eval(FEATURES + [x for x in W if x != f], sel_tr, sel_va)
        lofo_rows.append({"feature": f, "rmse_without": r, "gain_full_minus_without": r - full_rmse})
        print("LOFO", f, round(r, 3), "gain", round(r - full_rmse, 3))
    lofo = pd.DataFrame(lofo_rows).sort_values("gain_full_minus_without", ascending=False)
    lofo.to_csv(OUT / "weather_lofo.csv", index=False, encoding="utf-8-sig")

    # 重要性（全模型 PredictionValuesChange + SHAP mean|value|）
    imp = pd.DataFrame({"feature": FEATURES + W, "importance": full_model.get_feature_importance()})
    imp = imp[imp["feature"].isin(W)].set_index("feature")["importance"].rename("importance_pct")
    shap = full_model.get_feature_importance(
        type="ShapValues", data=Pool(sel_va[FEATURES + W], cat_features=CAT_FEATURES))
    shap = np.abs(np.asarray(shap)[:, :-1]).mean(axis=0)
    shap = pd.Series(shap, index=FEATURES + W)[W].rename("mean_abs_shap")

    vif = vif_table(sel_tr, W).set_index("feature")["VIF"]
    corr_lmp = sel_va[W + [TARGET]].corr()[TARGET].drop(TARGET).rename("corr_lmp")
    base_resid = sel_va[TARGET].to_numpy() - base_pred
    corr_resid = pd.Series({f: np.corrcoef(sel_va[f], base_resid)[0, 1] for f in W}).rename("corr_baseline_resid")

    table = pd.concat([imp, shap, vif, corr_lmp, corr_resid,
                       lofo.set_index("feature")["rmse_without"],
                       lofo.set_index("feature")["gain_full_minus_without"]], axis=1)
    table.index.name = "feature"
    table = table.sort_values("gain_full_minus_without", ascending=False)

    ev, load = pca_table(sel_tr, W)

    # 推荐精简集：去掉留一增益<=0、共线极高且重要性低的
    # 规则：1) gain<=0 直接删；2) VIF>10 的组内保留 gain/importance 最高者
    keep = [f for f in W if table.loc[f, "gain_full_minus_without"] > 0]
    # 手工处理明显的派生/重复变量：apparent/dew/cdd/hdd 与温度共线；gust 与风速；surface/msl 气压
    drop_always = {"apparent_temperature_c", "dew_point_2m_c", "cdd_18c", "hdd_18c",
                   "wind_gusts_10m_ms", "surface_pressure_hpa", "pressure_msl_hpa"}
    keep = [f for f in keep if f not in drop_always]
    table["decision"] = np.where(table.index.isin(keep), "keep", "drop")

    # 留出测试：基线 vs 全天气 vs 精简集
    tr_all = df[df["operating_day"] < TEST_START]
    abl = []
    for name, feats in [("baseline_16", FEATURES),
                        ("weather_full_13", FEATURES + W),
                        ("weather_selected", FEATURES + keep)]:
        r, p, _ = fit_eval(feats, tr_all, test)
        abl.append({"feature_set": name, "n_weather": len(feats) - len(FEATURES),
                    "mean_daily_rmse": r,
                    "pooled_rmse": float(np.sqrt(np.mean((p - test[TARGET].values) ** 2))),
                    "bias": float(np.mean(p - test[TARGET].values))})
        print("held-out", name, round(r, 3))
    abl = pd.DataFrame(abl)
    abl.to_csv(OUT / "weather_ablation_selected.csv", index=False, encoding="utf-8-sig")
    table.to_csv(OUT / "weather_factor_analysis.csv", encoding="utf-8-sig")

    # 图：相关热力图 + 留一增益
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

    fig, axs = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1.2, 1]})
    c = sel_tr[W].corr()
    im = axs[0].imshow(c, vmin=-1, vmax=1, cmap="RdBu_r")
    axs[0].set_xticks(range(len(W))); axs[0].set_xticklabels(W, rotation=90, fontsize=7)
    axs[0].set_yticks(range(len(W))); axs[0].set_yticklabels(W, fontsize=7)
    axs[0].set_title("天气特征相关矩阵（选择窗口训练段）")
    fig.colorbar(im, ax=axs[0], fraction=0.046)
    g = table.sort_values("gain_full_minus_without")
    colors = ["#2ca02c" if x == "keep" else "#d62728" for x in g["decision"]]
    axs[1].barh(g.index, g["gain_full_minus_without"], color=colors)
    axs[1].axvline(0, color="black", lw=0.8)
    axs[1].set_xlabel("留一增益（去掉该特征后 RMSE 变化；正=有用，负=有害）")
    axs[1].set_title("单特征留一消融（绿色=保留，红色=删除）")
    axs[1].grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "fig_weather_factor_analysis.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("\n=== factor table ===")
    print(table.round(3).to_string())
    print("\n=== PCA ===")
    print(ev.round(2).to_string(index=False))
    print(load.to_string())
    print("\n=== held-out ===")
    print(abl.round(3).to_string(index=False))
    print("\nkeep:", keep)


if __name__ == "__main__":
    main()
