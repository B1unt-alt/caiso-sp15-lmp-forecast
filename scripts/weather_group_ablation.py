#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""天气特征分组消融 + 多种子稳定性。

选择窗口：训练 < 2026-06-01；验证 2026-06-01 ~ 2026-10-19。
留出测试：2026-10-20 ~ 2026-11-18（只做最终确认）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_catboost_rolling import TARGET, FEATURES, CAT_FEATURES, DEFAULT_PARAMS, load_panel  # noqa: E402

OUT = ROOT / "outputs" / "catboost_rolling"
GROUPS = {
    "temp": ["temperature_2m_c", "apparent_temperature_c", "dew_point_2m_c", "cdd_18c", "hdd_18c"],
    "moisture": ["relative_humidity_2m_pct", "precipitation_mm"],
    "radiation": ["shortwave_radiation_wm2", "cloud_cover_pct"],
    "wind": ["wind_speed_10m_ms", "wind_gusts_10m_ms"],
    "pressure": ["pressure_msl_hpa", "surface_pressure_hpa"],
}
ALL = sum(GROUPS.values(), [])
CANDIDATES = {
    "baseline_16": [],
    "weather_full_13": ALL,
    "no_temp": [x for g in GROUPS if g != "temp" for x in GROUPS[g]],
    "no_moisture": [x for g in GROUPS if g != "moisture" for x in GROUPS[g]],
    "no_radiation": [x for g in GROUPS if g != "radiation" for x in GROUPS[g]],
    "no_wind": [x for g in GROUPS if g != "wind" for x in GROUPS[g]],
    "no_pressure": [x for g in GROUPS if g != "pressure" for x in GROUPS[g]],
    "reps5": ["temperature_2m_c", "relative_humidity_2m_pct", "shortwave_radiation_wm2",
              "wind_speed_10m_ms", "pressure_msl_hpa"],
    "reps4": ["temperature_2m_c", "relative_humidity_2m_pct", "shortwave_radiation_wm2",
              "wind_speed_10m_ms"],
    "reps3": ["temperature_2m_c", "shortwave_radiation_wm2", "wind_speed_10m_ms"],
    "reps2_temp_rad": ["temperature_2m_c", "shortwave_radiation_wm2"],
    "rad_only": ["shortwave_radiation_wm2", "cloud_cover_pct"],
    "temp_only": GROUPS["temp"],
}


def main() -> None:
    from catboost import CatBoostRegressor, Pool

    df = load_panel(ROOT / "data_raw" / "panel" / "panel_exogenous_da_2024_2026_processed.csv")
    df["cloud_cover_pct"] = df["cloud_cover_pct"].clip(0, 100)
    tr = df[df["operating_day"] < pd.Timestamp("2026-06-01").date()]
    va = df[(df["operating_day"] >= pd.Timestamp("2026-06-01").date()) &
            (df["operating_day"] <= pd.Timestamp("2026-10-19").date())]
    te = df[(df["operating_day"] >= pd.Timestamp("2026-10-20").date()) &
            (df["operating_day"] <= pd.Timestamp("2026-11-18").date())]

    def rmse(frame, pred):
        d = pd.DataFrame({"day": frame["operating_day"].values, "y": frame[TARGET].values, "p": pred})
        return float(d.groupby("day").apply(lambda x: np.sqrt(np.mean((x.p - x.y) ** 2)), include_groups=False).mean())

    def fit(feats, trn, val, seed=42):
        m = CatBoostRegressor(loss_function="MAE", **{**DEFAULT_PARAMS, "random_seed": seed})
        m.fit(trn[FEATURES + feats], trn[TARGET], cat_features=CAT_FEATURES)
        p = m.predict(Pool(val[FEATURES + feats], cat_features=CAT_FEATURES))
        return rmse(val, p), p

    # 多种子：基线 vs 全天气
    seed_rows = []
    for name, feats in [("baseline_16", []), ("weather_full_13", ALL)]:
        for seed in [42, 43, 44]:
            r, _ = fit(feats, tr, va, seed)
            seed_rows.append({"feature_set": name, "seed": seed, "val_mean_daily_rmse": r})
            print(name, seed, round(r, 3))
    seed_df = pd.DataFrame(seed_rows)
    seed_df.to_csv(OUT / "weather_seed_stability.csv", index=False, encoding="utf-8-sig")

    # 候选集
    rows = []
    for name, feats in CANDIDATES.items():
        r, p = fit(feats, tr, va, 42)
        rows.append({"feature_set": name, "n_weather": len(feats), "val_mean_daily_rmse": r})
        print(name, len(feats), round(r, 3))
    res = pd.DataFrame(rows).sort_values("val_mean_daily_rmse")
    res.to_csv(OUT / "weather_group_ablation.csv", index=False, encoding="utf-8-sig")

    # 留出测试：基线、全天气、reps4、reps3、reps2
    tr_all = df[df["operating_day"] < pd.Timestamp("2026-10-20").date()]
    held = []
    for name in ["baseline_16", "weather_full_13", "reps5", "reps4", "reps3", "reps2_temp_rad"]:
        feats = CANDIDATES[name]
        r, p = fit(feats, tr_all, te, 42)
        held.append({"feature_set": name, "n_weather": len(feats), "test_mean_daily_rmse": r,
                     "pooled_rmse": float(np.sqrt(np.mean((p - te[TARGET].values) ** 2))),
                     "bias": float(np.mean(p - te[TARGET].values))})
        print("held-out", name, round(r, 3))
    held = pd.DataFrame(held)
    held.to_csv(OUT / "weather_group_ablation_heldout.csv", index=False, encoding="utf-8-sig")

    print("\n=== seed stability ===")
    print(seed_df.groupby("feature_set")["val_mean_daily_rmse"].agg(["mean", "std", "min", "max"]).round(3).to_string())
    print("\n=== group ablation ===")
    print(res.round(3).to_string(index=False))
    print("\n=== held-out ===")
    print(held.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
