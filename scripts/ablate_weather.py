#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""快速天气消融：同一训练/验证窗口，比较不同天气特征集的日 RMSE。

训练：operating_day < 2026-10-20；验证：2026-10-20 ~ 11-18（30 天）。
这是单模型消融，用于判断方向；最终结论仍以逐日滚动回测为准。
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
CORE6 = ["temperature_2m_c", "relative_humidity_2m_pct", "cloud_cover_pct",
         "shortwave_radiation_wm2", "wind_speed_10m_ms", "precipitation_mm"]
NUM11 = ["temperature_2m_c", "relative_humidity_2m_pct", "apparent_temperature_c",
         "dew_point_2m_c", "precipitation_mm", "pressure_msl_hpa", "surface_pressure_hpa",
         "cloud_cover_pct", "wind_speed_10m_ms", "wind_gusts_10m_ms", "shortwave_radiation_wm2"]
SETS = {
    "baseline_16": [],
    "weather_min_2": ["temperature_2m_c", "shortwave_radiation_wm2"],
    "weather_core_6": CORE6,
    "weather_num11": NUM11,
    "weather_num11_derived": NUM11 + ["cdd_18c", "hdd_18c"],
    "weather_num11_all": NUM11 + ["cdd_18c", "hdd_18c", "weather_source_native", "weather_lead_hours"],
}


def main() -> None:
    df = load_panel(ROOT / "data_raw" / "panel" / "panel_exogenous_da_2024_2026_processed.csv")
    train = df[df["operating_day"] < pd.Timestamp("2026-10-20").date()]
    test = df[(df["operating_day"] >= pd.Timestamp("2026-10-20").date()) &
              (df["operating_day"] <= pd.Timestamp("2026-11-18").date())]
    print("train", len(train), "test", len(test))

    from catboost import CatBoostRegressor, Pool

    rows = []
    for name, extra in SETS.items():
        feats = FEATURES + extra
        model = CatBoostRegressor(loss_function="MAE", **DEFAULT_PARAMS)
        model.fit(train[feats], train[TARGET], cat_features=CAT_FEATURES)
        pred = model.predict(Pool(test[feats], cat_features=CAT_FEATURES))
        d = pd.DataFrame({"day": test["operating_day"].values, "y": test[TARGET].values, "p": pred})
        rmse = d.groupby("day").apply(lambda x: np.sqrt(np.mean((x.p - x.y) ** 2)), include_groups=False)
        rows.append({"feature_set": name, "n_features": len(feats),
                     "mean_daily_rmse": rmse.mean(), "median_daily_rmse": rmse.median(),
                     "pooled_rmse": float(np.sqrt(np.mean((pred - test[TARGET].values) ** 2))),
                     "bias": float(np.mean(pred - test[TARGET].values))})
        print(name, "mean", round(rmse.mean(), 3), "bias", round(float(np.mean(pred - test[TARGET].values)), 2))
    res = pd.DataFrame(rows).sort_values("mean_daily_rmse")
    res.to_csv(OUT / "weather_ablation_single_model.csv", index=False, encoding="utf-8-sig")
    print(res.round(3).to_string(index=False))

    # 共线性：天气 vs 已有特征
    cols = ["temperature_2m_c", "shortwave_radiation_wm2", "wind_speed_10m_ms",
            "load_2da_mw", "load_7da_mw", "solar_dam_mw", "wind_dam_mw",
            "residual_load_2da_mw", "lmp_dam_usd_mwh"]
    print("\ncorrelation:")
    print(df[cols].corr().round(3).to_string())


if __name__ == "__main__":
    main()
