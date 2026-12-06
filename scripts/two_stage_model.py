#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""两阶段建模：日水平 + 小时形状。

阶段 1：用日级聚合特征预测当日 24 小时均价。
阶段 2a：预测每小时相对当日均价的偏差（level + deviation）。
阶段 2b：把阶段 1 的预测均价作为特征，直接预测每小时价格（level as feature）。

两种都与当前主模型（3 种子 70% Cat + 30% LGB）在 10-20~11-25 上对比。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data_raw" / "panel" / "面板回归-最终确定版本 (2)(2).csv"
LEDGER = ROOT / "outputs" / "catboost_rolling" / "prediction_ledger.csv"
TIME, TARGET, LA = "interval_start_local", "lmp_dam_usd_mwh", "America/Los_Angeles"

CAT = dict(iterations=300, depth=3, learning_rate=0.05, loss_function="RMSE",
           random_seed=42, verbose=0, thread_count=2, allow_writing_files=False)
CAT_L1 = dict(iterations=200, depth=2, learning_rate=0.05, loss_function="RMSE",
              random_seed=42, verbose=0, thread_count=2, allow_writing_files=False)


def main() -> None:
    p = pd.read_csv(PANEL, encoding="utf-8-sig")
    p["_t"] = pd.to_datetime(p[TIME], utc=True)
    p = p.sort_values("_t").reset_index(drop=True)
    p["_day"] = p["_t"].dt.tz_convert(LA).dt.strftime("%Y-%m-%d")

    # 日级聚合
    g = p.groupby("_day").agg(
        load=("load_2da_mw", "mean"), load_max=("load_2da_mw", "max"), load_min=("load_2da_mw", "min"),
        solar=("solar_dam_mw", "mean"), solar_max=("solar_dam_mw", "max"),
        wind=("wind_dam_mw", "mean"), ren=("renewable_dam_mw", "mean"),
        resid=("residual_load_2da_mw", "mean"), resid_min=("residual_load_2da_mw", "min"),
        lmp_mean=(TARGET, "mean"), weekday=("weekday", "first"), month=("month", "first"),
        is_weekend=("is_weekend", "first"), is_holiday=("is_holiday", "first"),
    ).reset_index()
    l1_feats = [c for c in g.columns if c not in ("_day", "lmp_mean")]
    g_mean = g.set_index("_day")

    # 小时级：相对当日均值的归一化特征
    p = p.merge(g[["_day", "load", "solar", "wind", "resid", "lmp_mean"]], on="_day", how="left")
    p["load_rel"] = p["load_2da_mw"] / p["load"]
    p["solar_rel"] = p["solar_dam_mw"] / p["load"]
    p["wind_rel"] = p["wind_dam_mw"] / p["load"]
    p["resid_rel"] = p["residual_load_2da_mw"] / p["load"]
    p["dev"] = p[TARGET] - p["lmp_mean"]
    h_feats = ["hour_ending", "weekday", "month", "is_weekend", "is_holiday",
               "load_2da_mw", "load_7da_mw", "solar_dam_mw", "wind_dam_mw",
               "renewable_dam_mw", "residual_load_2da_mw",
               "load_rel", "solar_rel", "wind_rel", "resid_rel"]

    # 基线：台账里的主模型（3 种子 70/30）
    led = pd.read_csv(LEDGER, encoding="utf-8-sig")
    base = led[led.model == "main"][["operating_day", "hour_ending", "pred"]].rename(columns={"pred": "base"})

    rows = []
    with threadpool_limits(limits=1, user_api="blas"):
        for D in [d for d in sorted(p["_day"].unique()) if d >= "2026-10-20"]:
            trd = g["_day"] < D
            trh = p["_day"] < D
            teh = p["_day"] == D
            if trd.sum() < 10 or trh.sum() < 100:
                continue
            # 阶段 1
            m1 = CatBoostRegressor(**CAT_L1).fit(g.loc[trd, l1_feats], g.loc[trd, "lmp_mean"])
            level = float(m1.predict(g.loc[g["_day"] == D, l1_feats])[0])
            # 阶段 2a：偏差
            m2a = CatBoostRegressor(**CAT).fit(p.loc[trh, h_feats], p.loc[trh, "dev"])
            dev = m2a.predict(p.loc[teh, h_feats])
            pred_a = level + dev
            # 阶段 2b：level 作为特征
            Xa = p.loc[trh, h_feats].copy(); Xa["level_pred"] = g_mean.loc[p.loc[trh, "_day"], "lmp_mean"].to_numpy()
            Xb = p.loc[teh, h_feats].copy(); Xb["level_pred"] = level
            m2b = CatBoostRegressor(**CAT).fit(Xa, p.loc[trh, TARGET])
            pred_b = m2b.predict(Xb)
            y = p.loc[teh, TARGET].to_numpy()
            he = p.loc[teh, "hour_ending"].to_numpy()
            rec = {"day": D, "stage_a": np.sqrt(((pred_a - y) ** 2).mean()),
                   "stage_b": np.sqrt(((pred_b - y) ** 2).mean()),
                   "h": he, "y": y, "pa": pred_a, "pb": pred_b}
            rows.append(rec)

    out = []
    for r in rows:
        cur = pd.DataFrame({"hour_ending": r["h"], "y": r["y"], "pa": r["pa"], "pb": r["pb"]})
        b = base[base.operating_day == r["day"]]
        mm = cur.merge(b, on="hour_ending", how="inner")
        if len(mm) == 0:
            continue
        out.append({"day": r["day"],
                    "base": np.sqrt(((mm.base - mm.y) ** 2).mean()),
                    "stage_a": np.sqrt(((mm.pa - mm.y) ** 2).mean()),
                    "stage_b": np.sqrt(((mm.pb - mm.y) ** 2).mean())})
    d = pd.DataFrame(out)
    for name, sub in [("全程", d), ("10-20~11-02", d[d.day < "2026-11-03"]),
                      ("11-03~11-25", d[d.day >= "2026-11-03"]), ("近7天", d[d.day >= "2026-11-19"])]:
        print(f"{name:12s} n={len(sub):2d} | 基线 {sub.base.mean():.3f} | "
              f"两阶段A {sub.stage_a.mean():.3f} ({sub.stage_a.mean()-sub.base.mean():+.3f}) | "
              f"两阶段B {sub.stage_b.mean():.3f} ({sub.stage_b.mean()-sub.base.mean():+.3f})")
    print(f"\nA 更好 {int((d.stage_a<d.base).sum())}/{len(d)} 天 | B 更好 {int((d.stage_b<d.base).sum())}/{len(d)} 天")
    d.to_csv(ROOT / "outputs" / "catboost_rolling" / "two_stage_daily.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
