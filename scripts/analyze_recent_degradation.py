#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""分析近期预测变差的原因：把误差拆成「日水平」和「日内形状」，再找相关信号。

数据：
  - 影子模型逐日预测 `outputs/catboost_rolling/shadow_history.csv`（pred）
  - 真实 DA LMP 与负荷/风光：`master_wide_hourly.csv.gz`

输出：
  1) 逐日 RMSE 分解：bias（日水平误差）与 shape（扣掉日均偏差后的形状误差）
  2) 日前负荷/风光预报 vs 实际 的误差（看输入是否变差）
  3) 日内偏差与「截止前可得」信号的相关性

用法：python scripts/analyze_recent_degradation.py --start 2026-11-15
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTDIR = ROOT / "outputs" / "catboost_rolling"
WIDE = ROOT / "data_raw" / "combined" / "master_wide_hourly.csv.gz"
HIST = OUTDIR / "shadow_history.csv"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-11-15")
    args = ap.parse_args()

    w = pd.read_csv(WIDE)
    act = (w[w.is_feature_only == 0]
           .pivot_table(index="operating_day", columns="hour_ending", values="da_lmp"))
    hist = pd.read_csv(HIST, encoding="utf-8-sig")
    pred = hist.pivot_table(index="operating_day", columns="hour_ending", values="pred")
    days = [d for d in sorted(pred.index) if d >= args.start and d in act.index]
    P = pred.loc[days, range(1, 25)]
    A = act.loc[days, range(1, 25)]
    E = P - A

    # 1) RMSE 分解
    rows = []
    for d in days:
        e = E.loc[d].dropna()
        if len(e) == 0:
            continue
        bias = e.mean()
        shape = float(np.sqrt(((e - bias) ** 2).mean()))
        rmse = float(np.sqrt((e ** 2).mean()))
        rows.append({"day": d, "rmse": rmse, "bias": bias, "shape_err": shape,
                     "bias_share": bias ** 2 / max(rmse ** 2, 1e-9)})
    D = pd.DataFrame(rows).set_index("day")
    print("=== 1) 逐日 RMSE 分解（影子模型）===")
    print(D.round(3).to_string())
    print(f"\n均值：RMSE {D.rmse.mean():.3f} | |bias| {D.bias.abs().mean():.3f} | "
          f"shape {D['shape_err'].mean():.3f}")
    print(f"日均偏差占 RMSE^2 的比例（平均）：{D.bias_share.mean():.1%}")

    # 2) 输入预报误差
    print("\n=== 2) 输入预报 vs 实际（CA ISO-TAC 负荷 / SP15 风光）===")
    inp = []
    for d in days:
        g = w[w.operating_day == d]
        row = {"day": d}
        for f, a in [("load_dam_mw", "load_actual_mw"), ("load_2da_mw", "load_actual_mw"),
                     ("load_7da_mw", "load_actual_mw"),
                     ("solar_dam_mw", "solar_actual_mw"), ("wind_dam_mw", "wind_actual_mw")]:
            if f in g.columns and a in g.columns:
                x, y = g[f], g[a]
                m = x.notna() & y.notna()
                row[f"{f}~{a}"] = float((x[m] - y[m]).mean()) if m.sum() else np.nan
        inp.append(row)
    I = pd.DataFrame(inp).set_index("day")
    print(I.round(1).to_string())

    # 3) 偏差 vs 截止前可得信号
    print("\n=== 3) 日偏差与「截止前可得」信号的相关性 ===")
    sig = []
    for i, d in enumerate(days):
        g = w[w.operating_day == d]
        prev = days[i - 1] if i > 0 else None
        gp = w[w.operating_day == prev] if prev else None
        s = {"day": d,
             "load2da_mean": g["load_2da_mw"].mean(),
             "solar_mean": g["solar_dam_mw"].mean(),
             "res_mean": g["residual_load_2da_mw"].mean(),
             "weekday": g["weekday"].iloc[0],
             "is_weekend": g["is_weekend"].iloc[0],
             "prev_price_mean": A.loc[prev].mean() if prev in A.index else np.nan}
        if gp is not None and len(gp):
            s["d_load2da"] = s["load2da_mean"] - gp["load_2da_mw"].mean()
            s["d_solar"] = s["solar_mean"] - gp["solar_dam_mw"].mean()
        sig.append(s)
    S = pd.DataFrame(sig).set_index("day")
    J = S.join(D[["bias"]])
    for c in ["load2da_mean", "solar_mean", "res_mean", "d_load2da", "d_solar",
              "prev_price_mean"]:
        if c in J and J[c].notna().sum() > 3:
            r = J[["bias", c]].dropna().corr().iloc[0, 1]
            print(f"  corr(bias, {c:16s}) = {r:+.3f}")
    r = J[["bias", "is_weekend"]].dropna().corr().iloc[0, 1]
    print(f"  corr(bias, {'is_weekend':16s}) = {r:+.3f}")

    out = OUTDIR / "degradation_analysis.csv"
    D.join(S).to_csv(out, encoding="utf-8-sig")
    print(f"\nwritten {out.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
