#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""2025-12 窗口对照回测：同期短窗 vs 一年长窗。

目标日：2025-12-01 ~ 2025-12-31，逐日滚动（只用 D 之前的数据）。
窗口：
  short30  = [D-30, D-1]
  short93  = [D-93, D-1]（与 2026 生产窗口等长）
  long365  = [D-365, D-1]（一年，含 2024-12）
模型：影子口径（3 种子 70% CatBoost + 30% LGB），13 特征 + timestamp。
另给出「净负荷最接近 2026-12-03」的 10 天子集结果。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import predict_1203_year_window as base  # noqa: E402

OUT = ROOT / "outputs" / "catboost_rolling"
ARMS = {"short30": 30, "short93": 93, "long365": 365}
TARGET_REF = "2026-12-03"


def day_stats(panel: pd.DataFrame) -> pd.DataFrame:
    g = panel.groupby("operating_day")
    return pd.DataFrame({
        "res": g["residual_load_2da_mw"].mean(),
        "mid": panel[panel.hour_ending.between(9, 16)].groupby("operating_day")["residual_load_2da_mw"].mean(),
    })


def main() -> int:
    panel = base.build_panel_from_wide()
    local = pd.to_datetime(panel["interval_start_local"], utc=True).dt.tz_convert(base.LA)
    panel["timestamp_unix_s"] = local.map(lambda t: np.nan if pd.isna(t) else int(t.timestamp()))

    stats = day_stats(panel)
    ref = stats.loc[TARGET_REF]
    dec = stats.loc["2025-12-01":"2025-12-31"].copy()
    dec["dist"] = np.sqrt(((dec.res - ref.res) / 1000) ** 2 + ((dec.mid - ref.mid) / 1000) ** 2)
    subset = dec.sort_values("dist").head(10).index.tolist()
    print("reference", TARGET_REF, {k: round(float(v), 0) for k, v in ref.items()})
    print("closest 10:", subset)

    rows = []
    days = dec.index.tolist()
    for i, D in enumerate(days, 1):
        test = panel[panel.operating_day == D].sort_values("hour_ending")
        if len(test) != 24:
            print(f"skip {D} rows={len(test)}")
            continue
        Dt = pd.Timestamp(D)
        for arm, N in ARMS.items():
            start = (Dt - pd.Timedelta(days=N)).strftime("%Y-%m-%d")
            tr = panel[(panel.operating_day >= start) & (panel.operating_day < D)
                       & np.isfinite(panel[base.TARGET])]
            pred = base.fit_predict(tr, test)
            err = pred - test[base.TARGET].to_numpy(dtype=float)
            rows.append({"operating_day": D, "arm": arm, "n_days": tr.operating_day.nunique(),
                         "n_rows": len(tr), "rmse": float(np.sqrt(np.mean(err ** 2))),
                         "mae": float(np.mean(np.abs(err))), "bias": float(np.mean(err)),
                         "in_subset": D in subset})
        print(f"  [{i}/{len(days)}] {D}")

    d = pd.DataFrame(rows)
    d.to_csv(OUT / "dec2025_window_backtest_daily.csv", index=False, encoding="utf-8-sig")

    summ = []
    for arm in ARMS:
        a = d[d.arm == arm]
        s = a[a.in_subset]
        summ.append({"arm": arm,
                     "all31_mean": a.rmse.mean(), "all31_median": a.rmse.median(),
                     "subset10_mean": s.rmse.mean(), "subset10_median": s.rmse.median(),
                     "subset10_worst": s.rmse.max(),
                     "mae_all": a.mae.mean(), "bias_all": a.bias.mean()})
    summ = pd.DataFrame(summ).sort_values("subset10_mean")
    summ.round(4).to_csv(OUT / "dec2025_window_backtest_summary.csv", index=False, encoding="utf-8-sig")

    piv = d.pivot(index="operating_day", columns="arm", values="rmse")
    print("\n[逐日 RMSE]")
    print(piv.round(2).to_string())
    print("\n[汇总]")
    print(summ.round(3).to_string(index=False))
    print("\n[子集 10 天明细]")
    print(d[d.in_subset].pivot(index="operating_day", columns="arm", values="rmse").round(2).to_string())
    print(f"\nwritten {OUT}/dec2025_window_backtest_*")
    return 0


if __name__ == "__main__":
    sys.exit(main())
