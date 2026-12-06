#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""长/中/短训练窗口的融合回测（2026-11-03 ~ 12-03）。

窗口：
  short  = 2026-09-01 起（生产等长）
  medium = 2025-12-01 起（整一年，含 2025-12）
  long   = 2024-01-01 起（全历史）
模型：影子口径（CatBoost + LGB 70/30），筛查阶段单种子 [42]。
逐日滚动（只用 D 之前的数据），比较单窗、两两、三窗融合（等权 / 最优 / 滚动选权）。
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
ARMS = {
    "short_2026-09-01": "2026-09-01",
    "medium_2025-12-01": "2025-12-01",
    "long_2024-01-01": "2024-01-01",
}
TEST_START, TEST_END = "2026-11-03", "2026-12-03"


def main() -> int:
    base.SEEDS = [42]  # 筛查阶段单种子
    panel = base.build_panel_from_wide()
    local = pd.to_datetime(panel["interval_start_local"], utc=True).dt.tz_convert(base.LA)
    panel["timestamp_unix_s"] = local.map(lambda t: np.nan if pd.isna(t) else int(t.timestamp()))

    days = sorted(d for d in panel.operating_day.unique() if TEST_START <= d <= TEST_END)
    print(f"test days {len(days)}  seeds {base.SEEDS}")

    rows = []
    for i, D in enumerate(days, 1):
        test = panel[panel.operating_day == D].sort_values("hour_ending")
        if len(test) != 24 or not np.isfinite(test[base.TARGET]).all():
            print(f"skip {D} rows={len(test)}")
            continue
        for arm, start in ARMS.items():
            tr = panel[(panel.operating_day >= start) & (panel.operating_day < D)
                       & np.isfinite(panel[base.TARGET])]
            pred = base.fit_predict(tr, test)
            for h, a, p in zip(test.hour_ending.astype(int), test[base.TARGET], pred):
                rows.append({"operating_day": D, "hour_ending": int(h), "arm": arm,
                             "actual": float(a), "pred": float(p)})
        print(f"  [{i}/{len(days)}] {D}")

    h = pd.DataFrame(rows)
    h.to_csv(OUT / "window_blend_hourly_2026-11-03_to_2026-12-03.csv",
             index=False, encoding="utf-8-sig")
    piv = h.pivot_table(index=["operating_day", "hour_ending"], columns="arm", values="pred")
    act = h.groupby(["operating_day", "hour_ending"]).actual.first()
    piv = piv.join(act)

    dates = sorted(h.operating_day.unique())

    def daily_rmse(p):
        e = p - piv.actual
        return (piv.assign(e2=e ** 2).reset_index().groupby("operating_day").e2.mean() ** 0.5).reindex(dates)

    # 单窗
    singles = {a: daily_rmse(piv[a]) for a in ARMS}
    # 等权、两两
    blends = {
        "equal3": daily_rmse(piv[list(ARMS)].mean(axis=1)),
        "short+medium": daily_rmse((piv["short_2026-09-01"] + piv["medium_2025-12-01"]) / 2),
        "short+long": daily_rmse((piv["short_2026-09-01"] + piv["long_2024-01-01"]) / 2),
        "medium+long": daily_rmse((piv["medium_2025-12-01"] + piv["long_2024-01-01"]) / 2),
    }
    # 最优固定权重（步长 0.1）
    combos = [(i / 10, j / 10, (10 - i - j) / 10)
              for i in range(11) for j in range(11 - i)]
    grid = []
    for w in combos:
        p = w[0] * piv["short_2026-09-01"] + w[1] * piv["medium_2025-12-01"] + w[2] * piv["long_2024-01-01"]
        grid.append((w, daily_rmse(p)))
    grid.sort(key=lambda x: x[1].mean())
    best_w, best_d = grid[0]
    blends[f"best3_{best_w[0]:.1f}/{best_w[1]:.1f}/{best_w[2]:.1f}"] = best_d

    # 滚动选权（过去 K 天）
    Dmat = pd.DataFrame({i: g.values for i, (w, g) in enumerate(grid)}, index=dates)
    for K in (7, 10, 14):
        chosen = []
        for t in range(len(dates)):
            if t < K:
                w = (1 / 3, 1 / 3, 1 / 3)
            else:
                idx = int(Dmat.iloc[t - K:t].mean(axis=0).idxmin())
                w = grid[idx][0]
            chosen.append(w)
        pred = pd.Series(0.0, index=piv.index)
        for t, d in enumerate(dates):
            mask = piv.index.get_level_values("operating_day") == d
            w = chosen[t]
            pred[mask] = (w[0] * piv.loc[mask, "short_2026-09-01"]
                          + w[1] * piv.loc[mask, "medium_2025-12-01"]
                          + w[2] * piv.loc[mask, "long_2024-01-01"])
        blends[f"roll{K}"] = daily_rmse(pred)

    # 汇总
    rows_s = []
    for name, d in {**singles, **blends}.items():
        rows_s.append({"policy": name, "mean": d.mean(), "median": d.median(), "worst": d.max(),
                       "last5": d.iloc[-5:].mean(), "d1203": d.loc["2026-12-03"]})
    s = pd.DataFrame(rows_s).sort_values("mean")
    s.round(4).to_csv(OUT / "window_blend_summary_2026-11-03_to_2026-12-03.csv",
                      index=False, encoding="utf-8-sig")
    print("\n[长/中/短窗口融合] 日均 RMSE")
    print(s.round(3).to_string(index=False))

    # 12-03 当天逐时
    d3 = piv.loc["2026-12-03"]
    print("\n[12-03] 各窗与等权的逐时预测（实际/短/中/长/等权）")
    show = pd.DataFrame({"actual": d3.actual,
                         "short": d3["short_2026-09-01"],
                         "medium": d3["medium_2025-12-01"],
                         "long": d3["long_2024-01-01"],
                         "equal3": d3[list(ARMS)].mean(axis=1)}).round(2)
    print(show.to_string())
    print(f"\nwritten {OUT}/window_blend_*")
    return 0


if __name__ == "__main__":
    sys.exit(main())
