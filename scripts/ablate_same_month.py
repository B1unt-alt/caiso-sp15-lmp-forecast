#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""同月历史增强：训练集加入 2024/2025 年同月数据。

对测试日 D（月份 m），在原有「>=2026-09-01 且 < D」训练集上，
追加 2024-m 与 2025-m 的全部行（历史数据，无泄漏）。
对比：base13 / +res_pct（复用已有预测）/ +same / +res_pct+same。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ablate_residual_pct as base  # noqa: E402

OUT = ROOT / "outputs" / "feature_analysis"
EXIST = OUT / "res_pct_ablation_hourly_2026-10-20_to_2026-12-03.csv"
ARMS = {
    "base13+same": base.BASE,
    "base13+res_pct+same": base.BASE + ["res_pct"],
}


def main() -> int:
    p = base.load_panel()          # 生产面板 2026-09-01~12-03
    # 用宽表重建 2024-2026 全历史同结构面板
    from predict_1203_year_window import build_panel_from_wide
    w = build_panel_from_wide()
    w["operating_day"] = w["operating_day"].astype(str)
    w["year"] = w["operating_day"].str[:4].astype(int)
    w["month"] = w["month"].astype(int)
    # res_pct 按天计算
    g = w.groupby("operating_day")["residual_load_2da_mw"]
    w["res_pct"] = g.rank(method="average") / g.transform("count")
    # timestamp
    local = pd.to_datetime(w["interval_start_local"], utc=True).dt.tz_convert(base.LA)
    w["timestamp_unix_s"] = local.map(lambda t: np.nan if pd.isna(t) else int(t.timestamp()))

    days = sorted(d for d in p.operating_day.unique() if base.TEST_START <= d <= base.TEST_END)
    print(f"test days {len(days)}")

    rows = []
    for i, D in enumerate(days, 1):
        m = int(D[5:7])
        test = p[p.operating_day == D]
        cur = p[(p.operating_day >= base.TRAIN_START) & (p.operating_day < D)
                & np.isfinite(p[base.TARGET])]
        same = w[(w.year.isin([2024, 2025])) & (w.month == m)
                 & np.isfinite(w[base.TARGET])]
        tr = pd.concat([cur, same], ignore_index=True)
        for arm, feats in ARMS.items():
            pred = base.fit_predict(tr, test, feats)
            for h, a, pr in zip(test.hour_ending.astype(int), test[base.TARGET], pred):
                rows.append({"operating_day": D, "hour_ending": int(h), "arm": arm,
                             "actual": float(a), "pred": float(pr)})
        print(f"  [{i}/{len(days)}] {D}  train {len(tr)} rows (same {len(same)})")

    new = pd.DataFrame(rows)
    oldh = pd.read_csv(EXIST, encoding="utf-8-sig")
    h = pd.concat([oldh, new], ignore_index=True)
    h["err"] = h.pred - h.actual
    h.to_csv(OUT / "same_month_ablation_hourly_2026-10-20_to_2026-12-03.csv",
             index=False, encoding="utf-8-sig")

    daily = (h.groupby(["arm", "operating_day"])
             .apply(lambda g: pd.Series({"rmse": float(np.sqrt((g.err ** 2).mean())),
                                         "mae": float(g.err.abs().mean()),
                                         "bias": float(g.err.mean())}), include_groups=False)
             .reset_index())
    daily.to_csv(OUT / "same_month_ablation_daily_2026-10-20_to_2026-12-03.csv",
                 index=False, encoding="utf-8-sig")

    arms = ["base13", "base13+res_pct", "base13+same", "base13+res_pct+same"]
    print("\n[汇总] 日均 RMSE")
    print(f"{'window':<22}" + "".join(f"{a:>22}" for a in arms))
    for lab, s, e in (("10-20 ~ 12-03", "2026-10-20", "2026-12-03"),
                      ("last14 11-20~12-03", "2026-11-20", "2026-12-03"),
                      ("last7 11-27~12-03", "2026-11-27", "2026-12-03")):
        vals = []
        for a in arms:
            x = daily[(daily.arm == a) & daily.operating_day.between(s, e)].rmse
            vals.append(f"{x.mean():.3f}")
        print(f"{lab:<22}" + "".join(f"{v:>22}" for v in vals))

    print("\n[分块 pooled RMSE]")
    for lab, s, e in (("morning HE1-8", 1, 8), ("midday HE9-16", 9, 16),
                      ("evening HE17-24", 17, 24)):
        sub = h[h.hour_ending.between(s, e)]
        vals = [float(np.sqrt(((sub[sub.arm == a].err) ** 2).mean())) for a in arms]
        print(f"{lab:<16}" + "".join(f"{v:>12.3f}" for v in vals))

    piv = daily.pivot(index="operating_day", columns="arm", values="rmse")
    for a in arms[1:]:
        diff = piv[a] - piv["base13"]
        print(f"{a}: wins {int((diff < 0).sum())}/{len(diff)}, "
              f"mean {diff.mean():+.3f}, median {diff.median():+.3f}")
    print(f"\nwritten {OUT}/same_month_ablation_*")
    return 0


if __name__ == "__main__":
    sys.exit(main())
