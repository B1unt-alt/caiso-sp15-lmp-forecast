#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""DST 日从训练集剔除：对照测试日 res_pct 的处理方式。

训练集：剔除所有当日行数 != 24 的 DST 日（当前 + 同月）。
测试臂：
  A  base13+res_pct+same_dropdst       测试日保留原始 res_pct
  B  base13+res_pct_fix+same_dropdst   测试日 DST 日 res_pct=0.5
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ablate_residual_pct as base  # noqa: E402
from predict_1203_year_window import build_panel_from_wide  # noqa: E402

OUT = ROOT / "outputs" / "feature_analysis"
EXIST = OUT / "same_month_ablation_hourly_2026-10-20_to_2026-12-03.csv"
ARMS = {
    "base13+res_pct+same_dropdst": ["res_pct"],
    "base13+res_pct_fix+same_dropdst": ["res_pct_fix"],
}


def add_pct(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    g = df.groupby("operating_day")["residual_load_2da_mw"]
    n = g.transform("count")
    df["res_pct"] = g.rank(method="average") / n
    df["res_pct_fix"] = np.where(n == 24, df["res_pct"], 0.5)
    return df


def main() -> int:
    prod = add_pct(base.load_panel())
    w = build_panel_from_wide()
    w["operating_day"] = w["operating_day"].astype(str)
    w["year"] = w["operating_day"].str[:4].astype(int)
    w["month"] = w["month"].astype(int)
    w = add_pct(w)
    local = pd.to_datetime(w["interval_start_local"], utc=True).dt.tz_convert(base.LA)
    w["timestamp_unix_s"] = local.map(lambda t: np.nan if pd.isna(t) else int(t.timestamp()))

    dst_prod = set(prod.groupby("operating_day").size().loc[lambda s: s != 24].index)
    dst_w = set(w.groupby("operating_day").size().loc[lambda s: s != 24].index)
    print("DST days prod:", sorted(dst_prod))
    print("DST days same-month years:", sorted(d for d in dst_w if d[:4] in ("2024", "2025")))

    days = sorted(d for d in prod.operating_day.unique()
                  if base.TEST_START <= d <= base.TEST_END)
    print(f"test days {len(days)}")

    rows = []
    for i, D in enumerate(days, 1):
        m = int(D[5:7])
        test = prod[prod.operating_day == D]
        cur = prod[(prod.operating_day >= base.TRAIN_START) & (prod.operating_day < D)
                   & ~prod.operating_day.isin(dst_prod)
                   & np.isfinite(prod[base.TARGET])]
        same = w[w.year.isin([2024, 2025]) & (w.month == m)
                 & ~w.operating_day.isin(dst_w)
                 & np.isfinite(w[base.TARGET])]
        tr = pd.concat([cur, same], ignore_index=True)
        for arm, extra in ARMS.items():
            pred = base.fit_predict(tr, test, base.BASE + extra)
            for h, a, pr in zip(test.hour_ending.astype(int), test[base.TARGET], pred):
                rows.append({"operating_day": D, "hour_ending": int(h), "arm": arm,
                             "actual": float(a), "pred": float(pr)})
        print(f"  [{i}/{len(days)}] {D}  train {len(tr)} rows")

    new = pd.DataFrame(rows)
    old = pd.read_csv(EXIST, encoding="utf-8-sig")
    keep = ["base13", "base13+same"]
    h = pd.concat([old[old.arm.isin(keep)], new], ignore_index=True)
    h["err"] = h.pred - h.actual
    h.to_csv(OUT / "dropdst_train_ablation_hourly_2026-10-20_to_2026-12-03.csv",
             index=False, encoding="utf-8-sig")

    daily = (h.groupby(["arm", "operating_day"])
             .apply(lambda g: pd.Series({"rmse": float(np.sqrt((g.err ** 2).mean())),
                                         "mae": float(g.err.abs().mean()),
                                         "bias": float(g.err.mean())}), include_groups=False)
             .reset_index())
    daily.to_csv(OUT / "dropdst_train_ablation_daily_2026-10-20_to_2026-12-03.csv",
                 index=False, encoding="utf-8-sig")

    arms = ["base13", "base13+same",
            "base13+res_pct+same_dropdst", "base13+res_pct_fix+same_dropdst"]
    print("\n[汇总] 日均 RMSE")
    print(f"{'window':<22}" + "".join(f"{a:>34}" for a in arms))
    for lab, s, e in (("10-20 ~ 12-03", "2026-10-20", "2026-12-03"),
                      ("last14 11-20~12-03", "2026-11-20", "2026-12-03"),
                      ("last7 11-27~12-03", "2026-11-27", "2026-12-03")):
        vals = []
        for a in arms:
            x = daily[(daily.arm == a) & daily.operating_day.between(s, e)].rmse
            vals.append(f"{x.mean():.3f}")
        print(f"{lab:<22}" + "".join(f"{v:>34}" for v in vals))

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
    print("\n[11-01 DST day]")
    print(piv.loc["2026-11-01"].round(3).to_string())
    print(f"\nwritten {OUT}/dropdst_train_ablation_*")
    return 0


if __name__ == "__main__":
    sys.exit(main())
