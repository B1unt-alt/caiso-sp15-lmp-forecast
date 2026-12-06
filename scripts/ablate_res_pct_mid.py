#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""res_pct 午间门控版：res_pct_mid = res_pct if 9<=HE<=16 else 0。

复用已有 base13 / base13+res_pct 的逐时预测，只新训门控臂。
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
ARM = "base13+res_pct_mid"
BASE = base.BASE


def main() -> int:
    p = base.load_panel()
    p["res_pct_mid"] = np.where(p.hour_ending.between(9, 16), p.res_pct, 0.0)
    days = sorted(d for d in p.operating_day.unique()
                  if base.TEST_START <= d <= base.TEST_END)
    print(f"test days {len(days)}")

    rows = []
    for i, D in enumerate(days, 1):
        tr = p[(p.operating_day >= base.TRAIN_START) & (p.operating_day < D)
               & np.isfinite(p[base.TARGET])]
        te = p[p.operating_day == D]
        feats = BASE + ["res_pct_mid"]
        pred = base.fit_predict(tr, te, feats)
        for h, a, pr in zip(te.hour_ending.astype(int), te[base.TARGET], pred):
            rows.append({"operating_day": D, "hour_ending": int(h), "arm": ARM,
                         "actual": float(a), "pred": float(pr)})
        print(f"  [{i}/{len(days)}] {D}")

    new = pd.DataFrame(rows)
    old = pd.read_csv(EXIST, encoding="utf-8-sig")
    h = pd.concat([old, new], ignore_index=True)
    h["err"] = h.pred - h.actual
    h.to_csv(OUT / "res_pct_ablation_hourly3_2026-10-20_to_2026-12-03.csv",
             index=False, encoding="utf-8-sig")

    daily = (h.groupby(["arm", "operating_day"])
             .apply(lambda g: pd.Series({"rmse": float(np.sqrt((g.err ** 2).mean())),
                                         "mae": float(g.err.abs().mean()),
                                         "bias": float(g.err.mean())}), include_groups=False)
             .reset_index())
    daily.to_csv(OUT / "res_pct_ablation_daily3_2026-10-20_to_2026-12-03.csv",
                 index=False, encoding="utf-8-sig")

    arms = ["base13", "base13+res_pct", ARM]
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
    print(f"\nwritten {OUT}/res_pct_ablation_*3*")
    return 0


if __name__ == "__main__":
    sys.exit(main())
