#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""M1 敏感性：不同 alpha 与是否加入 28 日 LTSC 特征。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import m1_lear_asinh as M  # noqa: E402

OUT = ROOT / "outputs" / "feature_analysis"
SHADOW = ROOT / "outputs" / "catboost_rolling" / "window_backtest_hourly_2026-10-10_to_2026-12-02.csv"
EVAL_START, EVAL_END = "2026-11-03", "2026-12-02"


def main() -> int:
    df = M.add_dummies(M.build_frame())
    # 28 日 LTSC：日均价的 28 日滚动均值，滞后 1 天
    dm = df.groupby("day").da_lmp.mean()
    df["ltsc28"] = df["day"].map(dm.rolling(28, min_periods=14).mean().shift(1))

    cont, dummies = M.feature_cols(df)
    sh = pd.read_csv(SHADOW)
    sh = sh[sh.window == "exp"][["operating_day", "hour_ending", "pred", "actual"]]
    sh = sh.rename(columns={"pred": "shadow"})

    days = sorted(df[(df.day >= pd.Timestamp(M.TEST_START)) & (df.day <= pd.Timestamp(EVAL_END))].day.unique())
    rows = []
    for ltsc in (False, True):
        feats = cont + (["ltsc28"] if ltsc else []) + dummies
        for vst in (True, False):
            for alpha in (0.005, 0.02, 0.08, 0.3):
                preds = []
                for D in days:
                    p = M.fit_predict_day(df, D, alpha, vst, feats, [])  # feats 已含 dummies
                    act = df[df.day == D].set_index("hour_ending").da_lmp
                    for h in p.index:
                        preds.append({"operating_day": D.strftime("%Y-%m-%d"),
                                      "hour_ending": int(h), "pred": float(p[h]),
                                      "actual": float(act.get(h, np.nan))})
                d = pd.DataFrame(preds)
                d = d[(d.operating_day >= EVAL_START) & (d.operating_day <= EVAL_END)]
                e = d.pred - d.actual
                daily = d.assign(e2=e ** 2).groupby("operating_day").e2.mean() ** 0.5
                rows.append({"ltsc": ltsc, "vst": vst, "alpha": alpha,
                             "mean": daily.mean(), "median": daily.median(),
                             "worst": daily.max(), "last10": daily.iloc[-10:].mean(),
                             "bias": float(e.mean())})
                print(f"ltsc={ltsc} vst={vst} alpha={alpha}: {daily.mean():.3f}")

    s = pd.DataFrame(rows).sort_values("mean")
    s.round(4).to_csv(OUT / "m1_sensitivity.csv", index=False, encoding="utf-8-sig")
    print("\n[M1 敏感性] 按日均 RMSE")
    print(s.round(3).to_string(index=False))
    print("\nshadow:", round(float((sh[sh.operating_day.between(EVAL_START, EVAL_END)]
                                   .assign(e2=(sh.shadow - sh.actual) ** 2)
                                   .groupby("operating_day").e2.mean() ** 0.5).mean()), 3))
    return 0


if __name__ == "__main__":
    sys.exit(main())
