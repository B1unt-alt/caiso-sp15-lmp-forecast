#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Two-column midday-feature backtest (30 days, 3 seeds).

mid2 = base13 + mid_res_min + mid_res_mean (single model, global use).
base13 predictions are reused from dayfeat_backtest (same code/seeds/data),
so this run only trains the mid2 arm.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "feature_analysis"
TAG = "2026-11-03_to_2026-12-02"
BASE_CSV = OUT / f"dayfeat_hourly_{TAG}.csv"


def load_dfb():
    spec = importlib.util.spec_from_file_location(
        "dfb", ROOT / "scripts" / "dayfeat_backtest.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    dfb = load_dfb()
    df = dfb.load_frame()
    days = df["operating_day"].to_numpy()
    test_days = sorted(d for d in pd.unique(days) if "2026-11-03" <= d <= "2026-12-02")
    feats = dfb.BASE + ["mid_res_min", "mid_res_mean"]

    base = pd.read_csv(BASE_CSV, encoding="utf-8-sig")
    base = base[base.arm == "base13"][["operating_day", "hour_ending", "actual", "pred"]]
    base = base.rename(columns={"pred": "base13"})

    rows = []
    for di, D in enumerate(test_days, 1):
        need = feats + [dfb.TARGET]
        train_mask = ((days >= dfb.TRAIN_START) & (days < D)
                      & np.isfinite(df[need]).all(axis=1).to_numpy())
        test_mask = (days == D) & np.isfinite(df[feats]).all(axis=1).to_numpy()
        train, test = df[train_mask].copy(), df[test_mask].copy()
        pred = dfb.fit_predict(train, test, feats)
        for he, p in zip(test["hour_ending"], pred):
            rows.append({"operating_day": D, "hour_ending": int(he), "pred_mid2": float(p)})
        print(f"  [{di}/{len(test_days)}] {D}", flush=True)

    m = pd.DataFrame(rows).merge(base, on=["operating_day", "hour_ending"], how="inner")
    m["err_base"] = m.base13 - m.actual
    m["err_mid2"] = m.pred_mid2 - m.actual

    def daily(col: str) -> pd.Series:
        return m.groupby("operating_day").apply(
            lambda g: np.sqrt(np.mean((g[col] - g.actual) ** 2)),
            include_groups=False)

    b, md = daily("base13"), daily("pred_mid2")
    diff = md - b
    t = stats.ttest_rel(md, b)
    w = stats.wilcoxon(md, b)
    rng = np.random.default_rng(0)
    bs = [diff.sample(len(diff), replace=True).mean() for _ in range(5000)]

    m["blk"] = pd.cut(m.hour_ending, [0, 8, 16, 24],
                      labels=["HE1-8", "HE9-16", "HE17-24"])
    blocks = []
    for arm, col in (("base13", "base13"), ("mid2", "pred_mid2")):
        for blk, g in m.groupby("blk", observed=True):
            blocks.append({"arm": arm, "blk": str(blk),
                           "rmse": float(np.sqrt(np.mean((g[col] - g.actual) ** 2))),
                           "bias": float((g[col] - g.actual).mean())})
    blocks = pd.DataFrame(blocks)

    summ = pd.DataFrame([
        {"arm": "base13", "daily_rmse_mean": b.mean(), "daily_rmse_median": b.median(),
         "daily_rmse_worst": b.max(), "bias": m.err_base.mean()},
        {"arm": "mid2", "daily_rmse_mean": md.mean(), "daily_rmse_median": md.median(),
         "daily_rmse_worst": md.max(), "bias": m.err_mid2.mean()},
    ])

    m.to_csv(OUT / f"midfeat_hourly_{TAG}.csv", index=False, encoding="utf-8-sig")
    daily_df = pd.DataFrame({"operating_day": b.index, "base13": b.values, "mid2": md.values})
    daily_df["delta"] = daily_df["mid2"] - daily_df["base13"]
    daily_df.to_csv(OUT / f"midfeat_daily_{TAG}.csv", index=False, encoding="utf-8-sig")
    summ.round(4).to_csv(OUT / f"midfeat_summary_{TAG}.csv", index=False, encoding="utf-8-sig")
    blocks.round(4).to_csv(OUT / f"midfeat_block_{TAG}.csv", index=False, encoding="utf-8-sig")

    print("\nSUMMARY")
    print(summ.round(4).to_string(index=False))
    print("\nBLOCK")
    print(blocks.pivot(index="blk", columns="arm", values=["rmse", "bias"]).round(3).to_string())
    print("\nPAIRED mid2 - base13")
    print(f"mean {diff.mean():+.4f}  median {diff.median():+.4f}  "
          f"wins {(diff < 0).sum()}/{len(diff)}  worst {diff.max():+.3f}  best {diff.min():+.3f}")
    print(f"t p={t.pvalue:.4f}  wilcoxon p={w.pvalue:.4f}  "
          f"bootstrap 95% CI [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
    print("segment means:", {
        "all": round(diff.mean(), 3),
        "11-03~11-22": round(diff[diff.index <= "2026-11-22"].mean(), 3),
        "11-23~12-02": round(diff[diff.index >= "2026-11-23"].mean(), 3),
        "last5": round(diff.tail(5).mean(), 3)})
    print("worst 5:\n", diff.sort_values(ascending=False).head(5).round(3).to_string())
    print("best 5:\n", diff.sort_values().head(5).round(3).to_string())
    print(f"written {OUT}/midfeat_*_{TAG}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
