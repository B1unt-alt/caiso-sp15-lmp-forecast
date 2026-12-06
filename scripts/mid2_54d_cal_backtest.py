#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""54-day revalidation (2026-10-10~12-02) with HE15-16 calibration.

Arms
  base_cal  : base13 + rolling 7-day HE15/16 residual calibration (shrink 0.8)
  hyb_cal   : fixed HE9-16 gate (mid2 inside, base13 outside) + same calibration
              applied to the hybrid's HE15/16 predictions (which are mid2).

New predictions 2026-10-03~11-02 are trained here and cached; the 11-03~12-02
predictions are reused from the earlier dayfeat/midfeat backtests.  The first
7 days (10-03~10-09) seed the calibration for 10-10.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "feature_analysis"
TAG = "2026-10-10_to_2026-12-02"
CACHE = OUT / "mid2_54d_newpreds.csv"
NEW_START, NEW_END = "2026-10-03", "2026-11-02"
EVAL_START, EVAL_END = "2026-10-10", "2026-12-02"
SHRINK, CAL_HOURS, LOOKBACK = 0.8, (15, 16), 7


def load_dfb():
    spec = importlib.util.spec_from_file_location(
        "dfb", ROOT / "scripts" / "dayfeat_backtest.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_new(dfb, df):
    days = df["operating_day"].to_numpy()
    test_days = sorted(d for d in pd.unique(days) if NEW_START <= d <= NEW_END)
    arms = {"base13": dfb.BASE,
            "mid2": dfb.BASE + ["mid_res_min", "mid_res_mean"]}
    rows = []
    for di, D in enumerate(test_days, 1):
        for arm, feats in arms.items():
            need = feats + [dfb.TARGET]
            train_mask = ((days >= dfb.TRAIN_START) & (days < D)
                          & np.isfinite(df[need]).all(axis=1).to_numpy())
            test_mask = (days == D) & np.isfinite(df[feats]).all(axis=1).to_numpy()
            train, test = df[train_mask].copy(), df[test_mask].copy()
            pred = dfb.fit_predict(train, test, feats)
            for he, a, p in zip(test["hour_ending"], test[dfb.TARGET], pred):
                rows.append({"operating_day": D, "hour_ending": int(he), "arm": arm,
                             "actual": float(a), "pred": float(p)})
        print(f"  [{di}/{len(test_days)}] {D}", flush=True)
    pd.DataFrame(rows).to_csv(CACHE, index=False, encoding="utf-8-sig")


def load_all():
    new = pd.read_csv(CACHE, encoding="utf-8-sig")
    old = pd.read_csv(OUT / "dayfeat_hourly_2026-11-03_to_2026-12-02.csv", encoding="utf-8-sig")
    base_old = old[old.arm == "base13"][["operating_day", "hour_ending", "actual", "pred"]]
    base_old = base_old.rename(columns={"pred": "base13"})
    mid_old = pd.read_csv(OUT / "midfeat_hourly_2026-11-03_to_2026-12-02.csv", encoding="utf-8-sig")
    mid_old = mid_old[["operating_day", "hour_ending", "pred_mid2"]]

    new_b = new[new.arm == "base13"][["operating_day", "hour_ending", "actual", "pred"]]
    new_b = new_b.rename(columns={"pred": "base13"})
    new_m = new[new.arm == "mid2"][["operating_day", "hour_ending", "pred"]]
    new_m = new_m.rename(columns={"pred": "pred_mid2"})

    old = base_old.merge(mid_old, on=["operating_day", "hour_ending"], how="inner")
    neww = new_b.merge(new_m, on=["operating_day", "hour_ending"], how="inner")
    allx = pd.concat([neww, old], ignore_index=True)
    allx = allx.drop_duplicates(["operating_day", "hour_ending"], keep="last")
    allx["base13"] = pd.to_numeric(allx["base13"], errors="coerce")
    allx["pred_mid2"] = pd.to_numeric(allx["pred_mid2"], errors="coerce")
    allx["hybrid"] = np.where(allx.hour_ending.between(9, 16),
                              allx.pred_mid2, allx.base13)
    return allx.sort_values(["operating_day", "hour_ending"]).reset_index(drop=True)


def calibrate(df: pd.DataFrame, col: str) -> pd.Series:
    """Rolling 7-day HE15/16 residual mean * 0.8; other hours 0."""
    out = pd.Series(0.0, index=df.index)
    days = sorted(d for d in df.operating_day.unique() if EVAL_START <= d <= EVAL_END)
    dts = {d: pd.Timestamp(d) for d in days}
    for D in days:
        prev = {(dts[D] - pd.Timedelta(days=k)).strftime("%Y-%m-%d")
                for k in range(1, LOOKBACK + 1)}
        sub = df[df.operating_day.isin(prev)]
        piv = sub.pivot_table(index="operating_day", columns="hour_ending",
                              values="resid", aggfunc="first")
        if len(piv) != LOOKBACK or not all(h in piv.columns for h in CAL_HOURS):
            continue
        if piv[list(CAL_HOURS)].isna().any().any():
            continue
        c = piv[list(CAL_HOURS)].mean() * SHRINK
        mask = (df.operating_day == D) & df.hour_ending.isin(CAL_HOURS)
        out.loc[mask] = df.loc[mask, "hour_ending"].map(c).astype(float)
    return out


def main() -> int:
    dfb = load_dfb()
    if not CACHE.exists():
        df = dfb.load_frame()
        build_new(dfb, df)
    allx = load_all()
    allx = allx[allx.hour_ending.between(1, 24)].copy()

    # calibration for each arm
    for src, dst in (("base13", "base_cal"), ("hybrid", "hyb_cal")):
        allx["resid"] = allx[src] - allx.actual
        corr = calibrate(allx, src)
        allx[dst] = allx[src] - corr

    ev = allx[(allx.operating_day >= EVAL_START) & (allx.operating_day <= EVAL_END)].copy()

    def daily(col):
        return ev.groupby("operating_day").apply(
            lambda g: np.sqrt(np.mean((g[col] - g.actual) ** 2)),
            include_groups=False)

    arms = ["base13", "base_cal", "hybrid", "hyb_cal"]
    d = {a: daily(a) for a in arms}
    base = d["base_cal"]
    diff = d["hyb_cal"] - base
    t = stats.ttest_rel(d["hyb_cal"], base)
    w = stats.wilcoxon(d["hyb_cal"], base)
    rng = np.random.default_rng(0)
    bs = [diff.sample(len(diff), replace=True).mean() for _ in range(5000)]

    rows = []
    for a in arms:
        e = ev[a] - ev.actual
        rows.append({"arm": a, "daily_rmse_mean": d[a].mean(),
                     "daily_rmse_median": d[a].median(),
                     "daily_rmse_worst": d[a].max(), "bias": e.mean()})
    summ = pd.DataFrame(rows)

    ev["blk"] = pd.cut(ev.hour_ending, [0, 8, 16, 24],
                       labels=["HE1-8", "HE9-16", "HE17-24"])
    blocks = []
    for a in arms:
        for blk, g in ev.groupby("blk", observed=True):
            blocks.append({"arm": a, "blk": str(blk),
                           "rmse": float(np.sqrt(np.mean((g[a] - g.actual) ** 2))),
                           "bias": float((g[a] - g.actual).mean())})
    blocks = pd.DataFrame(blocks)

    ev.to_csv(OUT / f"mid2_54d_hourly_{TAG}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"operating_day": base.index, **{a: d[a].values for a in arms},
                  "delta_hyb_vs_base": diff.values}).to_csv(
        OUT / f"mid2_54d_daily_{TAG}.csv", index=False, encoding="utf-8-sig")
    summ.round(4).to_csv(OUT / f"mid2_54d_summary_{TAG}.csv", index=False,
                         encoding="utf-8-sig")
    blocks.round(4).to_csv(OUT / f"mid2_54d_block_{TAG}.csv", index=False,
                           encoding="utf-8-sig")

    print("\n54-DAY SUMMARY (calibrated highlighted)")
    print(summ.round(4).to_string(index=False))
    print("\nBLOCK")
    print(blocks.pivot(index="blk", columns="arm", values=["rmse", "bias"]).round(3).to_string())
    print("\nPAIRED hyb_cal - base_cal")
    print(f"mean {diff.mean():+.4f}  median {diff.median():+.4f}  "
          f"wins {(diff < 0).sum()}/{len(diff)}  worst {diff.max():+.3f}  best {diff.min():+.3f}")
    print(f"t p={t.pvalue:.4f}  wilcoxon p={w.pvalue:.4f}  "
          f"bootstrap 95% CI [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
    print("segments:", {
        "10-10~11-02": round(diff[diff.index <= "2026-11-02"].mean(), 3),
        "11-03~12-02": round(diff[diff.index >= "2026-11-03"].mean(), 3),
        "last5": round(diff.tail(5).mean(), 3)})
    print("worst 5:\n", diff.sort_values(ascending=False).head(5).round(3).to_string())
    print("best 5:\n", diff.sort_values().head(5).round(3).to_string())
    print(f"\nwritten {OUT}/mid2_54d_*_{TAG}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
