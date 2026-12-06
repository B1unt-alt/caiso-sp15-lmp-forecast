#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""M3：午间低价/负价概率门控。

分类器：LightGBM，训练集 = 2024-01-01 起、D 之前、HE9–16 的全部小时；
标签可选 lmp<5（低价）或 lmp<0（负价）；特征与影子模型一致（含 timestamp）。
调整：只作用于 D 日的 HE9–16，按概率 P 收缩或封顶，其余小时不动。
评估：2026-11-03 ~ 12-02，与影子 raw 对比；不改生产。
"""
from __future__ import annotations

import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
WIDE = ROOT / "data_raw" / "combined" / "master_wide_hourly.csv.gz"
SHADOW = ROOT / "outputs" / "catboost_rolling" / "window_backtest_hourly_2026-10-10_to_2026-12-02.csv"
OUT = ROOT / "outputs" / "feature_analysis"
LA = ZoneInfo("America/Los_Angeles")
START = "2024-01-01"
TEST_START, TEST_END = "2026-11-03", "2026-12-02"
HOURS = tuple(range(9, 17))

FEATS = ["hour_ending", "month", "weekday", "is_weekend", "is_holiday",
         "load_2da_mw", "load_7da_mw", "solar_dam_mw", "wind_dam_mw",
         "renewable_dam_mw", "residual_load_2da_mw", "timestamp_unix_s"]
CLF = dict(n_estimators=300, learning_rate=0.05, num_leaves=8, max_depth=4,
           min_child_samples=20, subsample=0.9, colsample_bytree=0.9,
           class_weight="balanced", random_state=42, n_jobs=2, verbosity=-1)


def load_frame() -> pd.DataFrame:
    w = pd.read_csv(WIDE, usecols=["operating_day", "hour_ending", "interval_start_local",
                                   "month", "weekday", "is_weekend", "is_holiday",
                                   "load_2da_mw", "load_7da_mw", "solar_dam_mw", "wind_dam_mw",
                                   "ren_dam_mw", "residual_load_2da_mw", "da_lmp"])
    w = w.rename(columns={"ren_dam_mw": "renewable_dam_mw"})
    local = pd.to_datetime(w["interval_start_local"], utc=True).dt.tz_convert(LA)
    w["timestamp_unix_s"] = local.map(lambda t: np.nan if pd.isna(t) else int(t.timestamp()))
    return w.sort_values(["operating_day", "hour_ending"]).reset_index(drop=True)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_frame()
    sh = pd.read_csv(SHADOW)
    sh = sh[sh.window == "exp"][["operating_day", "hour_ending", "pred", "actual"]]
    sh = sh.rename(columns={"pred": "shadow", "actual": "actual_sh"})

    days = sorted(d for d in df.operating_day.unique() if TEST_START <= d <= TEST_END)
    print(f"test days {len(days)}")

    # 逐日训练分类器，保存 D 日 HE9-16 的概率
    probs = {}
    aucs = []
    for i, D in enumerate(days, 1):
        tr = df[(df.operating_day >= START) & (df.operating_day < D)
                & df.hour_ending.isin(HOURS) & np.isfinite(df.da_lmp)].copy()
        te = df[(df.operating_day == D) & df.hour_ending.isin(HOURS)].copy()
        for label, name in ((5.0, "low5"), (0.0, "neg0")):
            y = (tr.da_lmp < label).astype(int)
            m = LGBMClassifier(**CLF).fit(tr[FEATS].fillna(tr[FEATS].median()), y)
            p = m.predict_proba(te[FEATS].fillna(tr[FEATS].median()))[:, 1]
            for h, pv in zip(te.hour_ending.astype(int), p):
                probs[(D, h, name)] = float(pv)
            if name == "low5":
                yy = (te.da_lmp < 5).astype(int)
                if yy.nunique() > 1:
                    aucs.append(float(roc_auc_score(yy, p)))
        print(f"  [{i}/{len(days)}] {D}")
    print(f"  classifier AUC (low5, 有正负样本的天): {np.mean(aucs):.3f}  n={len(aucs)}")

    base = sh[sh.operating_day.between(TEST_START, TEST_END)].copy()
    base["m3_low5"] = [probs.get((r.operating_day, int(r.hour_ending), "low5"), np.nan)
                       for r in base.itertuples()]
    base["m3_neg0"] = [probs.get((r.operating_day, int(r.hour_ending), "neg0"), np.nan)
                       for r in base.itertuples()]

    rows = []
    variants = []
    # 收缩规则
    for name in ("low5", "neg0"):
        for p0 in (0.2, 0.4):
            for lam in (0.5, 0.8, 1.0):
                for cap in (25.0, 1e9):
                    variants.append((f"{name}_shrink_p{p0}_l{lam}_cap{cap:g}", name, "shrink",
                                     dict(p0=p0, lam=lam, cap=cap)))
        for delta in (5.0, 10.0, 15.0):
            variants.append((f"{name}_sub_d{delta:g}", name, "sub", dict(delta=delta)))
        for thr in (0.4, 0.6):
            for capv in (0.0, 3.0, 5.0):
                variants.append((f"{name}_capT{thr}_c{capv:g}", name, "cap",
                                 dict(thr=thr, cap=capv)))

    for vname, pcol, kind, kw in variants:
        d = base.copy()
        p = d["m3_" + pcol].fillna(0.0)
        pred = d["shadow"].astype(float).copy()
        hh = d["hour_ending"].isin(HOURS)
        if kind == "shrink":
            f = ((p - kw["p0"]) / (1 - kw["p0"])).clip(lower=0.0)
            adj = pred * (1 - kw["lam"] * f)
            adj = np.where(pred < kw["cap"], adj, pred)
            pred = pd.Series(np.where(hh, adj, pred), index=d.index)
        elif kind == "sub":
            pred = pd.Series(np.where(hh, pred - kw["delta"] * p, pred), index=d.index)
        else:
            adj = np.where(p > kw["thr"], np.minimum(pred, kw["cap"]), pred)
            pred = pd.Series(np.where(hh, adj, pred), index=d.index)
        e = pred - d.actual_sh
        daily = d.assign(e2=e ** 2).groupby("operating_day").e2.mean() ** 0.5
        rows.append({"variant": vname, "mean": daily.mean(), "median": daily.median(),
                     "worst": daily.max(), "last10": daily.iloc[-10:].mean(),
                     "last5": daily.iloc[-5:].mean(), "bias": float(e.mean())})

    # 基线与现行校准
    e = base.shadow - base.actual_sh
    daily = base.assign(e2=e ** 2).groupby("operating_day").e2.mean() ** 0.5
    rows.append({"variant": "shadow_raw", "mean": daily.mean(), "median": daily.median(),
                 "worst": daily.max(), "last10": daily.iloc[-10:].mean(),
                 "last5": daily.iloc[-5:].mean(), "bias": float(e.mean())})
    # 现行校准：近 7 日 HE15-16 残差均值 ×0.8
    P = sh.pivot(index="operating_day", columns="hour_ending", values="shadow").sort_index()
    A = sh.pivot(index="operating_day", columns="hour_ending", values="actual_sh").sort_index()
    cal = []
    alld = list(P.index)
    for D in alld:
        i = alld.index(D)
        pred = P.loc[D].copy()
        if i >= 7:
            hist = alld[i - 7:i]
            for h in (15, 16):
                if h in pred.index:
                    vals = [P.loc[x, h] - A.loc[x, h] for x in hist]
                    pred[h] = pred[h] - float(np.mean(vals) * 0.8)
        cal.append(pred)
    C = pd.DataFrame(cal, index=P.index)
    m = base.merge(C.stack().rename("cal").reset_index(), on=["operating_day", "hour_ending"], how="left")
    e = m.cal - m.actual_sh
    daily = m.assign(e2=e ** 2).groupby("operating_day").e2.mean() ** 0.5
    rows.append({"variant": "current_cal", "mean": daily.mean(), "median": daily.median(),
                 "worst": daily.max(), "last10": daily.iloc[-10:].mean(),
                 "last5": daily.iloc[-5:].mean(), "bias": float(e.mean())})

    s = pd.DataFrame(rows).sort_values("mean")
    s.round(4).to_csv(OUT / "m3_summary.csv", index=False, encoding="utf-8-sig")
    base.to_csv(OUT / "m3_probs.csv", index=False, encoding="utf-8-sig")
    print("\n[M3 低价门控] 按日均 RMSE（前 15）")
    print(s.head(15).round(3).to_string(index=False))
    print("\n[对照]")
    print(s[s.variant.isin(["shadow_raw", "current_cal"])].round(3).to_string(index=False))

    # 关键日的概率
    key = base[base.operating_day.isin(["2026-11-14", "2026-11-17", "2026-11-20", "2026-11-21", "2026-11-27"])]
    print("\n[关键日 P(low5) 均值]")
    print(key.groupby("operating_day")[["m3_low5", "m3_neg0"]].mean().round(3).to_string())
    print(f"\nwritten {OUT}/m3_*")
    return 0


if __name__ == "__main__":
    sys.exit(main())
