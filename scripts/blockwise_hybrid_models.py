#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""分时段模型里加入 TabPFN 与 LEAR（独立实验，不改生产）。

沿用 `blockwise_experiment.py` 的协议与分段特征：
  早 HE1–8 = nocal / 中 HE9–16 = slim / 晚 HE17–25 = blockstat
对每个段分别训练三种模型：
  cat      CatBoost（1 种子 400 轮，筛选基准）
  tabpfn   TabPFN v2，CPU，训练集取**最近 900 行**（其设计场景是小样本）
  lear     标准化 + Lasso(0.05)，特征含 D-1/D-2/D-7 同时刻价与日均价
再把预测拼成全天，离线试各种加权。

用法：
  python scripts/blockwise_hybrid_models.py --stage screen
  python scripts/blockwise_hybrid_models.py --stage screen --days 48
"""
from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import blockwise_experiment as bx  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

OUT = ROOT / "outputs" / "blockwise" / "hybrid"
B1, B2 = 8, 16
BLOCK_FEATS = {"early": "nocal", "mid": "slim", "eve": "blockstat"}

LAGS = [1, 2, 3, 7]
LAG_FEATS = ([f"lag{k}_same" for k in LAGS]
             + [f"lag{k}_dmean" for k in LAGS] + ["dmean_lag_all"])


# ---------------------------------------------------------------- 滞后价格

def add_lags(df: pd.DataFrame, price: pd.DataFrame) -> pd.DataFrame:
    """price: index=operating_day, columns=hour_ending。"""
    idx = pd.date_range(price.index.min(), price.index.max(), freq="D")
    p = price.copy()
    p.index = pd.to_datetime(p.index)
    p = p.reindex(idx)
    dmean = p.mean(axis=1)
    shifted = {k: p.shift(k) for k in LAGS}
    dm = {k: dmean.shift(k) for k in LAGS}
    d = df.copy()
    days = pd.to_datetime(d.operating_day)
    hrs = d.hour_ending.astype(int)
    for k in LAGS:
        s = shifted[k].stack()
        s.index.names = ["day", "hour_ending"]
        key = pd.MultiIndex.from_arrays([days, hrs])
        d[f"lag{k}_same"] = s.reindex(key).to_numpy()
        d[f"lag{k}_dmean"] = pd.Series(days).map(dm[k]).to_numpy()
    # 最近 7 天日均价的均值（含 D-1）
    d["dmean_lag_all"] = 0.0
    for k in LAGS:
        d["dmean_lag_all"] += d[f"lag{k}_dmean"].fillna(0.0) / len(LAGS)
    return d


def price_matrix() -> pd.DataFrame:
    w = pd.read_csv(ROOT / "data_raw/combined/master_wide_hourly.csv.gz",
                    usecols=["operating_day", "hour_ending", "da_lmp"])
    w["operating_day"] = w["operating_day"].astype(str)
    return w.pivot_table(index="operating_day", columns="hour_ending", values="da_lmp")


# ---------------------------------------------------------------- 模型

def fit_cat(tr, te, feats, seed=42, iters=400):
    return bx.fit_cat(tr, te, feats, iters=iters, seed=seed)


def fit_tabpfn(tr, te, feats, max_rows=900, n_est=2):
    from catboost import CatBoostRegressor  # noqa: F401  (确保 OMP 已初始化)
    from tabpfn import TabPFNRegressor

    tr = tr.sort_values(["operating_day", "hour_ending"]).tail(max_rows)
    x = tr[feats].astype(float)
    med = x.median()
    x = x.fillna(med).fillna(0.0)
    xt = te[feats].astype(float).fillna(med).fillna(0.0)
    m = TabPFNRegressor(device="cpu", n_estimators=n_est, random_state=42)
    m.fit(x.to_numpy(), tr[bx.base.TARGET].to_numpy())
    return m.predict(xt.to_numpy())


def fit_lear(tr, te, feats, alpha=0.05):
    x = tr[feats].astype(float)
    med = x.median()
    x = x.fillna(med).fillna(0.0)
    xt = te[feats].astype(float).fillna(med).fillna(0.0)
    m = make_pipeline(StandardScaler(),
                      Lasso(alpha=alpha, max_iter=20000, random_state=42))
    m.fit(x.to_numpy(), tr[bx.base.TARGET].to_numpy())
    return m.predict(xt.to_numpy())


# ---------------------------------------------------------------- 跑

def run(days: list[str], models: list[str]) -> pd.DataFrame:
    prod, hist = bx.build_frames()
    price = price_matrix()
    prod = add_lags(prod, price)
    hist = add_lags(hist, price)
    rows = []
    for i, day in enumerate(days, 1):
        tr_all = bx.train_for_day(prod, hist, day)
        te = prod[prod.operating_day == day].copy()
        for block, hours in bx.block_hours(B1, B2).items():
            tr = tr_all[tr_all.hour_ending.isin(hours)]
            mask = te.hour_ending.isin(hours)
            if not mask.any():
                continue
            base_feats = bx.FEATURE_SETS[BLOCK_FEATS[block]]
            for name in models:
                if name == "cat":
                    pred = fit_cat(tr, te[mask], base_feats)
                elif name == "tabpfn":
                    pred = fit_tabpfn(tr, te[mask], base_feats)
                elif name == "lear":
                    pred = fit_lear(tr, te[mask], base_feats + LAG_FEATS)
                else:
                    raise SystemExit(name)
                for h, a, p in zip(te.loc[mask, "hour_ending"].astype(int),
                                   te.loc[mask, bx.base.TARGET], pred):
                    rows.append({"operating_day": day, "hour_ending": int(h),
                                 "block": block, "model": name,
                                 "actual": float(a), "pred": float(p)})
        if i % 4 == 0 or i == len(days):
            print(f"  [{i}/{len(days)}] {day}")
    return pd.DataFrame(rows)


def run_pointwise(days: list[str], models: list[str]) -> pd.DataFrame:
    """对照：同样三种模型，但全天一个模型（不分段）。"""
    prod, hist = bx.build_frames()
    price = price_matrix()
    prod = add_lags(prod, price)
    hist = add_lags(hist, price)
    rows = []
    for i, day in enumerate(days, 1):
        tr = bx.train_for_day(prod, hist, day)
        te = prod[prod.operating_day == day].copy()
        for name in models:
            if name == "cat":
                pred = fit_cat(tr, te, bx.F_PROD)
            elif name == "tabpfn":
                pred = fit_tabpfn(tr, te, bx.F_PROD, max_rows=900)
            elif name == "lear":
                pred = fit_lear(tr, te, bx.F_PROD + LAG_FEATS)
            else:
                raise SystemExit(name)
            for h, a, p in zip(te.hour_ending.astype(int), te[bx.base.TARGET], pred):
                rows.append({"operating_day": day, "hour_ending": int(h),
                             "block": "all", "model": name,
                             "actual": float(a), "pred": float(p)})
        if i % 4 == 0 or i == len(days):
            print(f"  [{i}/{len(days)}] {day}")
    return pd.DataFrame(rows)


def report(h: pd.DataFrame) -> None:
    h = h.copy()
    h["err"] = h.pred - h.actual
    per = (h.groupby(["operating_day", "block", "model"])
           .apply(lambda g: np.sqrt((g.err ** 2).mean()), include_groups=False)
           .rename("rmse").reset_index())
    print("\n[段内 RMSE（逐日 RMSE 再平均，与 blockwise_experiment 同口径）]")
    print(per.groupby(["block", "model"]).rmse.mean().unstack().round(4).to_string())

    print("\n[全天 RMSE（拼成 24h 后逐日再平均）]")
    day = (h.groupby(["operating_day", "model"])
           .apply(lambda g: np.sqrt((g.err ** 2).mean()), include_groups=False)
           .rename("rmse").reset_index())
    for m in sorted(h.model.unique()):
        d = day[day.model == m].rmse
        print(f"  {m:<8} 日均 {d.mean():.4f}  中位 {d.median():.3f}  最差 {d.max():.3f}")

    # 最优两两/三路加权（步长 0.1）
    models = sorted(h.model.unique())
    if len(models) >= 2:
        wide = h.pivot_table(index=["operating_day", "hour_ending"],
                             columns="model", values="pred").reset_index()
        act = h.drop_duplicates(["operating_day", "hour_ending"])[
            ["operating_day", "hour_ending", "actual"]]
        wide = wide.merge(act, on=["operating_day", "hour_ending"])

        def score(p: pd.Series) -> float:
            e = p - wide.actual
            return float(pd.DataFrame({"day": wide.operating_day, "e2": e ** 2})
                         .groupby("day").e2.mean().pow(0.5).mean())

        best = []
        grid = np.arange(0, 1.001, 0.1)
        if len(models) == 2:
            a, b = models
            for w in grid:
                best.append((round(score(w * wide[a] + (1 - w) * wide[b]), 4),
                             f"{a}={w:.1f} {b}={1-w:.1f}"))
        else:
            for wa in grid:
                for wb in grid:
                    wc = 1 - wa - wb
                    if wc < -1e-9:
                        continue
                    p = (wa * wide[models[0]] + wb * wide[models[1]]
                         + wc * wide[models[2]])
                    best.append((round(score(p), 4),
                                 f"{models[0]}={wa:.1f} {models[1]}={wb:.1f} "
                                 f"{models[2]}={wc:.1f}"))
        best.sort()
        print("\n[最优加权 Top 8]")
        for v, lab in best[:8]:
            print(f"  {v:.4f}  {lab}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="screen", choices=["screen"])
    ap.add_argument("--days", type=int, default=32, help="32=选参窗口, 48=全窗口")
    ap.add_argument("--models", default="cat,tabpfn,lear")
    ap.add_argument("--pointwise", action="store_true",
                    help="不分段，全天一个模型（对照）")
    args = ap.parse_args()
    models = args.models.split(",")

    if args.days >= 48:
        days = sorted(d for d in bx.production_reference().operating_day.unique()
                      if bx.FULL_START <= d <= bx.FULL_END)
    else:
        days = sorted(d for d in bx.production_reference().operating_day.unique()
                      if bx.SEL_START <= d <= bx.SEL_END)
    print(f"days {len(days)}  models {models}  partition 早1-{B1}/中{B1+1}-{B2}/晚{B2+1}-25")
    t0 = time.time()
    h = run_pointwise(days, models) if args.pointwise else run(days, models)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = ("point_" if args.pointwise else "") + f"{len(days)}d_" + "-".join(models)
    h.to_csv(OUT / f"preds_{tag}.csv", index=False, encoding="utf-8-sig")
    report(h)
    print(f"\n用时 {time.time()-t0:.0f}s -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
