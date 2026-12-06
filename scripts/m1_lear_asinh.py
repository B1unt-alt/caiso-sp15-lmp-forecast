#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""M1：asinh + LEAR（逐小时 LASSO）对照影子模型。

特征（全部截止前可得）：
  lag24/48/72/168  同小时 D-1/D-2/D-3/D-7 的 DA 价格
  dmean1/2/7       D-1/D-2/D-7 的 DA 日均价
  load_2da/7da、solar/wind/ren DAM、residual_2da
  weekday/month dummies、is_weekend、is_holiday、t_days

目标变换：asinh((p - median)/scale)，scale = 1.4826*MAD；可关闭。
逐小时训练（24 个 Lasso），alpha 在 2026-11-01 之前的数据上用 LassoCV 选一次。

评估：2026-11-03 ~ 12-02，与影子（window_backtest exp）同窗口对比；
另给滚动 7 日 level ratio 校正版。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LassoCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
WIDE = ROOT / "data_raw" / "combined" / "master_wide_hourly.csv.gz"
SHADOW = ROOT / "outputs" / "catboost_rolling" / "window_backtest_hourly_2026-10-10_to_2026-12-02.csv"
OUT = ROOT / "outputs" / "feature_analysis"
START = pd.Timestamp("2024-01-01")
ALPHA_CUTOFF = pd.Timestamp("2026-11-01")
TEST_START = "2026-10-20"
EVAL_START = "2026-11-03"
EVAL_END = "2026-12-02"
LAGS = (1, 2, 3, 7)
DMEANS = (1, 2, 7)


def build_frame() -> pd.DataFrame:
    usecols = ["operating_day", "hour_ending", "da_lmp", "load_2da_mw", "load_7da_mw",
               "solar_dam_mw", "wind_dam_mw", "ren_dam_mw", "residual_load_2da_mw",
               "weekday", "is_weekend", "is_holiday", "month"]
    w = pd.read_csv(WIDE, usecols=usecols)
    w["day"] = pd.to_datetime(w["operating_day"])
    price = w.pivot(index="day", columns="hour_ending", values="da_lmp")
    full = pd.date_range(START, pd.Timestamp("2026-12-02"), freq="D")
    price = price.reindex(full)
    dmean = price.mean(axis=1).where(price.count(axis=1) >= 20)

    base = w[["day", "hour_ending", "da_lmp", "load_2da_mw", "load_7da_mw",
              "solar_dam_mw", "wind_dam_mw", "ren_dam_mw", "residual_load_2da_mw",
              "weekday", "is_weekend", "is_holiday", "month"]].copy()

    for k in LAGS:
        lg = price.shift(k).stack(dropna=False).rename(f"lag{k*24}").reset_index()
        lg.columns = ["day", "hour_ending", f"lag{k*24}"]
        base = base.merge(lg, on=["day", "hour_ending"], how="left")
    for k in DMEANS:
        dm = dmean.shift(k).rename(f"dmean{k}")
        base[f"dmean{k}"] = base["day"].map(dm)
    base["t_days"] = (base["day"] - START).dt.days
    return base


def feature_cols(df: pd.DataFrame) -> list[str]:
    cont = [f"lag{k*24}" for k in LAGS] + [f"dmean{k}" for k in DMEANS] + [
        "load_2da_mw", "load_7da_mw", "solar_dam_mw", "wind_dam_mw", "ren_dam_mw",
        "residual_load_2da_mw", "t_days", "is_weekend", "is_holiday"]
    dummies = [c for c in df.columns if c.startswith(("wd_", "mo_"))]
    return cont, dummies


def add_dummies(df: pd.DataFrame) -> pd.DataFrame:
    d = pd.get_dummies(df["weekday"].astype(int), prefix="wd", drop_first=True, dtype=float)
    m = pd.get_dummies(df["month"].astype(int), prefix="mo", drop_first=True, dtype=float)
    return pd.concat([df, d, m], axis=1)


def fit_predict_day(df: pd.DataFrame, D: pd.Timestamp, alpha: float, vst: bool,
                    cont: list[str], dummies: list[str]) -> pd.Series:
    train = df[(df.day < D) & (df.day >= START) & np.isfinite(df.da_lmp)].copy()
    test = df[df.day == D].copy()
    feats = cont + dummies
    out = pd.Series(index=test["hour_ending"].values, dtype=float)
    if vst:
        med = float(train.da_lmp.median())
        mad = float((train.da_lmp - med).abs().median()) * 1.4826
        scale = mad if mad > 1e-9 else float(train.da_lmp.std())
        y_all = pd.Series(np.arcsinh((train.da_lmp - med) / scale), index=train.index)
    else:
        med, scale = 0.0, 1.0
        y_all = pd.Series(train.da_lmp.values, index=train.index)
    for h in sorted(test.hour_ending.unique()):
        tr = train[train.hour_ending == h]
        te = test[test.hour_ending == h]
        if len(te) == 0:
            continue
        X = tr[feats].copy().fillna(tr[feats].median()).fillna(0.0)
        Xt = te[feats].copy().fillna(tr[feats].median()).fillna(0.0)
        sc = StandardScaler().fit(X)
        model = Lasso(alpha=alpha, max_iter=20000).fit(sc.transform(X), y_all.loc[tr.index])
        yhat = model.predict(sc.transform(Xt))
        pred = med + scale * np.sinh(yhat) if vst else yhat
        out.loc[te.hour_ending.values] = pred
    return out


def choose_alpha(df: pd.DataFrame, vst: bool, cont: list[str], dummies: list[str]) -> float:
    train = df[(df.day < ALPHA_CUTOFF) & (df.day >= START) & np.isfinite(df.da_lmp)].copy()
    feats = cont + dummies
    alphas = []
    for h in sorted(train.hour_ending.unique()):
        tr = train[train.hour_ending == h]
        if len(tr) < 200:
            continue
        X = tr[feats].fillna(tr[feats].median()).fillna(0.0)
        sc = StandardScaler().fit(X)
        if vst:
            med = float(tr.da_lmp.median())
            mad = float((tr.da_lmp - med).abs().median()) * 1.4826
            scale = mad if mad > 1e-9 else float(tr.da_lmp.std())
            y = np.arcsinh((tr.da_lmp - med) / scale)
        else:
            y = tr.da_lmp.values
        cv = TimeSeriesSplit(n_splits=4)
        m = LassoCV(alphas=np.logspace(-4, 1, 24), cv=cv, max_iter=20000, n_jobs=1).fit(sc.transform(X), y)
        alphas.append(m.alpha_)
    a = float(np.median(alphas))
    print(f"  alpha(vst={vst}) = {a:.4f}  (n={len(alphas)})")
    return a


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    df = add_dummies(build_frame())
    cont, dummies = feature_cols(df)
    print(f"rows {len(df)}  features {len(cont)+len(dummies)}")

    results = {}
    for vst in (True, False):
        alpha = choose_alpha(df, vst, cont, dummies)
        days = sorted(df[(df.day >= pd.Timestamp(TEST_START)) & (df.day <= pd.Timestamp(EVAL_END))].day.unique())
        rows = []
        for D in days:
            pred = fit_predict_day(df, D, alpha, vst, cont, dummies)
            act = df[df.day == D].set_index("hour_ending").da_lmp
            for h in pred.index:
                rows.append({"operating_day": D.strftime("%Y-%m-%d"), "hour_ending": int(h),
                             "pred": float(pred[h]), "actual": float(act.get(h, np.nan))})
        r = pd.DataFrame(rows)
        tag = "asinh" if vst else "raw"
        r.to_csv(OUT / f"m1_{tag}_hourly.csv", index=False, encoding="utf-8-sig")
        results[tag] = r
        print(f"  {tag}: {len(r)} rows, {r.operating_day.nunique()} days")

    # 影子预测
    sh = pd.read_csv(SHADOW)
    sh = sh[sh.window == "exp"][["operating_day", "hour_ending", "pred", "actual"]]
    sh = sh.rename(columns={"pred": "shadow"})

    # 评估
    def daily_rmse(d, col):
        e = d[col] - d.actual
        return d.assign(e2=e ** 2).groupby("operating_day").e2.mean() ** 0.5

    summ = []
    for tag, r in results.items():
        m = r.merge(sh, on=["operating_day", "hour_ending"], suffixes=("", "_sh"))
        m = m[(m.operating_day >= EVAL_START) & (m.operating_day <= EVAL_END)]
        # 滚动 7 日 level ratio（用 M1 自身历史预测/实际）
        ratio = {}
        all_days = sorted(m.operating_day.unique())
        for i, D in enumerate(all_days):
            hist = all_days[max(0, i - 7):i]
            if len(hist) < 7:
                ratio[D] = 1.0
            else:
                hh = m[m.operating_day.isin(hist)]
                ratio[D] = float(hh.actual.mean() / max(hh.pred.mean(), 1e-6))
        m["pred_ratio"] = m.apply(lambda x: x.pred * ratio[x.operating_day], axis=1)
        for col, label in (("pred", f"m1_{tag}"), ("pred_ratio", f"m1_{tag}+ratio"),
                           ("shadow", "shadow")):
            d = daily_rmse(m, col)
            summ.append({"method": label, "mean": d.mean(), "median": d.median(),
                         "worst": d.max(), "last10": d.iloc[-10:].mean(),
                         "last5": d.iloc[-5:].mean(), "bias": float((m[col] - m.actual).mean())})
        # 融合
        for w in (0.3, 0.5, 0.7):
            m[f"blend{w}"] = w * m.pred + (1 - w) * m.shadow
            d = daily_rmse(m, f"blend{w}")
            summ.append({"method": f"blend_{tag}_w{w}", "mean": d.mean(), "median": d.median(),
                         "worst": d.max(), "last10": d.iloc[-10:].mean(),
                         "last5": d.iloc[-5:].mean(), "bias": float((m[f"blend{w}"] - m.actual).mean())})
        m.to_csv(OUT / f"m1_{tag}_vs_shadow.csv", index=False, encoding="utf-8-sig")

    s = pd.DataFrame(summ).sort_values("mean")
    s.round(4).to_csv(OUT / "m1_summary.csv", index=False, encoding="utf-8-sig")
    print("\n[M1 vs shadow] 日均 RMSE（2026-11-03~12-02）")
    print(s.round(3).to_string(index=False))
    print(f"\nwritten {OUT}/m1_*")
    return 0


if __name__ == "__main__":
    sys.exit(main())
