#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""C1（价格水平门控 + 截断）与 C5（等渗/线性重标定）校准对比。

数据：影子模型逐日滚动预测（3 种子），2026-09-15 ~ 12-02。
评估：2026-10-25 ~ 12-02（39 天），所有方法都有足够历史。
对照：raw（不校准）、current（HE15–16，7 日均值 ×0.8）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "feature_analysis"
SRC1 = ROOT / "outputs" / "catboost_rolling" / "window_backtest_hourly_2026-09-15_to_2026-10-09.csv"
SRC2 = ROOT / "outputs" / "catboost_rolling" / "window_backtest_hourly_2026-10-10_to_2026-12-02.csv"
EVAL_START = "2026-10-25"
EVAL_END = "2026-12-02"
CAL_HOURS = (15, 16)
LOOKBACK = 7
SHRINK = 0.8


def load_hourly() -> pd.DataFrame:
    parts = []
    for p in (SRC1, SRC2):
        d = pd.read_csv(p)
        d = d[d.window == "exp"][["operating_day", "hour_ending", "pred", "actual"]]
        parts.append(d)
    h = pd.concat(parts, ignore_index=True)
    h = h.drop_duplicates(["operating_day", "hour_ending"], keep="last")
    return h.sort_values(["operating_day", "hour_ending"]).reset_index(drop=True)


def pivot(h: pd.DataFrame):
    P = h.pivot(index="operating_day", columns="hour_ending", values="pred").sort_index()
    A = h.pivot(index="operating_day", columns="hour_ending", values="actual").sort_index()
    return P, A


def c1_calibrate(P: pd.DataFrame, A: pd.DataFrame, D: str, T: float | None, k: float,
                 gates: dict[int, float | None] | None = None) -> pd.Series:
    days = list(P.index)
    i = days.index(D)
    hist = days[max(0, i - LOOKBACK):i]
    pred = P.loc[D].copy()
    corr = {h: 0.0 for h in CAL_HOURS}
    if len(hist) == LOOKBACK:
        for h in CAL_HOURS:
            if h not in pred.index or h not in P.columns:
                continue
            gate = T if gates is None else gates.get(h, None)
            if gate is not None and not (pred[h] > gate):
                continue
            vals = [P.loc[d, h] - A.loc[d, h] for d in hist]
            vals = [v for v in vals if np.isfinite(v)]
            if not vals:
                continue
            c = float(np.mean(vals) * SHRINK)
            corr[h] = float(np.clip(c, -k, k))
    for h, c in corr.items():
        if h in pred.index:
            pred[h] = pred[h] - c
    return pred


def fit_iso(P: pd.DataFrame, A: pd.DataFrame, hist: list[str]) -> IsotonicRegression:
    xs = P.loc[hist].values.ravel()
    ys = A.loc[hist].values.ravel()
    ok = np.isfinite(xs) & np.isfinite(ys)
    return IsotonicRegression(increasing=True, out_of_bounds="clip").fit(xs[ok], ys[ok])


def fit_lin(P: pd.DataFrame, A: pd.DataFrame, hist: list[str]):
    xs = P.loc[hist].values.ravel()
    ys = A.loc[hist].values.ravel()
    ok = np.isfinite(xs) & np.isfinite(ys)
    b, a = np.polyfit(xs[ok], ys[ok], 1)
    return float(a), float(b)


def apply_c5(P: pd.DataFrame, A: pd.DataFrame, D: str, kind: str, K: int, lam: float,
             only_hours: tuple[int, ...] | None = None) -> pd.Series:
    days = list(P.index)
    i = days.index(D)
    hist = days[max(0, i - K):i]
    pred = P.loc[D].dropna().copy()
    if len(hist) < K:
        return pred
    if kind == "iso":
        model = fit_iso(P, A, hist)
        raw = pred.values.astype(float)
        fitted = model.predict(raw)
    else:
        a, b = fit_lin(P, A, hist)
        a_s, b_s = lam * a, 1 + lam * (b - 1)
        raw = pred.values.astype(float)
        fitted = a_s + b_s * raw
    out = pred.copy()
    for j, h in enumerate(pred.index):
        if only_hours is not None and h not in only_hours:
            continue
        out[h] = float(pred[h] + lam * (fitted[j] - pred[h]))
    return out


def main() -> int:
    h = load_hourly()
    P, A = pivot(h)
    days = [d for d in P.index if EVAL_START <= d <= EVAL_END]
    print(f"history {P.index.min()} ~ {P.index.max()}  eval days {len(days)}")

    methods = {}
    methods["raw"] = lambda D: P.loc[D]
    methods["current"] = lambda D: c1_calibrate(P, A, D, None, 99.0)
    for T in (10, 15, 20, 25, 30):
        for k in (3, 4, 5, 99):
            methods[f"c1_T{T}_k{k}"] = (lambda D, T=T, k=k: c1_calibrate(P, A, D, T, k))
    for K in (21, 30):
        for lam in (0.3, 0.5, 0.7):
            methods[f"iso_K{K}_l{lam}"] = (lambda D, K=K, lam=lam:
                                           apply_c5(P, A, D, "iso", K, lam))
            methods[f"lin_K{K}_l{lam}"] = (lambda D, K=K, lam=lam:
                                           apply_c5(P, A, D, "lin", K, lam))
    methods["iso_mid_K30_l0.5"] = lambda D: apply_c5(P, A, D, "iso", 30, 0.5, tuple(range(9, 17)))
    methods["lin_mid_K30_l0.5"] = lambda D: apply_c5(P, A, D, "lin", 30, 0.5, tuple(range(9, 17)))
    # 按小时分别门控的 C1 变体（截断 ±4）
    for name, gates in {
        "c1_h15_T10_h16_none_k4": {15: 10, 16: None},
        "c1_h15_T15_h16_none_k4": {15: 15, 16: None},
        "c1_h15_none_h16_T25_k4": {15: None, 16: 25},
        "c1_h15_T10_h16_T25_k4": {15: 10, 16: 25},
        "c1_h15_T10_h16_T20_k4": {15: 10, 16: 20},
    }.items():
        methods[name] = (lambda D, g=gates: c1_calibrate(P, A, D, None, 4, g))

    rows = []
    for name, fn in methods.items():
        for D in days:
            pred = fn(D).reindex(A.columns)
            actual = A.loc[D]
            ok = np.isfinite(pred) & np.isfinite(actual)
            if ok.sum() == 0:
                continue
            e = (pred[ok] - actual[ok])
            rows.append({"method": name, "operating_day": D,
                         "rmse": float(np.sqrt((e ** 2).mean())),
                         "mae": float(e.abs().mean()), "bias": float(e.mean())})
    daily = pd.DataFrame(rows)

    summ = []
    raw_d = daily[daily.method == "raw"].set_index("operating_day").rmse.sort_index()
    cur_d = daily[daily.method == "current"].set_index("operating_day").rmse.sort_index()
    for name in methods:
        d = daily[daily.method == name].sort_values("operating_day")
        r = d.set_index("operating_day").rmse
        common = r.index.intersection(cur_d.index)
        summ.append({
            "method": name,
            "mean": r.mean(), "median": r.median(), "worst": r.max(),
            "last10": r.iloc[-10:].mean(), "last5": r.iloc[-5:].mean(),
            "vs_raw": r.reindex(raw_d.index).mean() - raw_d.mean(),
            "vs_current": r.reindex(common).mean() - cur_d.reindex(common).mean(),
            "wins_vs_current": int((r.reindex(common) < cur_d.reindex(common)).sum()),
            "n_days": len(r),
        })
    summ = pd.DataFrame(summ).sort_values("mean")

    daily.to_csv(OUT / "calib_c1_c5_daily.csv", index=False, encoding="utf-8-sig")
    summ.round(4).to_csv(OUT / "calib_c1_c5_summary.csv", index=False, encoding="utf-8-sig")
    print("\n[校准对比] 按日均 RMSE 排序（前 20）")
    cols = ["method", "mean", "median", "worst", "last10", "last5",
            "vs_raw", "vs_current", "wins_vs_current", "n_days"]
    print(summ[cols].head(20).round(3).to_string(index=False))
    print("\n[对照行]")
    print(summ[summ.method.isin(["raw", "current"])][cols].round(3).to_string(index=False))
    print(f"\nwritten {OUT}/calib_c1_c5_*.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
