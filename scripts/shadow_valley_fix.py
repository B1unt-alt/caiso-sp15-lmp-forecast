#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""测试影子模型「午间谷底系统性高估」的几种修法（全部滚动、无未来信息）。

影子模型定义复用 `predict_both_models.shadow_predict`。
修法只用 D 之前已实现日期的残差，或只改训练损失，不碰 D 日实际值。

对比方案：
  base                 原样
  resid14-17 x0.8      近 N 日同小时残差均值 × 0.8，只改 HE14–17
  resid9,14-16 x0.8    同上，改 HE9 与 HE14–16
  resid9,14-16 x1.0    不收缩
  scale9-16 x0.85      午间整体乘 0.85（静态）
  quantile q0.35        HE9–16 用分位数损失重训，其余小时原样

用法：
  python scripts/shadow_valley_fix.py --start 2026-11-05 --end 2026-11-26
  python scripts/shadow_valley_fix.py --reuse          # 复用已缓存的预测
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data_raw" / "panel" / "面板回归-最终确定版本 (2)(2).csv"
WIDE = ROOT / "data_raw" / "combined" / "master_wide_hourly.csv.gz"
OUTDIR = ROOT / "outputs" / "catboost_rolling"
LA = "America/Los_Angeles"


def load_pbm():
    spec = importlib.util.spec_from_file_location(
        "pbm", ROOT / "scripts" / "predict_both_models.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def to_series(local: pd.Series, values) -> pd.Series:
    """把 24 个预测值按 hour_ending 对齐（冬令时 HE = hour+1）。"""
    he = pd.to_datetime(local, utc=True).dt.tz_convert(LA).dt.hour + 1
    s = pd.Series(pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(),
                  index=he.to_numpy())
    return s.sort_index().reindex(range(1, 25))


def run_shadow(pbm, frame: pd.DataFrame) -> pd.Series:
    with threadpool_limits(limits=1, user_api="blas"):
        res = pbm.shadow_predict(frame)
    return to_series(res["interval_start_local"], res[pbm.TARGET])


def run_quantile(pbm, frame: pd.DataFrame, alpha: float) -> pd.Series:
    """同一个 70/30 结构，但用分位数损失训练（对谷底更保守）。"""
    from catboost import CatBoostRegressor
    from lightgbm import LGBMRegressor
    train, test_x, local, cut, feats = pbm._prep(frame)
    with threadpool_limits(limits=1, user_api="blas"):
        cats, lgbs = [], []
        for s in pbm.MAIN_SEEDS:
            cats.append(CatBoostRegressor(**{**pbm.CAT_MAIN, "random_seed": s,
                                             "loss_function": f"Quantile:alpha={alpha}"})
                        .fit(train[feats], train[pbm.TARGET]).predict(test_x))
            lgbs.append(LGBMRegressor(**{**pbm.LGB_SHADOW, "random_state": s,
                                         "objective": "quantile", "alpha": alpha})
                        .fit(train[feats], train[pbm.TARGET]).predict(test_x))
        pred = pbm.MAIN_W_CAT * np.mean(cats, axis=0) + (1 - pbm.MAIN_W_CAT) * np.mean(lgbs, axis=0)
    return to_series(local.iloc[cut:].reset_index(drop=True), pred)


def rmse(p: pd.Series, a: pd.Series) -> float:
    e = (p - a).dropna()
    return float(np.sqrt((e ** 2).mean())) if len(e) else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-11-05")
    ap.add_argument("--end", default=None)
    ap.add_argument("--lookback", type=int, default=7)
    ap.add_argument("--alpha", type=float, default=0.35)
    ap.add_argument("--reuse", action="store_true")
    args = ap.parse_args()

    pbm = load_pbm()
    panel = pd.read_csv(PANEL, encoding="utf-8-sig")
    day_arr = (pd.to_datetime(panel["interval_start_local"], utc=True)
               .dt.tz_convert(LA).dt.strftime("%Y-%m-%d")).to_numpy()
    all_days = sorted(set(day_arr))
    end = args.end or all_days[-1]
    targets = [d for d in all_days if args.start <= d <= end]

    cache = OUTDIR / f"shadow_arm_preds_{targets[0]}_{targets[-1]}.csv"
    if args.reuse and cache.exists():
        P = pd.read_csv(cache, encoding="utf-8-sig")
        qcol = [c for c in P.columns if c.startswith("q")][0]
    else:
        rows = []
        for i, d in enumerate(targets, 1):
            frame = panel[day_arr <= d]
            base = run_shadow(pbm, frame)
            q = run_quantile(pbm, frame, args.alpha)
            rows.append(pd.DataFrame({"operating_day": d, "hour_ending": base.index,
                                      "base": base.to_numpy(), f"q{args.alpha}": q.to_numpy()}))
            print(f"  [{i}/{len(targets)}] {d} done", flush=True)
        P = pd.concat(rows, ignore_index=True)
        P.to_csv(cache, index=False, encoding="utf-8-sig")
        qcol = f"q{args.alpha}"

    wide = pd.read_csv(WIDE, usecols=["operating_day", "hour_ending", "da_lmp"])
    actual = wide.pivot(index="operating_day", columns="hour_ending", values="da_lmp")
    piv = P.pivot(index="operating_day", columns="hour_ending", values="base")
    qpiv = P.pivot(index="operating_day", columns="hour_ending", values=qcol)
    days = sorted(piv.index)
    actual = actual.reindex(index=days, columns=range(1, 25))
    resid = piv.sub(actual)

    mid = range(9, 17)
    arm_names = ["base", "resid14-17 x0.8", "resid9,14-16 x0.8", "resid9,14-16 x1.0",
                 "resid15-16 x0.8", "resid15-16 x1.0",
                 "softfloor T25 f4 k0.75", "softfloor T20 f2 k0.8",
                 "resid15-16 x0.8 + softfloor", "scale9-16 x0.85",
                 f"quantile q{args.alpha}"]
    arms: dict[str, dict[str, pd.Series]] = {k: {} for k in arm_names}

    def softfloor(s: pd.Series, T: float, floor: float, k: float) -> pd.Series:
        out = s.copy()
        for h in mid:
            v = s[h]
            out[h] = np.where(v < T, floor + k * (np.asarray(v) - floor), v)
        return out

    for i, d in enumerate(days):
        prev = days[max(0, i - args.lookback):i]
        b = piv.loc[d]
        arms["base"][d] = b
        arms[f"quantile q{args.alpha}"][d] = b.where(~b.index.isin(mid), qpiv.loc[d])
        arms["scale9-16 x0.85"][d] = b.where(~b.index.isin(mid), b * 0.85)
        arms["softfloor T25 f4 k0.75"][d] = softfloor(b, 25, 4, 0.75)
        arms["softfloor T20 f2 k0.8"][d] = softfloor(b, 20, 2, 0.8)
        if len(prev) < args.lookback:
            for k in ["resid14-17 x0.8", "resid9,14-16 x0.8", "resid9,14-16 x1.0",
                      "resid15-16 x0.8", "resid15-16 x1.0", "resid15-16 x0.8 + softfloor"]:
                arms[k][d] = b
            continue
        c = resid.loc[prev].mean()
        for name, hours, shrink in [("resid14-17 x0.8", [14, 15, 16, 17], 0.8),
                                    ("resid9,14-16 x0.8", [9, 14, 15, 16], 0.8),
                                    ("resid9,14-16 x1.0", [9, 14, 15, 16], 1.0),
                                    ("resid15-16 x0.8", [15, 16], 0.8),
                                    ("resid15-16 x1.0", [15, 16], 1.0)]:
            adj = b.copy()
            for h in hours:
                adj[h] = b[h] - c[h] * shrink
            arms[name][d] = adj
        combo = b.copy()
        for h in (15, 16):
            combo[h] = b[h] - c[h] * 0.8
        arms["resid15-16 x0.8 + softfloor"][d] = softfloor(combo, 25, 4, 0.75)

    eval_days = days[args.lookback:]
    base_rm = {d: rmse(arms["base"][d], actual.loc[d]) for d in eval_days}
    out = []
    for name, ser in arms.items():
        r = {d: rmse(ser[d], actual.loc[d]) for d in eval_days}
        e = pd.concat([(ser[d] - actual.loc[d]).dropna() for d in eval_days])
        out.append({"arm": name, "日均RMSE": np.mean(list(r.values())),
                    "中位": np.median(list(r.values())), "最差": np.max(list(r.values())),
                    "MAE": float(e.abs().mean()), "偏差": float(e.mean()),
                    "优于base天数": int(sum(r[d] < base_rm[d] for d in eval_days))})
    R = pd.DataFrame(out).sort_values("日均RMSE")
    print(f"\n评估窗口 {eval_days[0]} ~ {eval_days[-1]}（{len(eval_days)} 天；前 {args.lookback} 天只做校准热身）\n")
    print(R.round(4).to_string(index=False))
    R.to_csv(OUTDIR / "shadow_valley_arms.csv", index=False, encoding="utf-8-sig")

    print("\nHE9-16 pooled RMSE")
    for name, ser in arms.items():
        e = pd.concat([(ser[d][9:17] - actual.loc[d][9:17]).dropna() for d in eval_days])
        print(f"  {name:20s} RMSE {np.sqrt((e ** 2).mean()):.3f}  bias {e.mean():+.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
