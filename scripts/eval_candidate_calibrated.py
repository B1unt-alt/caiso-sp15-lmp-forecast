#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""候选模型（res_pct_share + 同月）在「HE15–16 校准」下的 RMSE 评估。

对照四组：
  1) base13                    原始
  2) base13 + HE15–16 校准      （近 7 日同小时残差均值 × 0.8）
  3) 候选（res_pct_share+同月） 原始
  4) 候选 + HE15–16 校准

窗口：2026-10-20 ~ 12-03、近 14 天（11-20~12-03）、近 7 天（11-27~12-03）。
校准需要 7 天历史残差，故额外生成 2026-10-13 ~ 10-19 的预测作为种子
（10-20~12-03 的逐时预测直接复用 share_pct_ablation_hourly 已有结果，保证与
CLAUDE.md 第 0 节的数字一致）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ablate_residual_pct as base  # noqa: E402
import ablate_res_pct_share as share  # noqa: E402
from predict_1203_year_window import build_panel_from_wide  # noqa: E402

OUT = ROOT / "outputs" / "feature_analysis"
EXIST = OUT / "share_pct_ablation_hourly_2026-10-20_to_2026-12-03.csv"
SEED_START = "2026-10-13"
EVAL_START = "2026-10-20"
EVAL_END = "2026-12-03"
LOOKBACK, SHRINK, CAL_HOURS = 7, 0.8, (15, 16)
ARMS = {
    "base13": (base.BASE, False),
    "cand": (base.BASE + ["res_pct_share"], True),
}


def seed_predictions(prod: pd.DataFrame, w: pd.DataFrame) -> pd.DataFrame:
    """生成 10-13~10-19 的两个臂预测（仅为校准播种）。"""
    days = sorted(d for d in prod.operating_day.unique()
                  if SEED_START <= d < EVAL_START)
    print(f"seed days {len(days)}: {days[0]} ~ {days[-1]}")
    rows = []
    with threadpool_limits(limits=1, user_api="blas"):
        for i, D in enumerate(days, 1):
            m = int(D[5:7])
            test = prod[prod.operating_day == D]
            cur = prod[(prod.operating_day >= base.TRAIN_START)
                       & (prod.operating_day < D) & np.isfinite(prod[base.TARGET])]
            same = w[w.year.isin([2024, 2025]) & (w.month == m)
                     & np.isfinite(w[base.TARGET])]
            for arm, (feats, use_same) in ARMS.items():
                tr = pd.concat([cur, same], ignore_index=True) if use_same else cur
                pred = base.fit_predict(tr, test, feats)
                for hh, aa, pp in zip(test.hour_ending.astype(int),
                                      test[base.TARGET], pred):
                    rows.append({"operating_day": D, "hour_ending": int(hh),
                                 "arm": arm, "actual": float(aa), "pred": float(pp)})
            print(f"  [{i}/{len(days)}] {D}")
    return pd.DataFrame(rows)


def calibrate(h: pd.DataFrame) -> pd.DataFrame:
    """按生产口径：近 7 日同小时残差均值 × 0.8，只改 HE15–16。"""
    out = []
    for arm, g in h.groupby("arm"):
        g = g.copy()
        g["resid"] = g.pred - g.actual
        piv = g.pivot_table(index="operating_day", columns="hour_ending", values="resid")
        days = sorted(piv.index)
        corr = {d: {hh: 0.0 for hh in CAL_HOURS} for d in days}
        for D in days:
            prev = [d for d in days if d < D][-LOOKBACK:]
            if len(prev) < LOOKBACK:
                continue
            ok = all(np.isfinite(piv.loc[d, hh]) for d in prev for hh in CAL_HOURS)
            if not ok:
                continue
            for hh in CAL_HOURS:
                c = float(piv.loc[prev, hh].mean()) * SHRINK
                corr[D][hh] = c
        g["correction"] = [corr.get(d, {}).get(int(hh), 0.0)
                           for d, hh in zip(g.operating_day, g.hour_ending)]
        g["pred_cal"] = g.pred - g.correction
        out.append(g)
    return pd.concat(out, ignore_index=True)


def daily_rmse(g: pd.DataFrame, col: str) -> pd.Series:
    return g.groupby("operating_day")[col].apply(lambda x: float(np.sqrt((x ** 2).mean())))


def main() -> int:
    prod = share.add_shared_pct(base.load_panel())
    w = build_panel_from_wide()
    w["operating_day"] = w["operating_day"].astype(str)
    w["year"] = w["operating_day"].str[:4].astype(int)
    w["month"] = w["month"].astype(int)
    w = share.add_shared_pct(w)
    local = pd.to_datetime(w["interval_start_local"], utc=True).dt.tz_convert(base.LA)
    w["timestamp_unix_s"] = local.map(lambda t: np.nan if pd.isna(t) else int(t.timestamp()))

    seed = seed_predictions(prod, w)

    exist = pd.read_csv(EXIST, encoding="utf-8-sig")
    exist = exist[exist.arm.isin(["base13", "base13+res_pct_share+same"])]
    exist["arm"] = exist.arm.map({"base13": "base13",
                                  "base13+res_pct_share+same": "cand"})
    exist = exist[["operating_day", "hour_ending", "arm", "actual", "pred"]]
    h = pd.concat([seed, exist], ignore_index=True)
    h["operating_day"] = h.operating_day.astype(str)
    h = h.sort_values(["arm", "operating_day", "hour_ending"]).reset_index(drop=True)

    h = calibrate(h)
    h["err_raw"] = h.pred - h.actual
    h["err_cal"] = h.pred_cal - h.actual
    h = h[h.operating_day.between(EVAL_START, EVAL_END)]
    h.to_csv(OUT / "candidate_cal_hourly_2026-10-20_to_2026-12-03.csv",
             index=False, encoding="utf-8-sig")

    wdays = [("10-20 ~ 12-03", "2026-10-20", "2026-12-03"),
             ("近14天 11-20~12-03", "2026-11-20", "2026-12-03"),
             ("近7天 11-27~12-03", "2026-11-27", "2026-12-03")]

    table = []
    for arm in ARMS:
        g = h[h.arm == arm]
        for ver, col in (("原版", "err_raw"), ("校准", "err_cal")):
            dr = daily_rmse(g.assign(e=g[col]), "e")
            for lab, s, e in wdays:
                x = dr[(dr.index >= s) & (dr.index <= e)]
                pooled = float(np.sqrt((g[(g.operating_day >= s)
                                         & (g.operating_day <= e)][col] ** 2).mean()))
                table.append({"arm": arm, "version": ver, "window": lab,
                              "daily_mean_rmse": float(x.mean()),
                              "daily_median": float(x.median()),
                              "pooled_rmse": pooled,
                              "bias": float(g[(g.operating_day >= s)
                                              & (g.operating_day <= e)][col].mean())})
    t = pd.DataFrame(table)
    t.to_csv(OUT / "candidate_cal_summary_2026-10-20_to_2026-12-03.csv",
             index=False, encoding="utf-8-sig")

    print("\n[日均 RMSE]（赛事口径：逐日 RMSE 再平均）")
    hdr = f"{'窗口':<20}{'base13原版':>12}{'base13校准':>12}{'候选原版':>12}{'候选校准':>12}"
    print(hdr)
    for lab, _, _ in wdays:
        vals = []
        for arm in ("base13", "cand"):
            for ver in ("原版", "校准"):
                vals.append(t[(t.arm == arm) & (t.version == ver)
                              & (t.window == lab)].daily_mean_rmse.iloc[0])
        print(f"{lab:<20}{vals[0]:>12.3f}{vals[1]:>12.3f}{vals[2]:>12.3f}{vals[3]:>12.3f}")

    print("\n[pooled RMSE]（全部小时直接算）")
    print(hdr)
    for lab, _, _ in wdays:
        vals = []
        for arm in ("base13", "cand"):
            for ver in ("原版", "校准"):
                vals.append(t[(t.arm == arm) & (t.version == ver)
                              & (t.window == lab)].pooled_rmse.iloc[0])
        print(f"{lab:<20}{vals[0]:>12.3f}{vals[1]:>12.3f}{vals[2]:>12.3f}{vals[3]:>12.3f}")

    print("\n[中位日 RMSE]")
    print(hdr)
    for lab, _, _ in wdays:
        vals = []
        for arm in ("base13", "cand"):
            for ver in ("原版", "校准"):
                vals.append(t[(t.arm == arm) & (t.version == ver)
                              & (t.window == lab)].daily_median.iloc[0])
        print(f"{lab:<20}{vals[0]:>12.3f}{vals[1]:>12.3f}{vals[2]:>12.3f}{vals[3]:>12.3f}")

    # 逐日胜负（全窗口）
    piv = h.pivot_table(index="operating_day", columns="arm", values="err_raw")  # placeholder
    d = h.groupby(["arm", "operating_day"]).apply(
        lambda g: pd.Series({"raw": float(np.sqrt((g.err_raw ** 2).mean())),
                             "cal": float(np.sqrt((g.err_cal ** 2).mean()))}),
        include_groups=False).reset_index()
    p = d.pivot(index="operating_day", columns="arm")
    print("\n[逐日胜负 · 全窗口 45 天]")
    print(f"候选校准 vs base13 校准：更好 {(p[('cal','cand')] < p[('cal','base13')]).sum()}/45，"
          f"平均差 {(p[('cal','cand')] - p[('cal','base13')]).mean():+.3f}")
    print(f"候选校准 vs base13 原版：更好 {(p[('cal','cand')] < p[('raw','base13')]).sum()}/45，"
          f"平均差 {(p[('cal','cand')] - p[('raw','base13')]).mean():+.3f}")
    for arm in ("base13", "cand"):
        print(f"{arm}: 校准优于原版 {(p[('cal',arm)] < p[('raw',arm)]).sum()}/45，"
              f"平均差 {(p[('cal',arm)] - p[('raw',arm)]).mean():+.3f}")

    print("\n[校准量 · 全窗口逐日均值]")
    for arm in ("base13", "cand"):
        g = h[h.arm == arm]
        cc = g[g.hour_ending.isin(CAL_HOURS)].groupby("hour_ending").correction.mean()
        print(f"{arm}: HE15 {cc.get(15, 0):+.3f}  HE16 {cc.get(16, 0):+.3f}")

    print(f"\nwritten {OUT}/candidate_cal_*")
    return 0


if __name__ == "__main__":
    sys.exit(main())
