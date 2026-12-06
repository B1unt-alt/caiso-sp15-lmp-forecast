#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""12-03 ablation: train the shadow model WITHOUT 2026-12-01/12-02.

The production panel is not modified.  The last 24 rows (12-03) are the
forecast set; all earlier rows are training, minus the two dropped days.
Calibration uses the 7 most recent available days before 12-03 after dropping
12-01/12-02 (i.e. 11-24..11-30), same HE15-16 / shrink 0.8 rule.

Outputs:
  outputs/catboost_rolling/影子校准预测_2026-12-03_去掉1201_1202.csv
  outputs/catboost_rolling/对比_1203_原版_vs_去掉1201_1202.csv
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data_raw" / "panel" / "面板回归-最终确定版本 (2)(2).csv"
OUTDIR = ROOT / "outputs" / "catboost_rolling"
HIST = OUTDIR / "shadow_history.csv"
DAY = "2026-12-03"
DROP = {"2026-12-01", "2026-12-02"}
TARGET = "lmp_dam_usd_mwh"
LA = "America/Los_Angeles"
SHRINK, CAL_HOURS, LOOKBACK = 0.8, (15, 16), 7


def load_pbm():
    spec = importlib.util.spec_from_file_location(
        "pbm", ROOT / "scripts" / "predict_both_models.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    pbm = load_pbm()
    panel = pd.read_csv(PANEL, encoding="utf-8-sig")
    days = (pd.to_datetime(panel["interval_start_local"], utc=True)
            .dt.tz_convert(LA).dt.strftime("%Y-%m-%d"))
    keep = (days <= DAY) & (~days.isin(DROP))
    sub = panel[keep].reset_index(drop=True)
    sub_days = days[keep].reset_index(drop=True)
    assert sub_days.iloc[-24:].eq(DAY).all(), "last 24 rows are not 12-03"

    res = pbm.shadow_predict(sub)
    he = pd.to_numeric(sub["hour_ending"].iloc[-len(res):], errors="coerce").astype(int).to_numpy()
    pred = pd.DataFrame({"operating_day": DAY, "hour_ending": he,
                         "pred": np.asarray(res[TARGET], dtype=float)})
    pred = pred.sort_values("hour_ending").reset_index(drop=True)

    hist = pd.read_csv(HIST, encoding="utf-8-sig")
    prev_all = sorted([d for d in hist.operating_day.unique() if d < DAY and d not in DROP])
    prev_days = prev_all[-LOOKBACK:]
    corr = {h: 0.0 for h in CAL_HOURS}
    note = "历史不足，未校准"
    if len(prev_days) == LOOKBACK:
        h = hist[hist.operating_day.isin(prev_days)].copy()
        h["resid"] = h["pred"] - h["actual"]
        piv = h.pivot_table(index="operating_day", columns="hour_ending", values="resid")
        if not piv.isna().any().any() and len(piv) == LOOKBACK:
            c = piv.mean() * SHRINK
            corr = {k: float(c.get(k, 0.0)) for k in CAL_HOURS}
            note = (f"窗口 {prev_days[0]}~{prev_days[-1]}，"
                    f"HE15 {c.get(15, 0):+.2f} / HE16 {c.get(16, 0):+.2f}")
        else:
            note = "历史残差有空缺，未校准"
    pred["correction"] = pred.hour_ending.map(lambda x: corr.get(x, 0.0))
    pred["pred_cal"] = pred.pred - pred.correction

    out = OUTDIR / f"影子校准预测_{DAY}_去掉1201_1202.csv"
    pred.to_csv(out, index=False, encoding="utf-8-sig")

    base = pd.read_csv(OUTDIR / f"影子校准预测_{DAY}.csv", encoding="utf-8-sig")
    cmp = pred[["hour_ending", "pred", "pred_cal"]].merge(
        base[["hour_ending", "pred", "pred_cal"]], on="hour_ending",
        suffixes=("_drop12", "_base"))
    cmp["delta_raw"] = cmp["pred_drop12"] - cmp["pred_base"]
    cmp["delta_cal"] = cmp["pred_cal_drop12"] - cmp["pred_cal_base"]
    cmp.to_csv(OUTDIR / f"对比_{DAY}_原版_vs_去掉1201_1202.csv", index=False,
               encoding="utf-8-sig")

    print(f"drop {sorted(DROP)}; train rows {len(sub) - 24}; {note}")
    print(f"raw      mean {pred.pred.mean():.3f}  range {pred.pred.min():.2f}~{pred.pred.max():.2f}")
    print(f"cal      mean {pred.pred_cal.mean():.3f}  range {pred.pred_cal.min():.2f}~{pred.pred_cal.max():.2f}")
    print(f"base cal mean {base.pred_cal.mean():.3f}")
    print(f"mean delta (drop12 - base): raw {cmp.delta_raw.mean():+.3f}, cal {cmp.delta_cal.mean():+.3f}")
    print(f"max |delta_cal| {cmp.delta_cal.abs().max():.2f} at HE{int(cmp.loc[cmp.delta_cal.abs().idxmax(), 'hour_ending'])}")
    print("block means (drop12 vs base):")
    b = pd.cut(cmp.hour_ending, [0, 8, 16, 24], labels=["HE1-8", "HE9-16", "HE17-24"])
    print(cmp.groupby(b, observed=True)[["pred_cal_drop12", "pred_cal_base", "delta_cal"]].mean().round(2).to_string())
    print("written", out.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
