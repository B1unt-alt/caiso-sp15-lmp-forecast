#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""逐日滚动评估影子模型（与主模型同口径对照）。

影子模型 = 3 种子 70% CatBoost(600/0.08/depth4) + 30% LightGBM，
定义直接复用 `predict_both_models.py`（same 代码，不另写一份参数）。

对每个运行日 D：只取 operating_day <= D 的面板行调用预测函数，
函数把最后 24 行当作预测集，因此 D 的真实 LMP 不进入训练。

用法：
  python scripts/eval_shadow_rolling.py                       # 默认最近 7 天
  python scripts/eval_shadow_rolling.py --start 2026-11-20 --end 2026-11-26
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data_raw" / "panel" / "面板回归-最终确定版本 (2)(2).csv"
WIDE = ROOT / "data_raw" / "combined" / "master_wide_hourly.csv.gz"
OUTDIR = ROOT / "outputs" / "catboost_rolling"
LA = "America/Los_Angeles"


def load_module():
    spec = importlib.util.spec_from_file_location(
        "pbm", ROOT / "scripts" / "predict_both_models.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def metrics(pred: pd.Series, act: pd.Series) -> dict:
    e = pred - act
    return {"rmse": float(np.sqrt((e ** 2).mean())), "mae": float(e.abs().mean()),
            "bias": float(e.mean()), "maxabs": float(e.abs().max()), "n": int(len(e))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--panel", default=str(PANEL))
    ap.add_argument("--wide", default=str(WIDE))
    args = ap.parse_args()

    pbm = load_module()
    panel = pd.read_csv(args.panel, encoding="utf-8-sig")
    # 单独保存日期序列，不给面板加列——predict 函数要求除时间列外全部可转数值
    day_arr = (pd.to_datetime(panel["interval_start_local"], utc=True)
               .dt.tz_convert(LA).dt.strftime("%Y-%m-%d")).to_numpy()
    days = sorted(set(day_arr))
    end = args.end or days[-1]
    start = args.start or sorted(d for d in days if d <= end)[-7]
    targets = [d for d in days if start <= d <= end]

    wide = pd.read_csv(args.wide, usecols=["operating_day", "hour_ending", "da_lmp"])
    rows, daily = [], []
    for d in targets:
        frame = panel[day_arr <= d]
        sh = pbm.shadow_predict(frame)
        mn = pbm.main_predict(frame)
        for name, res in (("shadow", sh), ("main", mn)):
            he = (pd.to_datetime(res["interval_start_local"], utc=True)
                  .dt.tz_convert(LA).dt.hour + 1).to_numpy()
            rows.append(pd.DataFrame({"operating_day": d, "hour_ending": he,
                                      "model": name, "pred": res["lmp_dam_usd_mwh"].to_numpy()}))
    pred = pd.concat(rows, ignore_index=True)
    m = pred.merge(wide, on=["operating_day", "hour_ending"], how="left")
    m["err"] = m.pred - m.da_lmp
    for (d, model), g in m.groupby(["operating_day", "model"], sort=True):
        daily.append({"operating_day": d, "model": model, **metrics(g.pred, g.da_lmp)})
    daily_df = pd.DataFrame(daily).sort_values(["operating_day", "model"])

    outdir = Path(args.outdir if hasattr(args, "outdir") else OUTDIR)
    m.to_csv(outdir / "影子vs主模型_逐小时_近7日.csv", index=False, encoding="utf-8-sig")
    daily_df.to_csv(outdir / "影子vs主模型_逐日_近7日.csv", index=False, encoding="utf-8-sig")

    piv = daily_df.pivot(index="operating_day", columns="model", values="rmse")
    print(f"窗口 {targets[0]} ~ {targets[-1]}  ({len(targets)} 天)\n")
    print("逐日 RMSE（赛事口径，24 小时/天）")
    print(piv.round(4).to_string())
    print()
    for model in ("shadow", "main"):
        s = piv[model]
        print(f"{model:7s} 日均 RMSE {s.mean():.4f} | 中位 {s.median():.4f} | 最差 {s.max():.4f} | "
              f"优于对方 {int((s < piv['main' if model == 'shadow' else 'shadow']).sum())}/{len(s)} 天")
    print()
    for model in ("shadow", "main"):
        sub = daily_df[daily_df.model == model]
        print(f"{model:7s} MAE {sub.mae.mean():.4f} | bias {sub.bias.mean():+.4f}")
    print(f"\nwritten {outdir / '影子vs主模型_逐小时_近7日.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
