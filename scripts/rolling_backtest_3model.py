#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""三模型均权(3) 的逐日滚动回测：每天只用该日之前的样本重训，预测当天。

用法：
  python scripts/rolling_backtest_3model.py --start 2026-10-10 --end 2026-11-23

约束：模型脚本把「最后 24 行」当作预测集，训练集是它之前所有完整行。
夏令时回拨日有 25 个时段，用两个 24 行窗口拼出完整覆盖。
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data_raw" / "panel" / "面板回归-最终确定版本 (2)(2).csv"
OUTDIR = ROOT / "outputs" / "catboost_rolling"
MODEL = ROOT / "scripts" / "三模型均权_直接读取文件(3).py"
LA = "America/Los_Angeles"


def load_model():
    spec = importlib.util.spec_from_file_location("m3", MODEL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # __name__ != "__main__"，不会执行 CLI
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-10-10")
    ap.add_argument("--end", default=None, help="默认面板最后一天")
    ap.add_argument("--windows", default=None,
                    help="逗号分隔的窗口，如 2024-09-01:2024-11-30,2025-09-01:2025-11-30")
    ap.add_argument("--train-start", default=None,
                    help="覆盖模型 TRAIN_START；回测 2024/2025 时设 2024-01-01")
    ap.add_argument("--tag", default=None, help="输出文件名后缀；默认用测试范围")
    ap.add_argument("--panel", default=str(PANEL))
    ap.add_argument("--outdir", default=str(OUTDIR))
    args = ap.parse_args()

    m3 = load_model()
    if args.train_start:
        m3.TRAIN_START = args.train_start
        print("TRAIN_START =", m3.TRAIN_START)
    panel = pd.read_csv(args.panel, encoding="utf-8-sig")
    panel["_t"] = pd.to_datetime(panel["interval_start_local"], utc=True)
    panel = panel.sort_values("_t").reset_index(drop=True)
    panel["_day"] = panel["_t"].dt.tz_convert(LA).dt.strftime("%Y-%m-%d")

    days = sorted(panel["_day"].unique())
    if args.windows:
        ranges = []
        for w in args.windows.split(","):
            a, b = w.split(":")
            ranges.append((a.strip(), b.strip()))
        test_days = sorted({d for d in days for a, b in ranges if a <= d <= b})
        print(f"panel {panel.shape}  days {days[0]} ~ {days[-1]}  windows {ranges} -> {len(test_days)} 天")
    else:
        end = args.end or days[-1]
        test_days = [d for d in days if args.start <= d <= end]
        print(f"panel {panel.shape}  days {days[0]} ~ {days[-1]}  test {test_days[0]} ~ {test_days[-1]} ({len(test_days)} 天)")

    tmpdir = Path(tempfile.mkdtemp())
    rows = []
    for d in test_days:
        hist = panel[panel["_day"] < d].drop(columns=["_t", "_day"])
        day = panel[panel["_day"] == d].drop(columns=["_t", "_day"])
        n = len(day)
        windows = [day] if n == 24 else [day.iloc[:24], day.iloc[1:25]]
        preds = {}
        for wi, win in enumerate(windows):
            src = tmpdir / f"in_{d}_{wi}.csv"
            dst = tmpdir / f"out_{d}_{wi}.csv"
            frame = pd.concat([hist, win], ignore_index=True)
            frame.to_csv(src, index=False, encoding="utf-8-sig")
            m3.predict_last24(src, dst, verbose=False)
            got = pd.read_csv(dst, encoding="utf-8-sig")
            got["_t"] = pd.to_datetime(got["interval_start_local"], utc=True)
            for t, v in zip(got["_t"], got["lmp_dam_usd_mwh"]):
                preds.setdefault(t, v)  # 第一个窗口优先；第二个只补缺的 HE25
        rows.append(preds)
        print(f"  {d}: rows={n} windows={len(windows)} preds={len(preds)}", flush=True)

    pred_map = {}
    for p in rows:
        pred_map.update(p)
    pred = pd.DataFrame({"_t": list(pred_map), "pred": list(pred_map.values())})
    pred["_t"] = pd.to_datetime(pred["_t"], utc=True)

    act = panel[["_t", "_day", "hour_ending", "interval_start_local", "lmp_dam_usd_mwh"]].rename(
        columns={"lmp_dam_usd_mwh": "actual", "_day": "operating_day"})
    m = act.merge(pred, on="_t", how="inner").sort_values("_t")
    m["err"] = m["pred"] - m["actual"]
    m = m[["operating_day", "hour_ending", "interval_start_local", "pred", "actual", "err"]]

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"{test_days[0]}_to_{test_days[-1]}"
    pred_path = outdir / f"三模型均权(3)_rolling_{tag}_predictions.csv"
    m.to_csv(pred_path, index=False, encoding="utf-8-sig")

    ge = m.groupby("operating_day")["err"]
    daily = pd.DataFrame({
        "n": ge.size(),
        "rmse": ge.apply(lambda s: float(np.sqrt((s ** 2).mean()))),
        "mae": ge.apply(lambda s: float(s.abs().mean())),
        "bias": ge.mean(),
    }).reset_index()
    daily_path = outdir / f"三模型均权(3)_rolling_{tag}_daily.csv"
    daily.to_csv(daily_path, index=False, encoding="utf-8-sig")

    e = m["err"]
    print("\n=== 汇总 ===")
    expected = int(act["operating_day"].isin(test_days).sum())
    print(f"覆盖 {len(daily)} 天 / {len(m)} 小时；应有 {expected} 小时，缺 {expected - len(m)}")
    print(f"日均 RMSE（赛事口径）= {daily['rmse'].mean():.4f}")
    print(f"pooled RMSE           = {np.sqrt((e**2).mean()):.4f}")
    print(f"MAE = {e.abs().mean():.4f} | 偏差 = {e.mean():+.4f} | corr = {m['pred'].corr(m['actual']):.4f}")
    print(f"\n{saved_msg(pred_path)}\n{saved_msg(daily_path)}")
    print("\n逐日 RMSE：")
    print(daily.round(3).to_string(index=False))
    return 0


def saved_msg(p: Path) -> str:
    return f"saved {p}"


if __name__ == "__main__":
    sys.exit(main())
