# -*- coding: utf-8 -*-
"""
2026-12-04 早晚肩部下移的分量归因分析。

问题：12-04 早间 HE1-8 / 晚峰 HE17-24 的实际 LMP 比 12-03 低 6-7，
      主模型在肩部高估 4-6。到底是哪个分量造成的？

输出：
  outputs/feature_analysis/1204_shoulder_decomposition.csv
  outputs/feature_analysis/1204_shoulder_context.csv

用法：python scripts/analyze_1204_shoulders.py
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WIDE = os.path.join(ROOT, "data_raw", "combined", "master_wide_hourly.csv.gz")
PRED = os.path.join(ROOT, "outputs", "catboost_rolling", "主模型_候选校准_2026-12-04.csv")
OUTDIR = os.path.join(ROOT, "outputs", "feature_analysis")
DAY = "2026-12-04"
PREV = "2026-12-03"


def blk(h: int) -> str:
    return "early" if h <= 8 else ("mid" if h <= 16 else "eve")


def load_wide() -> pd.DataFrame:
    df = pd.read_csv(WIDE)
    df["operating_day"] = pd.to_datetime(df["operating_day"])
    df = df[df["is_feature_only"].fillna(0).astype(int) == 0].copy()
    df["blk"] = df["hour_ending"].map(blk)
    return df


def main() -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    df = load_wide()
    comp = ["da_lmp", "da_energy", "da_congestion", "da_loss", "da_ghg"]

    # ---------- 1. 分块分解：12-04 vs 12-03 ----------
    d3 = df[df.operating_day == PREV].set_index("hour_ending")
    d4 = df[df.operating_day == DAY].set_index("hour_ending")
    delta = (d4[comp] - d3[comp]).copy()
    delta["blk"] = [blk(h) for h in delta.index]

    rows = []
    for b in ["early", "mid", "eve"]:
        s = delta[delta.blk == b][comp].mean()
        rows.append({
            "block": b,
            "d_lmp": s.da_lmp,
            "d_energy": s.da_energy,
            "d_congestion": s.da_congestion,
            "d_loss": s.da_loss,
            "d_ghg": s.da_ghg,
            "energy_share_of_abs_change": abs(s.da_energy) / (
                abs(s.da_energy) + abs(s.da_congestion) + abs(s.da_loss) + abs(s.da_ghg)
            ),
        })
    dec = pd.DataFrame(rows)
    print("=== 12-03 -> 12-04 分块分量变化 ===")
    print(dec.round(2).to_string(index=False))

    # ---------- 2. 12 月历史水位 ----------
    ctx = []
    for label, mask in [
        ("2024-12", df.operating_day.dt.strftime("%Y-%m") == "2024-12"),
        ("2025-12", df.operating_day.dt.strftime("%Y-%m") == "2025-12"),
        ("2026-12-01..03", df.operating_day.isin(pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-03"]))),
        ("2026-12-04", df.operating_day == DAY),
    ]:
        sub = df[mask]
        for b in ["early", "mid", "eve"]:
            x = sub[sub.blk == b]
            ctx.append({
                "window": label, "block": b, "lmp": x.da_lmp.mean(),
                "energy": x.da_energy.mean(), "congestion": x.da_congestion.mean(),
                "loss": x.da_loss.mean(), "ghg": x.da_ghg.mean(),
            })
    ctx = pd.DataFrame(ctx)
    print("\n=== 12 月水位对照 ===")
    print(ctx.round(2).to_string(index=False))

    # ---------- 3. 肩部 ENERGY 日变化与 CG+LOSS 分位 ----------
    hist = df[df.operating_day >= "2026-09-01"]
    g = hist.groupby(["operating_day", "blk"]).agg(
        energy=("da_energy", "mean"),
        cong=("da_congestion", "mean"),
        loss=("da_loss", "mean"),
    ).reset_index()
    g["cgloss"] = g["cong"] + g["loss"]

    print("\n=== 肩部 ENERGY 日变化 / CG+LOSS 分位（2026-09-01 起）===")
    stats = []
    for b in ["early", "mid", "eve"]:
        s = g[g.blk == b].set_index("operating_day")
        de = s.energy.diff()
        cg = s.cgloss
        cur_de, cur_cg = de.loc[DAY], cg.loc[DAY]
        stats.append({
            "block": b, "d_energy": cur_de,
            "d_energy_pct": 100 * (de.dropna() < cur_de).mean(),
            "cgloss": cur_cg, "cgloss_pct": 100 * (cg < cur_cg).mean(),
            "cgloss_mean": cg.mean(), "cgloss_std": cg.std(),
        })
        print(f"{b}: ΔENERGY={cur_de:+.2f} (pct {100*(de.dropna()<cur_de).mean():.0f}%) | "
              f"CG+LOSS={cur_cg:+.2f} (pct {100*(cg<cur_cg).mean():.0f}%, "
              f"mean {cg.mean():.2f})")
    stats = pd.DataFrame(stats)

    # ---------- 4. 模型预测 vs 实际分量 ----------
    p = pd.read_csv(PRED)
    pcol = next(c for c in ("forecast_main", "pred_cal", "pred") if c in p.columns)
    t = pd.DataFrame({
        "actual_lmp": d4.da_lmp, "energy": d4.da_energy,
        "congestion": d4.da_congestion, "loss": d4.da_loss,
        "pred": p.set_index("hour_ending")[pcol],
    })
    t["blk"] = [blk(h) for h in t.index]
    mg = t.groupby("blk").mean()
    mg["cg_loss"] = mg.congestion + mg.loss
    mg["error"] = mg.pred - mg.actual_lmp
    mg["pred_minus_energy"] = mg.pred - mg.energy
    print("\n=== 主模型校准预测 vs 实际（分块）===")
    print(mg[["actual_lmp", "energy", "cg_loss", "pred", "error", "pred_minus_energy"]].round(2).to_string())

    # ---------- 5. RT 实况（HE1-8，仅当天已发生小时）----------
    rt_rows = []
    try:
        f = glob.glob(os.path.join(ROOT, "data_raw/oasis/lmp_rtm_sp15/csv/*2026-12-04*"))[0]
        rt = pd.read_csv(f)
        rt["OPR_HR"] = rt.OPR_HR.astype(int)
        h = rt.groupby(["OPR_HR", "LMP_TYPE"])["MW"].mean().unstack()
        for hr in h.index:
            if hr > 8:
                continue
            rt_rows.append({
                "hour_ending": hr,
                "da_energy": d4.loc[hr, "da_energy"],
                "rt_energy_MCE": h.loc[hr, "MCE"],
                "da_congestion": d4.loc[hr, "da_congestion"],
                "rt_congestion_MCC": h.loc[hr, "MCC"],
                "da_lmp": d4.loc[hr, "da_lmp"],
                "rt_lmp": h.loc[hr, "LMP"],
            })
    except Exception as exc:  # pragma: no cover
        print("RT 分片不可用:", exc)
    rt_df = pd.DataFrame(rt_rows)
    if len(rt_df):
        print("\n=== 12-04 HE1-8 DA vs RT（5min 均值）===")
        print(rt_df.round(2).to_string(index=False))
        print("均值: rt_energy - da_energy = %+.2f, rt_cong - da_cong = %+.2f"
              % ((rt_df.rt_energy_MCE - rt_df.da_energy).mean(),
                 (rt_df.rt_congestion_MCC - rt_df.da_congestion).mean()))

    # ---------- 6. 落盘 ----------
    dec.to_csv(os.path.join(OUTDIR, "1204_shoulder_decomposition.csv"), index=False, encoding="utf-8-sig")
    ctx.to_csv(os.path.join(OUTDIR, "1204_shoulder_context.csv"), index=False, encoding="utf-8-sig")
    stats.to_csv(os.path.join(OUTDIR, "1204_shoulder_stats.csv"), index=False, encoding="utf-8-sig")
    if len(rt_df):
        rt_df.to_csv(os.path.join(OUTDIR, "1204_shoulder_rt_vs_da.csv"), index=False, encoding="utf-8-sig")
    print(f"\n已写出 {OUTDIR}/1204_shoulder_*.csv")


if __name__ == "__main__":
    main()
