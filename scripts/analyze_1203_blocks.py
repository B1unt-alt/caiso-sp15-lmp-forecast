#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""12-03 分块（早/午/晚）回归对照：我们 vs pred_1203。"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data_raw" / "panel" / "面板回归-最终确定版本 (2)(2).csv"


def blocks(df: pd.DataFrame) -> pd.Series:
    return pd.Series({
        "m_load": df[df.hour_ending.between(1, 8)].load_2da_mw.mean(),
        "m_res": df[df.hour_ending.between(1, 8)].residual_load_2da_mw.mean(),
        "mid_res": df[df.hour_ending.between(9, 16)].residual_load_2da_mw.mean(),
        "e_load": df[df.hour_ending.between(17, 24)].load_2da_mw.mean(),
        "e_res": df[df.hour_ending.between(17, 24)].residual_load_2da_mw.mean(),
    })


def main() -> None:
    p = pd.read_csv(P, encoding="utf-8-sig")
    p["day"] = p["interval_start_local"].astype(str).str[:10]
    d3 = p[p.day == "2026-12-03"].sort_values("hour_ending")
    b3 = blocks(d3)
    print("12-03 blocks:")
    print(b3.round(1).to_string())

    h = p[p.day <= "2026-12-02"].copy()
    bm = h.groupby("day").apply(blocks, include_groups=False)
    pr = h.groupby("day").apply(
        lambda g: pd.Series({
            "m_price": g[g.hour_ending.between(1, 8)].lmp_dam_usd_mwh.mean(),
            "mid_price": g[g.hour_ending.between(9, 16)].lmp_dam_usd_mwh.mean(),
            "e_price": g[g.hour_ending.between(17, 24)].lmp_dam_usd_mwh.mean(),
        }), include_groups=False)
    x = bm.join(pr).dropna()
    for n in (30, 60, 93):
        z = x.iloc[-n:]
        print(f"--- last {n} days ---")
        for blk, feat in (("m", "m_load"), ("mid", "mid_res"), ("e", "e_load")):
            b, a = np.polyfit(z[feat], z[blk + "_price"], 1)
            pred = a + b * b3[feat]
            r2 = np.corrcoef(z[feat], z[blk + "_price"])[0, 1] ** 2
            print(f"{blk:>3}: price = {a:7.1f} + {b:.4f}*{feat:<7} -> {pred:6.1f}  R2={r2:.2f}")

    # 12-03 每块实际（尚未出清，只能看我们的预测）
    for nm, path in (
        ("ours", ROOT / "outputs/catboost_rolling/影子校准预测_2026-12-03.csv"),
    ):
        if path.exists():
            q = pd.read_csv(path)
            q["block"] = np.where(q.hour_ending <= 8, "m", np.where(q.hour_ending <= 16, "mid", "e"))
            print(f"{nm} block means:", q.groupby("block").pred_cal.mean().round(2).to_dict())


if __name__ == "__main__":
    main()
