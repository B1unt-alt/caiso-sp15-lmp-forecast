#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""拥堵（MCC）代理可行性检验。

问题：模型看不到 MCC，而午间误差 43% 来自午间段、且 11-23~25 的午间差异
完全由 MCC 摆动造成。这里检验：宽表里现有的 ATC / outage / 负荷 / 风光，
在「D-1 10:00 截止」约束下，能否解释 MCC。

关键约束：
  - 运行日 D 的 ATC/AS/SLRS 是 D-1 13:00 出清后才发布 → 不能直接用；
    只能用 shift(24) 的 D-1 值。
  - outage 属计划检修，理论上提前发布，但同时测与滞后都测一下。
  - 风光 DAM、load_2da 对 D 日可用。

用法：python scripts/congestion_proxy_check.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WIDE = ROOT / "data_raw" / "combined" / "master_wide_hourly.csv.gz"

ATC = ["atc_mean_mw", "atc_min_mw", "atc_CISO_NET_IMPORT_ITC", "atc_CISO_NET_EXPORT_ITC",
       "atc_IID_SCE_ITC", "atc_IID_SDGE_ITC", "atc_ELDORADO_ITC", "atc_PALOVRDE_ITC",
       "atc_SYLMAR_AC_ITC"]
OTHER = ["outage_curtailed_mw", "outage_n", "residual_load_2da_mw", "load_2da_mw",
         "solar_dam_mw", "wind_dam_mw"]


def main() -> None:
    w = pd.read_csv(WIDE)
    w = w[(w.is_feature_only == 0) & w.da_congestion.notna()].copy()
    w = w.sort_values(["operating_day", "hour_ending"]).reset_index(drop=True)
    w["dt"] = pd.to_datetime(w.operating_day) + pd.to_timedelta(w.hour_ending - 1, unit="h")
    w = w.sort_values("dt").reset_index(drop=True)

    lines = []
    add = lines.append

    # ---------- 1) MCC 对 LMP 的解释力 ----------
    midday = w[w.hour_ending.between(10, 16)]
    add("=== 1) MCC 对 LMP 的解释力 ===")
    for name, sub in [("全天", w), ("午间 HE10-16", midday)]:
        r2 = np.corrcoef(sub.da_congestion, sub.da_lmp)[0, 1] ** 2
        add(f"  {name:12s} corr(MCC,LMP)={np.corrcoef(sub.da_congestion, sub.da_lmp)[0,1]:+.3f}  R^2={r2:.3f}"
            f"  std(MCC)={sub.da_congestion.std():.1f}  std(LMP)={sub.da_lmp.std():.1f}")
    add(f"  午间 MCC 均值 {midday.da_congestion.mean():.1f}，负值占比 {100*(midday.da_congestion<0).mean():.1f}%")
    add("")

    # ---------- 2) 候选代理与 MCC 的相关（午间） ----------
    cands = [c for c in ATC + OTHER if c in w.columns]
    add("=== 2) 候选代理与午间 MCC 的相关 ===")
    add(f"{'变量':28s}{'同时相关':>10s}{'滞后1天相关':>14s}")
    rows = []
    for c in cands:
        x = midday[c]
        if x.notna().sum() < 50:
            continue
        r0 = x.corr(midday.da_congestion)
        lag = midday[c].shift(24)  # 24 行 = 前一天同小时（数据连续）
        r1 = lag.corr(midday.da_congestion)
        rows.append((c, r0, r1))
        add(f"{c:28s}{r0:+10.3f}{r1:+14.3f}")
    add("")
    add("  注：'滞后1天' = 用 D-1 同小时的值预测 D，符合截止约束；'同时' 只是上界。")
    add("")

    # ---------- 3) 本周（11-23~25）午间具体数值 ----------
    add("=== 3) 本周午间 MCC 与关键代理 ===")
    key = [c for c in ["atc_CISO_NET_IMPORT_ITC", "atc_CISO_NET_EXPORT_ITC", "atc_ELDORADO_ITC",
                       "atc_IID_SCE_ITC", "outage_curtailed_mw", "residual_load_2da_mw"] if c in w.columns]
    tbl = []
    for d in ["2026-11-23", "2026-11-24", "2026-11-25"]:
        s = w[(w.operating_day == d) & (w.hour_ending.between(10, 16))]
        rec = {"day": d, "MCC": round(s.da_congestion.mean(), 2), "LMP": round(s.da_lmp.mean(), 2)}
        for c in key:
            rec[c.replace("atc_", "")] = round(s[c].mean(), 1) if c in s else None
        tbl.append(rec)
    add(pd.DataFrame(tbl).to_string(index=False))
    add("")

    # ---------- 4) 可预测性：滞后特征 -> MCC ----------
    add("=== 4) 用『截止前可得』特征预测午间 MCC（LightGBM，前向切分）===")
    mid = midday.copy()
    feats = []
    for c in cands:
        mid[f"lag24_{c}"] = mid[c].shift(24)
        feats.append(f"lag24_{c}")
    for c in ["residual_load_2da_mw", "solar_dam_mw", "wind_dam_mw", "load_2da_mw"]:
        if c in mid.columns:
            feats.append(c)  # 对 D 日可用
    mid["month"] = pd.to_datetime(mid.operating_day).dt.month
    mid["wd"] = pd.to_datetime(mid.operating_day).dt.weekday
    mid["he"] = mid.hour_ending
    feats += ["month", "wd", "he"]
    data = mid.dropna(subset=["da_congestion"] + feats)
    train = data[data.operating_day < "2026-11-11"]
    test = data[data.operating_day >= "2026-11-11"]
    add(f"  样本 训练 {len(train)} / 测试 {len(test)}")
    try:
        from lightgbm import LGBMRegressor
        m = LGBMRegressor(n_estimators=300, learning_rate=0.05, max_depth=3,
                          num_leaves=8, min_child_samples=20, random_state=42, verbosity=-1)
        m.fit(train[feats], train.da_congestion)
        pred = m.predict(test[feats])
        r2 = 1 - ((test.da_congestion - pred) ** 2).sum() / ((test.da_congestion - test.da_congestion.mean()) ** 2).sum()
        rmse = float(np.sqrt(((test.da_congestion - pred) ** 2).mean()))
        base = float(np.sqrt(((test.da_congestion - train.da_congestion.mean()) ** 2).mean()))
        add(f"  测试期 OOS R^2 = {r2:.3f} | 模型 RMSE = {rmse:.2f} | 常数均值基线 RMSE = {base:.2f}")
        imp = pd.Series(m.feature_importances_, index=feats).sort_values(ascending=False).head(8)
        add("  重要特征 Top8: " + ", ".join(f"{k}={v}" for k, v in imp.items()))
    except Exception as e:  # noqa: BLE001
        add(f"  LightGBM 失败: {e}")

    out = ROOT / "data_raw" / "experiments" / "congestion_proxy_check.txt"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
