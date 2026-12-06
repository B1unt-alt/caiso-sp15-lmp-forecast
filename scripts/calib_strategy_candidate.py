#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""候选模型（res_pct_share + 同月）的校准策略实验。

对候选逐时预测做多组「近 N 日同小时残差」校准：
  - 小时集合：HE15-16 / HE14-17 / HE9-16 / HE1-8 / 全小时 / 组合
  - 统计量：均值 / 中位数
  - 收缩：0.5 / 0.8 / 1.0
  - 截断：±4
  - 回看：5 / 7 / 10 / 14 天
  - 门控：≥5/7 或 ≥6/7 同号；价格下限门控

预测直接复用 share_pct_ablation（10-20~12-03）+ 额外生成 10-06~10-19 作为
长回看窗口的种子；各策略只看 D 之前的残差，无未来信息。
另做「10-20~11-19 选参 / 11-20~12-03 验证」与反向切分，检查是否只是窗口巧合。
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
CACHE = OUT / "cand_base_hourly_with_seed_2026-10-06_to_2026-12-03.csv"
SEED_START = "2026-10-06"
EVAL_START, EVAL_END = "2026-10-20", "2026-12-03"
ARMS = {"base13": (base.BASE, False),
        "cand": (base.BASE + ["res_pct_share"], True)}


def build_preds() -> pd.DataFrame:
    if CACHE.exists():
        h = pd.read_csv(CACHE, encoding="utf-8-sig")
        if (h.operating_day.min() <= SEED_START and h.operating_day.max() >= EVAL_END
                and h.operating_day.nunique() >= 59):
            print(f"使用缓存 {CACHE.name}（{h.operating_day.nunique()} 天）")
            return h
    prod = share.add_shared_pct(base.load_panel())
    w = build_panel_from_wide()
    w["operating_day"] = w["operating_day"].astype(str)
    w["year"] = w["operating_day"].str[:4].astype(int)
    w["month"] = w["month"].astype(int)
    w = share.add_shared_pct(w)
    local = pd.to_datetime(w["interval_start_local"], utc=True).dt.tz_convert(base.LA)
    w["timestamp_unix_s"] = local.map(lambda t: np.nan if pd.isna(t) else int(t.timestamp()))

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

    seed = pd.DataFrame(rows)
    exist = pd.read_csv(EXIST, encoding="utf-8-sig")
    exist = exist[exist.arm.isin(["base13", "base13+res_pct_share+same"])].copy()
    exist["arm"] = exist.arm.map({"base13": "base13",
                                  "base13+res_pct_share+same": "cand"})
    h = pd.concat([seed, exist[["operating_day", "hour_ending", "arm", "actual", "pred"]]],
                  ignore_index=True)
    h["operating_day"] = h.operating_day.astype(str)
    h = h.sort_values(["arm", "operating_day", "hour_ending"]).reset_index(drop=True)
    h.to_csv(CACHE, index=False, encoding="utf-8-sig")
    print(f"written {CACHE.name}")
    return h


def G(hours, lookback=7, shrink=0.8, gate=None, stat="mean", clip=None, price_min=None,
      min_abs=None):
    return dict(hours=tuple(hours), lookback=lookback, shrink=shrink, gate=gate,
                stat=stat, clip=clip, price_min=price_min, min_abs=min_abs)


ALL_H = tuple(range(1, 25))
MID = tuple(range(9, 17))
MORN = tuple(range(1, 9))

STRATS = {
    # —— 现行口径与邻近变体 ——
    "cur_1516": [G((15, 16))],
    "cur_1417": [G((14, 15, 16, 17))],
    "cur_916": [G(MID)],
    "cur_1516_s05": [G((15, 16), shrink=0.5)],
    "cur_1516_s10": [G((15, 16), shrink=1.0)],
    "cur_1516_clip4": [G((15, 16), clip=4)],
    "cur_1516_med": [G((15, 16), stat="median")],
    "cur_1516_lb5": [G((15, 16), lookback=5)],
    "cur_1516_lb10": [G((15, 16), lookback=10)],
    "cur_1516_lb14": [G((15, 16), lookback=14)],
    "cur_1516_p25": [G((15, 16), price_min=25)],
    "cur_1516_gate5": [G((15, 16), gate=5)],
    "cur_1516_minabs1": [G((15, 16), min_abs=1)],
    "cur_1516_minabs2": [G((15, 16), min_abs=2)],
    "cur_16": [G((16,))],
    "cur_15": [G((15,))],
    "cur_1416": [G((14, 15, 16))],
    "cur_1516_asym": [G((15,), shrink=0.5), G((16,), shrink=1.0)],
    "cur_1516_clip3": [G((15, 16), clip=3)],
    "cur_1516_clip4_s10": [G((15, 16), clip=4, shrink=1.0)],
    # —— 用户猜想：早间补偿 ——
    "morn_only": [G(MORN)],
    "morn_med": [G(MORN, stat="median")],
    "morn_gate5": [G(MORN, gate=5)],
    "cur+morn": [G((15, 16)), G(MORN)],
    "cur+morn_gate5": [G((15, 16)), G(MORN, gate=5)],
    "cur+morn_gate6": [G((15, 16)), G(MORN, gate=6)],
    "cur+morn_clip2": [G((15, 16)), G(MORN, clip=2)],
    # —— 全小时 ——
    "all": [G(ALL_H)],
    "all_gate5": [G(ALL_H, gate=5)],
    "all_gate6": [G(ALL_H, gate=6)],
    # —— 组合：现行 + 午间 ——
    "cur+mid_gate5": [G((15, 16)), G(tuple(range(9, 15)), gate=5)],
}


def calibrate(g: pd.DataFrame, groups: list[dict]) -> pd.DataFrame:
    g = g.copy()
    g["resid"] = g.pred - g.actual
    piv = g.pivot_table(index="operating_day", columns="hour_ending", values="resid")
    ppv = g.pivot_table(index="operating_day", columns="hour_ending", values="pred")
    days = sorted(piv.index)
    corr: dict[tuple[str, int], float] = {}
    for D in days:
        for grp in groups:
            prev = [d for d in days if d < D][-grp["lookback"]:]
            if len(prev) < grp["lookback"]:
                continue
            for hh in grp["hours"]:
                if hh not in piv.columns:
                    continue
                vals = piv.loc[prev, hh]
                if vals.isna().any():
                    continue
                if grp["gate"] is not None:
                    same = max(int((vals > 0).sum()), int((vals < 0).sum()))
                    if same < grp["gate"]:
                        continue
                if grp["price_min"] is not None and not (ppv.loc[D, hh] > grp["price_min"]):
                    continue
                raw = vals.median() if grp["stat"] == "median" else vals.mean()
                if grp["min_abs"] is not None and abs(float(raw)) < grp["min_abs"]:
                    continue
                c = raw * grp["shrink"]
                if grp["clip"] is not None:
                    c = float(np.clip(c, -grp["clip"], grp["clip"]))
                corr[(D, int(hh))] = float(c)
    g["correction"] = [corr.get((d, int(hh)), 0.0)
                       for d, hh in zip(g.operating_day, g.hour_ending)]
    g["pred_cal"] = g.pred - g.correction
    g["e"] = g.pred_cal - g.actual
    return g


def daily_stats(g: pd.DataFrame) -> pd.Series:
    return g.groupby("operating_day").e.apply(lambda x: float(np.sqrt((x ** 2).mean())))


def main() -> int:
    h = build_preds()
    out_rows, series = [], {}
    for arm in ("cand", "base13"):
        ga = h[h.arm == arm]  # 含种子日，供提前 7/10/14 天回看
        for name, groups in STRATS.items():
            gc = calibrate(ga, groups)
            gc = gc[(gc.operating_day >= EVAL_START) & (gc.operating_day <= EVAL_END)]
            dr = daily_stats(gc)
            series[(arm, name)] = gc
            for lab, s, e in (("45d", "2026-10-20", "2026-12-03"),
                              ("14d", "2026-11-20", "2026-12-03"),
                              ("7d", "2026-11-27", "2026-12-03")):
                sub = gc[(gc.operating_day >= s) & (gc.operating_day <= e)]
                x = dr[(dr.index >= s) & (dr.index <= e)]
                out_rows.append({"arm": arm, "strategy": name, "window": lab,
                                 "daily_mean": float(x.mean()),
                                 "daily_median": float(x.median()),
                                 "pooled": float(np.sqrt((sub.e ** 2).mean())),
                                 "bias": float(sub.e.mean())})
    t = pd.DataFrame(out_rows)
    t.to_csv(OUT / "calib_strategy_candidate_summary.csv", index=False, encoding="utf-8-sig")

    cur = t[(t.arm == "cand") & (t.strategy == "cur_1516")].set_index("window")

    # 保存候选逐时结果（全部策略）
    allh = []
    for (arm, name), gc in series.items():
        gc = gc.copy()
        gc["strategy"] = name
        allh.append(gc)
    pd.concat(allh, ignore_index=True).to_csv(
        OUT / "calib_strategy_candidate_hourly.csv", index=False, encoding="utf-8-sig")

    print("\n[候选 · 日均 RMSE]（Δ = 相对现行 cur_1516；负=更好）")
    cols = ["45d", "14d", "7d"]
    base_cur = {w: cur.loc[w, "daily_mean"] for w in cols}
    print(f"{'strategy':<20}" + "".join(f"{w:>10}" for w in cols)
          + "".join(f"{'Δ'+w:>10}" for w in cols) + f"{'pooled45':>10}{'pooled7':>10}")
    order = (t[(t.arm == "cand") & (t.window == "45d")]
             .sort_values("daily_mean").strategy.tolist())
    for name in order:
        vals = {w: float(t[(t.arm == "cand") & (t.strategy == name)
                           & (t.window == w)].daily_mean.iloc[0]) for w in cols}
        p45 = float(t[(t.arm == "cand") & (t.strategy == name)
                      & (t.window == "45d")].pooled.iloc[0])
        p7 = float(t[(t.arm == "cand") & (t.strategy == name)
                     & (t.window == "7d")].pooled.iloc[0])
        mark = " *" if name == "cur_1516" else ""
        print(f"{name:<20}" + "".join(f"{vals[w]:>10.3f}" for w in cols)
              + "".join(f"{vals[w]-base_cur[w]:>+10.3f}" for w in cols)
              + f"{p45:>10.3f}{p7:>10.3f}{mark}")

    # 逐日胜负 vs 现行（候选）
    cur_dr = daily_stats(series[("cand", "cur_1516")])
    print("\n[候选 · 逐日胜负 vs cur_1516（45 天）]")
    for name in order:
        dr = daily_stats(series[("cand", name)])
        d = (dr - cur_dr).dropna()
        print(f"{name:<20} 更好 {int((d < 0).sum()):>2}/{len(d)}  "
              f"平均 {d.mean():+.3f}  中位 {d.median():+.3f}")

    # 切分验证
    print("\n[切分验证] 用前半段均值选参 → 看后半段")
    sel, val = ("2026-10-20", "2026-11-19"), ("2026-11-20", "2026-12-03")
    rows = []
    for name in order:
        dr = daily_stats(series[("cand", name)])
        a = dr[(dr.index >= sel[0]) & (dr.index <= sel[1])].mean()
        b = dr[(dr.index >= val[0]) & (dr.index <= val[1])].mean()
        rows.append((name, float(a), float(b)))
    r = pd.DataFrame(rows, columns=["strategy", "A_1020_1119", "B_1120_1203"])
    print("按 A 排序前 6：")
    for _, x in r.sort_values("A_1020_1119").head(6).iterrows():
        print(f"  {x.strategy:<20} A {x.A_1020_1119:.3f}  B {x.B_1120_1203:.3f}")
    print("按 B 排序前 6（反面检验：B 最好的是否在 A 也好）：")
    for _, x in r.sort_values("B_1120_1203").head(6).iterrows():
        print(f"  {x.strategy:<20} A {x.A_1020_1119:.3f}  B {x.B_1120_1203:.3f}")
    r.to_csv(OUT / "calib_strategy_candidate_split.csv", index=False, encoding="utf-8-sig")

    # 剔除 11-01 的稳健视图
    print("\n[剔除 2026-11-01 的 45 天日均]（前 8 名，按剔除后排序）")
    rows2 = []
    for name in order:
        dr = daily_stats(series[("cand", name)])
        dr = dr[dr.index != "2026-11-01"]
        rows2.append((name, float(dr.mean())))
    for name, v in sorted(rows2, key=lambda x: x[1])[:8]:
        print(f"  {name:<20} {v:.3f}")

    # 11-01 当天
    print("\n[2026-11-01 当天 RMSE]")
    for name in ("cur_1516", "morn_only", "cur+morn", "cur+morn_gate5", "all_gate5"):
        dr = daily_stats(series[("cand", name)])
        print(f"  {name:<20} {dr.get('2026-11-01', float('nan')):.3f}")

    # base13 参考
    print("\n[base13 参考 · 日均 RMSE]")
    bcur = t[(t.arm == "base13") & (t.strategy == "cur_1516")].set_index("window")
    for w in cols:
        print(f"  {w}: {bcur.loc[w, 'daily_mean']:.3f}")
    print(f"\nwritten {OUT}/calib_strategy_candidate_*")
    return 0


if __name__ == "__main__":
    sys.exit(main())
