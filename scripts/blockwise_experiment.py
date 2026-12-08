#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""早/中/晚分时段建模实验（独立脚本，不改生产）。

思路：把 HE1–24 切成三段（早/中/晚），每段单独训练一个模型、各用各的特征，
再把三段的预测拼成完整一天。先扫分区（两个切点），再逐段挑特征。

协议（与生产一致，无泄漏）：
  - 训练 = `>= 2026-09-01 且 < D` 的行 + 2024/2025 **同月** 的全部行
  - 测试 = 2026-10-20 ~ 2026-12-06 逐日滚动
  - 参考 = 生产主模型台账 `main_candidate_history.csv` 的同日预测（raw / cal）

阶段：
  boundary  扫 (b1, b2)：早 HE1..b1 / 中 HE b1+1..b2 / 晚 HE b2+1..25
  feature   固定最优分区，逐段比较 7 组特征
  final     组合「每段各自最优特征」，3 种子 70/30 融合，全天逐日对比

用法：
  python scripts/blockwise_experiment.py --stage boundary
  python scripts/blockwise_experiment.py --stage feature --partition 8 16
  python scripts/blockwise_experiment.py --stage final
  python scripts/blockwise_experiment.py --stage all
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import ablate_residual_pct as base  # noqa: E402  BASE / TARGET / TRAIN_START / LA
import ablate_res_pct_share as share  # noqa: E402  add_shared_pct
import candidate_panel  # noqa: E402
from predict_1203_year_window import build_panel_from_wide  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

OUTDIR = ROOT / "outputs" / "blockwise"
HIST = ROOT / "outputs" / "catboost_rolling" / "main_candidate_history.csv"

SEL_START, SEL_END = "2026-10-20", "2026-11-20"   # 选参
VAL_START, VAL_END = "2026-11-21", "2026-12-06"   # 验证
FULL_START, FULL_END = "2026-10-20", "2026-12-06"

BLOCK_NAMES = ("early", "mid", "eve")
BLOCK_CN = {"early": "早", "mid": "中", "eve": "晚"}


# ---------------------------------------------------------------- 数据

def add_day_stats(df: pd.DataFrame) -> pd.DataFrame:
    """日级聚合（只用当天已获得的整条预测曲线，无标签）。"""
    d = df.copy()
    g = d.groupby("operating_day")
    out = pd.DataFrame(index=g.size().index)
    out["day_load_mean"] = g["load_2da_mw"].mean()
    out["day_solar_mean"] = g["solar_dam_mw"].mean()
    out["day_wind_mean"] = g["wind_dam_mw"].mean()
    out["day_res_mean"] = g["residual_load_2da_mw"].mean()
    mid = d[d.hour_ending.between(9, 16)].groupby("operating_day")["residual_load_2da_mw"]
    out["mid_res_min"] = mid.min()
    out["mid_res_mean"] = mid.mean()
    return d.merge(out.reset_index(), on="operating_day", how="left")


def build_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    """返回 (当前年份可训练/测试面板, 2024–2025 同月历史)。"""
    prod = candidate_panel.ensure_candidate_panel(verbose=False).copy()
    prod = candidate_panel.add_res_pct_share(prod)          # 从净负荷列重算
    local = pd.to_datetime(prod["interval_start_local"], utc=True).dt.tz_convert(base.LA)
    prod["operating_day"] = local.dt.strftime("%Y-%m-%d")
    prod["timestamp_unix_s"] = local.map(
        lambda t: np.nan if pd.isna(t) else int(t.timestamp()))
    prod = prod[np.isfinite(prod[base.TARGET])].copy()
    prod = prod[prod.operating_day >= base.TRAIN_START]
    prod = add_day_stats(prod)

    w = build_panel_from_wide()
    w["operating_day"] = w["operating_day"].astype(str)
    w = share.add_shared_pct(w)
    lw = pd.to_datetime(w["interval_start_local"], utc=True).dt.tz_convert(base.LA)
    w["timestamp_unix_s"] = lw.map(
        lambda t: np.nan if pd.isna(t) else int(t.timestamp()))
    w["year"] = w["operating_day"].str[:4].astype(int)
    w["month"] = w["month"].astype(int)
    hist = w[w.year.isin([2024, 2025]) & w.month.isin([10, 11, 12])
             & np.isfinite(w[base.TARGET])].copy()
    hist = add_day_stats(hist)
    return prod, hist


# ---------------------------------------------------------------- 分区

def block_hours(b1: int, b2: int) -> dict[str, list[int]]:
    return {
        "early": list(range(1, b1 + 1)),
        "mid": list(range(b1 + 1, b2 + 1)),
        "eve": list(range(b2 + 1, 26)),   # 含 DST 的 HE25
    }


def block_of(hour: int, b1: int, b2: int) -> str:
    if hour <= b1:
        return "early"
    if hour <= b2:
        return "mid"
    return "eve"


# ---------------------------------------------------------------- 模型

F_PROD = base.BASE + ["res_pct_share"]
FEATURE_SETS: dict[str, list[str]] = {
    "prod": F_PROD,
    "no7da": [f for f in F_PROD if f != "load_7da_mw"],
    "nocal": [f for f in F_PROD if f not in ("month", "day")],
    "slim": [f for f in F_PROD if f not in ("load_7da_mw", "month", "day")],
    "core": ["hour_ending", "weekday", "is_weekend", "is_holiday", "load_2da_mw",
             "solar_dam_mw", "wind_dam_mw", "renewable_dam_mw",
             "residual_load_2da_mw", "timestamp_unix_s", "res_pct_share"],
    "blockstat": F_PROD + ["mid_res_min", "mid_res_mean"],
    "daystat": F_PROD + ["day_load_mean", "day_solar_mean", "day_wind_mean",
                         "day_res_mean"],
}


def fit_cat(train: pd.DataFrame, test: pd.DataFrame, feats: list[str],
            iters: int = 400, seed: int = 42) -> np.ndarray:
    tr, te = train.copy(), test.copy()
    med = tr[feats].median()
    tr[feats] = tr[feats].fillna(med).fillna(0.0)
    te[feats] = te[feats].fillna(med).fillna(0.0)
    m = CatBoostRegressor(iterations=iters, depth=4, learning_rate=0.08,
                          l2_leaf_reg=3, rsm=1.0, loss_function="RMSE",
                          random_seed=seed, verbose=0, thread_count=4,
                          allow_writing_files=False)
    return m.fit(tr[feats], tr[base.TARGET]).predict(te[feats])


def fit_ensemble(train: pd.DataFrame, test: pd.DataFrame, feats: list[str],
                 seeds: list[int]) -> np.ndarray:
    tr, te = train.copy(), test.copy()
    med = tr[feats].median()
    tr[feats] = tr[feats].fillna(med).fillna(0.0)
    te[feats] = te[feats].fillna(med).fillna(0.0)
    with threadpool_limits(limits=1, user_api="blas"):
        cats = [CatBoostRegressor(iterations=600, depth=4, learning_rate=0.08,
                                  l2_leaf_reg=3, rsm=1.0, loss_function="RMSE",
                                  random_seed=s, verbose=0, thread_count=4,
                                  allow_writing_files=False)
                .fit(tr[feats], tr[base.TARGET]).predict(te[feats]) for s in seeds]
        lgb = [LGBMRegressor(objective="regression", n_estimators=200,
                             learning_rate=0.05, max_depth=3, num_leaves=8,
                             min_child_samples=20, random_state=s, n_jobs=4,
                             deterministic=True, force_col_wise=True, verbosity=-1)
               .fit(tr[feats], tr[base.TARGET]).predict(te[feats]) for s in seeds]
    return 0.7 * np.mean(cats, axis=0) + 0.3 * np.mean(lgb, axis=0)


# ---------------------------------------------------------------- 单日

def train_for_day(cur: pd.DataFrame, hist: pd.DataFrame, day: str) -> pd.DataFrame:
    m = int(day[5:7])
    a = cur[cur.operating_day < day]
    b = hist[hist.month == m]
    return pd.concat([a, b], ignore_index=True)


def predict_day(train: pd.DataFrame, test: pd.DataFrame, b1: int, b2: int,
                feats_by_block: dict[str, list[str]], iters: int,
                seeds: list[int] | None) -> tuple[pd.Series, dict]:
    """返回按 test.index 对齐的预测，以及每段训练行数。"""
    out = pd.Series(np.nan, index=test.index, dtype=float)
    sizes = {}
    for name, hours in block_hours(b1, b2).items():
        tr = train[train.hour_ending.isin(hours)]
        mask = test.hour_ending.isin(hours)
        if not mask.any():
            continue
        sizes[name] = len(tr)
        feats = feats_by_block[name]
        if seeds:
            out.loc[mask] = fit_ensemble(tr, test[mask], feats, seeds)
        else:
            out.loc[mask] = fit_cat(tr, test[mask], feats, iters=iters)
    return out, sizes


# ---------------------------------------------------------------- 评估

def daily_metrics(pred: pd.Series, test: pd.DataFrame, b1: int, b2: int) -> dict:
    d = pd.DataFrame({
        "operating_day": test["operating_day"].to_numpy(),
        "hour_ending": test["hour_ending"].astype(int).to_numpy(),
        "actual": test[base.TARGET].to_numpy(),
        "pred": pred.to_numpy(),
    })
    d["block"] = [block_of(h, b1, b2) for h in d.hour_ending]
    d["err"] = d.pred - d.actual
    out = {"rmse": float(np.sqrt((d.err ** 2).mean()))}
    for name in BLOCK_NAMES:
        e = d.loc[d.block == name, "err"]
        out[f"rmse_{name}"] = float(np.sqrt((e ** 2).mean())) if len(e) else np.nan
    return out


def run_range(prod: pd.DataFrame, hist: pd.DataFrame, days: list[str],
              b1: int, b2: int, feats_by_block: dict[str, list[str]],
              iters: int = 400, seeds: list[int] | None = None
              ) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, hourly = [], []
    for i, day in enumerate(days, 1):
        tr = train_for_day(prod, hist, day)
        te = prod[prod.operating_day == day].copy()
        pred, sizes = predict_day(tr, te, b1, b2, feats_by_block, iters, seeds)
        m = daily_metrics(pred, te, b1, b2)
        rows.append({"operating_day": day, **m,
                     "train_rows": len(tr),
                     "early_rows": sizes.get("early", 0),
                     "mid_rows": sizes.get("mid", 0),
                     "eve_rows": sizes.get("eve", 0)})
        hourly.append(pd.DataFrame({
            "operating_day": day,
            "hour_ending": te.hour_ending.astype(int).to_numpy(),
            "actual": te[base.TARGET].to_numpy(),
            "pred": pred.to_numpy(),
        }))
        if i % 8 == 0 or i == len(days):
            print(f"    [{i}/{len(days)}] {day} rmse={m['rmse']:.3f} "
                  f"(早 {m['rmse_early']:.2f} / 中 {m['rmse_mid']:.2f} / 晚 {m['rmse_eve']:.2f})")
    return pd.DataFrame(rows), pd.concat(hourly, ignore_index=True)


def summarize(daily: pd.DataFrame, label: str) -> dict:
    return {
        "arm": label,
        "days": len(daily),
        "rmse_mean": float(daily.rmse.mean()),
        "rmse_median": float(daily.rmse.median()),
        "rmse_worst": float(daily.rmse.max()),
        "early_mean": float(daily.rmse_early.mean()),
        "mid_mean": float(daily.rmse_mid.mean()),
        "eve_mean": float(daily.rmse_eve.mean()),
    }


# ---------------------------------------------------------------- 校准与参考

def calibrate_hourly(hourly: pd.DataFrame, pred_col: str = "pred") -> pd.DataFrame:
    """近 7 日同小时残差均值 × 0.8，只修 HE15–16（与生产同口径）。"""
    h = hourly.sort_values(["operating_day", "hour_ending"]).copy()
    piv = h.pivot_table(index="operating_day", columns="hour_ending", values=pred_col)
    act = h.pivot_table(index="operating_day", columns="hour_ending", values="actual")
    resid = piv - act
    days = list(piv.index)
    corr = {d: {15: 0.0, 16: 0.0} for d in days}
    for i, d in enumerate(days):
        prev = days[max(0, i - 7):i]
        if len(prev) < 7:
            continue
        for hh in (15, 16):
            if hh in resid.columns:
                v = float(resid.loc[prev, hh].mean() * 0.8)
                corr[d][hh] = v if np.isfinite(v) else 0.0
    h["correction"] = [corr[d][int(hh)] if int(hh) in (15, 16) else 0.0
                       for d, hh in zip(h.operating_day, h.hour_ending)]
    h["pred_cal"] = h[pred_col] - h.correction
    return h


def daily_table(hourly: pd.DataFrame, pred_col: str, b1: int, b2: int) -> pd.DataFrame:
    h = hourly.copy()
    h["block"] = [block_of(int(x), b1, b2) for x in h.hour_ending]
    h["err"] = h[pred_col] - h.actual
    rows = []
    for day, g in h.groupby("operating_day"):
        r = {"operating_day": day,
             "rmse": float(np.sqrt((g.err ** 2).mean()))}
        for name in BLOCK_NAMES:
            e = g.loc[g.block == name, "err"]
            r[f"rmse_{name}"] = float(np.sqrt((e ** 2).mean())) if len(e) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def production_reference() -> pd.DataFrame:
    h = pd.read_csv(HIST, encoding="utf-8-sig")
    wide = pd.read_csv(ROOT / "data_raw/combined/master_wide_hourly.csv.gz",
                       usecols=["operating_day", "hour_ending", "da_lmp"])
    h = h.merge(wide, on=["operating_day", "hour_ending"], how="left",
                suffixes=("", "_w"))
    h["actual"] = h["actual"].fillna(h["da_lmp"])
    h = h.drop(columns=["da_lmp"])
    h = h[h.operating_day.between(FULL_START, FULL_END)]
    return calibrate_hourly(h, "pred")


def ref_metrics(h: pd.DataFrame, b1: int, b2: int) -> pd.DataFrame:
    h = h.copy()
    h["block"] = [block_of(int(x), b1, b2) for x in h.hour_ending]
    rows = []
    for day, g in h.groupby("operating_day"):
        r = {"operating_day": day}
        for col, tag in (("pred", "raw"), ("pred_cal", "cal")):
            e = g[col] - g.actual
            r[f"rmse_{tag}"] = float(np.sqrt((e ** 2).mean()))
            for name in BLOCK_NAMES:
                ee = e[g.block == name]
                r[f"{tag}_{name}"] = float(np.sqrt((ee ** 2).mean()))
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 阶段

def stage_boundary(prod, hist, args) -> tuple[int, int]:
    days = [d for d in sorted(prod.operating_day.unique())
            if SEL_START <= d <= SEL_END]
    print(f"[boundary] 选参窗口 {SEL_START}~{SEL_END}（{len(days)} 天），"
          f"1 种子 CatBoost {args.iters} 轮")
    rows, all_daily = [], []
    t0 = time.time()
    for b1 in args.b1_list:
        for b2 in args.b2_list:
            print(f"  分区 早1-{b1} / 中{b1+1}-{b2} / 晚{b2+1}-25")
            f = {n: F_PROD for n in BLOCK_NAMES}
            daily, _ = run_range(prod, hist, days, b1, b2, f, iters=args.iters)
            s = summarize(daily, f"b{b1}-{b2}")
            rows.append({"b1": b1, "b2": b2, **s})
            all_daily.append(daily.assign(b1=b1, b2=b2))
            print(f"    -> 日均 {s['rmse_mean']:.4f}  "
                  f"(早 {s['early_mean']:.3f} / 中 {s['mid_mean']:.3f} / 晚 {s['eve_mean']:.3f})")
    OUTDIR.mkdir(parents=True, exist_ok=True)
    pd.concat(all_daily, ignore_index=True).to_csv(
        OUTDIR / "boundary_daily.csv", index=False, encoding="utf-8-sig")
    sm = pd.DataFrame(rows).sort_values("rmse_mean")
    sm.to_csv(OUTDIR / "boundary_summary.csv", index=False, encoding="utf-8-sig")

    print("\n[boundary] 汇总（按日均 RMSE 排序）")
    print(sm[["b1", "b2", "rmse_mean", "rmse_median", "rmse_worst",
              "early_mean", "mid_mean", "eve_mean"]].to_string(index=False,
                                                               float_format="%.4f"))
    best = sm.iloc[0]
    print(f"  选参最优：早1-{int(best.b1)} / 中{int(best.b1)+1}-{int(best.b2)} / "
          f"晚{int(best.b2)+1}-25，日均 {best.rmse_mean:.4f}，用时 {time.time()-t0:.0f}s")
    return int(best.b1), int(best.b2)


def stage_control(prod, hist, args) -> None:
    """同配置的单模型（全天一个模型），作为分段建模的对照。"""
    days = [d for d in sorted(prod.operating_day.unique())
            if SEL_START <= d <= SEL_END]
    print(f"[control] 单模型全天，选参窗口 {SEL_START}~{SEL_END}，"
          f"1 种子 CatBoost {args.iters} 轮")
    rows = []
    for i, day in enumerate(days, 1):
        tr = train_for_day(prod, hist, day)
        te = prod[prod.operating_day == day].copy()
        pred = fit_cat(tr, te, F_PROD, iters=args.iters)
        err = pred - te[base.TARGET].to_numpy()
        rows.append({"operating_day": day,
                     "rmse": float(np.sqrt((err ** 2).mean()))})
        if i % 8 == 0 or i == len(days):
            print(f"    [{i}/{len(days)}] {day} rmse={rows[-1]['rmse']:.3f}")
    d = pd.DataFrame(rows)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUTDIR / "control_daily.csv", index=False, encoding="utf-8-sig")
    print(f"  -> 单模型日均 {d.rmse.mean():.4f}（中位 {d.rmse.median():.3f}）")


def stage_feature(prod, hist, args, b1: int, b2: int) -> dict[str, str]:
    days = [d for d in sorted(prod.operating_day.unique())
            if SEL_START <= d <= SEL_END]
    print(f"[feature] 分区 早1-{b1} / 中{b1+1}-{b2} / 晚{b2+1}-25，"
          f"窗口 {SEL_START}~{SEL_END}（{len(days)} 天）")
    rows, daily_all = [], []
    for block in BLOCK_NAMES:
        for fname, feats in FEATURE_SETS.items():
            f = {n: F_PROD for n in BLOCK_NAMES}
            f[block] = feats
            daily, _ = run_range(prod, hist, days, b1, b2, f, iters=args.iters)
            col = f"rmse_{block}"
            rows.append({
                "block": block, "feats": fname, "n_feats": len(feats),
                "block_rmse": float(daily[col].mean()),
                "day_rmse": float(daily.rmse.mean()),
            })
            daily_all.append(daily.assign(block_tested=block, feats=fname))
            print(f"    {BLOCK_CN[block]}段 {fname:<10} 段内 {daily[col].mean():.4f} "
                  f"| 全天 {daily.rmse.mean():.4f}")
    OUTDIR.mkdir(parents=True, exist_ok=True)
    pd.concat(daily_all, ignore_index=True).to_csv(
        OUTDIR / "feature_daily.csv", index=False, encoding="utf-8-sig")
    sm = pd.DataFrame(rows)
    sm.to_csv(OUTDIR / "feature_summary.csv", index=False, encoding="utf-8-sig")

    print("\n[feature] 每段最优（按段内 RMSE）")
    best: dict[str, str] = {}
    for block in BLOCK_NAMES:
        s = sm[sm.block == block].sort_values("block_rmse")
        top = s.iloc[0]
        best[block] = top.feats
        print(f"  {BLOCK_CN[block]}段: " + ", ".join(
            f"{r.feats}={r.block_rmse:.4f}" for r in s.itertuples()))
        print(f"    -> 选 {top.feats}（段内 {top.block_rmse:.4f}，全天 {top.day_rmse:.4f}）")
    return best


def stage_final(prod, hist, args, b1: int, b2: int,
                feats_by_block: dict[str, str]) -> None:
    days = [d for d in sorted(prod.operating_day.unique())
            if FULL_START <= d <= FULL_END]
    print(f"[final] 全天 {FULL_START}~{FULL_END}（{len(days)} 天），"
          f"3 种子 70% CatBoost + 30% LGB")
    print("  每段特征：" + "，".join(
        f"{BLOCK_CN[b]}={feats_by_block[b]}" for b in BLOCK_NAMES))
    out = OUTDIR / args.tag if args.tag else OUTDIR
    out.mkdir(parents=True, exist_ok=True)
    feats = {b: FEATURE_SETS[feats_by_block[b]] for b in BLOCK_NAMES}
    t0 = time.time()
    _, hourly = run_range(prod, hist, days, b1, b2, feats, seeds=[42, 7, 2024])
    hb = calibrate_hourly(hourly, "pred")
    hourly.to_csv(out / "final_hourly.csv", index=False, encoding="utf-8-sig")
    daily_raw = daily_table(hourly, "pred", b1, b2)
    daily_cal = daily_table(hb, "pred_cal", b1, b2)
    daily_raw.to_csv(out / "final_daily_raw.csv", index=False, encoding="utf-8-sig")
    daily_cal.to_csv(out / "final_daily_cal.csv", index=False, encoding="utf-8-sig")

    ref = ref_metrics(production_reference(), b1, b2)
    ref.to_csv(out / "final_reference_daily.csv", index=False, encoding="utf-8-sig")

    def agg(d: pd.DataFrame) -> dict:
        return {
            "days": len(d),
            "rmse_mean": float(d.rmse.mean()),
            "rmse_median": float(d.rmse.median()),
            "rmse_worst": float(d.rmse.max()),
            "early": float(d.rmse_early.mean()),
            "mid": float(d.rmse_mid.mean()),
            "eve": float(d.rmse_eve.mean()),
        }

    def agg_ref(col: str) -> dict:
        r = ref[f"rmse_{col}"]
        return {"days": len(ref), "rmse_mean": float(r.mean()),
                "rmse_median": float(r.median()), "rmse_worst": float(r.max()),
                "early": float(ref[f"{col}_early"].mean()),
                "mid": float(ref[f"{col}_mid"].mean()),
                "eve": float(ref[f"{col}_eve"].mean())}

    rows = [
        {"arm": "blockwise_raw", **agg(daily_raw)},
        {"arm": "blockwise_cal", **agg(daily_cal)},
        {"arm": "prod_raw", **agg_ref("raw")},
        {"arm": "prod_cal", **agg_ref("cal")},
    ]
    sm = pd.DataFrame(rows)
    sm.to_csv(out / "final_summary.csv", index=False, encoding="utf-8-sig")
    print(f"\n[final] 汇总（48 天）{'(tag=' + args.tag + ')' if args.tag else ''}")
    print(sm.to_string(index=False, float_format="%.4f"))

    for s, e, lab in ((SEL_START, SEL_END, "选参 32 天"),
                      (VAL_START, VAL_END, "验证 16 天")):
        r = ref[ref.operating_day.between(s, e)]
        print(f"  {lab}: blockwise_raw "
              f"{daily_raw[daily_raw.operating_day.between(s, e)].rmse.mean():.4f} | "
              f"blockwise_cal "
              f"{daily_cal[daily_cal.operating_day.between(s, e)].rmse.mean():.4f} | "
              f"prod_raw {r.rmse_raw.mean():.4f} | prod_cal {r.rmse_cal.mean():.4f}")
    print(f"  用时 {time.time()-t0:.0f}s")
    (out / "final_config.json").write_text(json.dumps({
        "partition": {"b1": b1, "b2": b2},
        "features": feats_by_block,
        "model": "3 seeds, 70% CatBoost(600/0.08/d4) + 30% LGB(200/0.05/leaves8/d3)",
        "train": ">=2026-09-01 & <D, plus same-month 2024/2025",
    }, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["boundary", "control", "feature", "final", "all"])
    ap.add_argument("--partition", nargs=2, type=int, default=None,
                    metavar=("B1", "B2"))
    ap.add_argument("--b1-list", default="7,8,9")
    ap.add_argument("--b2-list", default="15,16,17")
    ap.add_argument("--iters", type=int, default=400, help="筛选阶段的 CatBoost 轮数")
    ap.add_argument("--features", default=None,
                    help="手动指定每段特征，如 early=prod,mid=blockstat,eve=prod")
    ap.add_argument("--tag", default=None, help="final 阶段产物放到子目录")
    args = ap.parse_args()
    args.b1_list = [int(x) for x in args.b1_list.split(",")]
    args.b2_list = [int(x) for x in args.b2_list.split(",")]

    t0 = time.time()
    prod, hist = build_frames()
    print(f"panel {len(prod)} 行（{prod.operating_day.min()}~{prod.operating_day.max()}），"
          f"历史同月 {len(hist)} 行，用时 {time.time()-t0:.1f}s")

    b1, b2 = args.partition if args.partition else (8, 16)
    if args.stage in ("boundary", "all"):
        b1, b2 = stage_boundary(prod, hist, args)
    if args.stage in ("control", "all"):
        stage_control(prod, hist, args)

    if args.features:
        feats_by_block = {**{n: "prod" for n in BLOCK_NAMES},
                          **dict(kv.split("=") for kv in args.features.split(","))}
    elif args.stage in ("feature", "all"):
        feats_by_block = stage_feature(prod, hist, args, b1, b2)
    else:
        feats_by_block = {n: "prod" for n in BLOCK_NAMES}

    if args.stage in ("final", "all"):
        stage_final(prod, hist, args, b1, b2, feats_by_block)

    print(f"\n总用时 {time.time()-t0:.0f}s；产物在 {OUTDIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
