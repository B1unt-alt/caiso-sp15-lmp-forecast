#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""块状（day-block）模型实验：一天一个样本，输入 24×F 特征块，输出该天 24 个价格。

与现有点对点模型（一行一小时）对照，全部逐日滚动（只用 D 之前的日训练）。

模型：
  pointwise_lgb   点对点 LightGBM（对照基线，同一套特征、同一天数）
  block_ridge     24*F 展平 + Ridge
  block_mlp       24*F 展平 + sklearn MLP
  block_torch_mlp 24×F → 展平 MLP（torch，dropout）
  block_torch_cnn 24×F 当序列 → Conv1d ×2 → 24 输出

用法：
  python scripts/block_model_experiment.py                       # 默认 2026-10-20 起
  python scripts/block_model_experiment.py --test-start 2026-10-20 --test-end 2026-11-27
  python scripts/block_model_experiment.py --models ridge,mlp    # 只跑部分
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data_raw" / "panel" / "面板回归_块状_2026.csv"
OUTDIR = ROOT / "outputs" / "catboost_rolling"
LEDGER = OUTDIR / "prediction_ledger.csv"
WIDE = ROOT / "data_raw" / "combined" / "master_wide_hourly.csv.gz"

FCOLS = ["month", "day", "weekday", "is_weekend", "is_holiday",
         "load_2da_mw", "load_7da_mw", "load_dam_mw",
         "solar_dam_mw", "wind_dam_mw", "ren_dam_mw",
         "residual_load_dam_mw", "residual_load_2da_mw"]
TARGET = "lmp_dam_usd_mwh"
SEED = 42


# ---------------------------------------------------------------- 数据

def load_blocks():
    """返回 days(list), X(n,24,F), y(n,24)"""
    d = pd.read_csv(PANEL, encoding="utf-8-sig")
    days, X, y = [], [], []
    for day, g in d.groupby("operating_day", sort=True):
        g = g.sort_values("hour_ending")
        if len(g) != 24:
            continue
        days.append(day)
        X.append(g[FCOLS].to_numpy(float))
        y.append(g[TARGET].to_numpy(float))
    return days, np.asarray(X), np.asarray(y)


def load_hourly():
    d = pd.read_csv(PANEL, encoding="utf-8-sig").sort_values(["operating_day", "hour_ending"])
    return d


# ---------------------------------------------------------------- 模型

def fit_pointwise(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    from lightgbm import LGBMRegressor
    m = LGBMRegressor(objective="regression", n_estimators=200, learning_rate=0.05,
                      max_depth=3, num_leaves=8, min_child_samples=20,
                      random_state=SEED, n_jobs=2, deterministic=True,
                      force_col_wise=True, verbosity=-1)
    m.fit(train[FCOLS], train[TARGET])
    return m.predict(test[FCOLS])


def fit_ridge(Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr.reshape(-1, Xtr.shape[-1]))
    a = sc.transform(Xtr.reshape(-1, Xtr.shape[-1])).reshape(Xtr.shape)
    b = sc.transform(Xte.reshape(-1, Xte.shape[-1])).reshape(Xte.shape)
    m = Ridge(alpha=10.0).fit(a.reshape(len(a), -1), ytr)
    return m.predict(b.reshape(len(b), -1))


def fit_mlp(Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr.reshape(-1, Xtr.shape[-1]))
    a = sc.transform(Xtr.reshape(-1, Xtr.shape[-1])).reshape(Xtr.shape)
    b = sc.transform(Xte.reshape(-1, Xte.shape[-1])).reshape(Xte.shape)
    m = MLPRegressor(hidden_layer_sizes=(128, 64), activation="relu", alpha=1e-3,
                     learning_rate_init=1e-3, max_iter=1200, early_stopping=False,
                     random_state=SEED)
    m.fit(a.reshape(len(a), -1), ytr)
    return m.predict(b.reshape(len(b), -1))


def fit_rf(Xtr, ytr, Xte):
    from sklearn.ensemble import RandomForestRegressor
    sc = StandardScaler().fit(Xtr.reshape(-1, Xtr.shape[-1]))
    a = sc.transform(Xtr.reshape(-1, Xtr.shape[-1])).reshape(len(Xtr), -1)
    b = sc.transform(Xte.reshape(-1, Xte.shape[-1])).reshape(len(Xte), -1)
    m = RandomForestRegressor(n_estimators=300, max_depth=10, min_samples_leaf=3,
                              random_state=SEED, n_jobs=2)
    m.fit(a, ytr)
    return m.predict(b)


def _prep_torch(Xtr, ytr, Xte):
    import torch
    sc = StandardScaler().fit(Xtr.reshape(-1, Xtr.shape[-1]))
    a = sc.transform(Xtr.reshape(-1, Xtr.shape[-1])).reshape(Xtr.shape).astype(np.float32)
    b = sc.transform(Xte.reshape(-1, Xte.shape[-1])).reshape(Xte.shape).astype(np.float32)
    return torch.from_numpy(a), torch.from_numpy(ytr.astype(np.float32)), torch.from_numpy(b)


def fit_torch_mlp(Xtr, ytr, Xte):
    import torch
    import torch.nn as nn
    torch.manual_seed(SEED)
    xt, yt, xe = _prep_torch(Xtr, ytr, Xte)
    net = nn.Sequential(nn.Flatten(), nn.Linear(xt.shape[1] * xt.shape[2], 128), nn.ReLU(),
                        nn.Dropout(0.15), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 24))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.MSELoss()
    net.train()
    for _ in range(300):
        opt.zero_grad()
        loss = lossf(net(xt), yt)
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        return net(xe).numpy()


def fit_torch_cnn(Xtr, ytr, Xte):
    import torch
    import torch.nn as nn
    torch.manual_seed(SEED)
    xt, yt, xe = _prep_torch(Xtr, ytr, Xte)
    xt = xt.permute(0, 2, 1)   # (n, F, 24)
    xe = xe.permute(0, 2, 1)
    f = xt.shape[1]
    net = nn.Sequential(
        nn.Conv1d(f, 32, 3, padding=1), nn.ReLU(),
        nn.Conv1d(32, 64, 3, padding=1), nn.ReLU(),
        nn.Flatten(), nn.Linear(64 * 24, 64), nn.ReLU(), nn.Linear(64, 24))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.MSELoss()
    net.train()
    for _ in range(300):
        opt.zero_grad()
        loss = lossf(net(xt), yt)
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        return net(xe).numpy()


# ---------------------------------------------------------------- 主流程

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-start", default="2026-10-20")
    ap.add_argument("--test-end", default=None)
    ap.add_argument("--models", default="pointwise,ridge,mlp,torch_mlp,torch_cnn")
    ap.add_argument("--outdir", default=str(OUTDIR))
    args = ap.parse_args()

    days, X, y = load_blocks()
    hourly = load_hourly()
    end = args.test_end or days[-1]
    test_days = [d for d in days if args.test_start <= d <= end]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    print(f"总天数 {len(days)}（{days[0]} ~ {days[-1]}）| 测试 {len(test_days)} 天 "
          f"（{test_days[0]} ~ {test_days[-1]}）| 模型 {models}")

    rows, hourly_out = [], []
    for i, day in enumerate(test_days, 1):
        tr = [k for k, d in enumerate(days) if d < day]
        te = days.index(day)
        Xtr, ytr, Xte = X[tr], y[tr], X[te:te + 1]
        htr = hourly[hourly.operating_day < day]
        hte = hourly[hourly.operating_day == day].sort_values("hour_ending")

        preds = {}
        if "pointwise" in models:
            preds["pointwise_lgb"] = fit_pointwise(htr, hte).reshape(1, -1)
        if "ridge" in models:
            preds["block_ridge"] = fit_ridge(Xtr, ytr, Xte)
        if "mlp" in models:
            preds["block_mlp"] = fit_mlp(Xtr, ytr, Xte)
        if "rf" in models:
            preds["block_rf"] = fit_rf(Xtr, ytr, Xte)
        if "torch_mlp" in models:
            preds["block_torch_mlp"] = fit_torch_mlp(Xtr, ytr, Xte)
        if "torch_cnn" in models:
            preds["block_torch_cnn"] = fit_torch_cnn(Xtr, ytr, Xte)

        act = y[te]
        for name, p in preds.items():
            p = np.asarray(p).reshape(-1)
            e = p - act
            rows.append({"operating_day": day, "model": name,
                         "rmse": float(np.sqrt((e ** 2).mean())),
                         "mae": float(np.abs(e).mean()), "bias": float(e.mean())})
            for he, pv, av in zip(range(1, 25), p, act):
                hourly_out.append({"operating_day": day, "hour_ending": he,
                                   "model": name, "pred": pv, "actual": av})
        print(f"  [{i}/{len(test_days)}] {day} " +
              " ".join(f"{k.replace('block_','')}={np.sqrt(((v.reshape(-1)-act)**2).mean()):.2f}"
                       for k, v in preds.items()), flush=True)

    D = pd.DataFrame(rows)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    D.to_csv(outdir / "block_model_daily.csv", index=False, encoding="utf-8-sig")
    H = pd.DataFrame(hourly_out)
    H.to_csv(outdir / "block_model_hourly.csv", index=False, encoding="utf-8-sig")

    print("\n=== 日均 RMSE（赛事口径） ===")
    summ = D.groupby("model").agg(日均RMSE=("rmse", "mean"), 中位=("rmse", "median"),
                                  最差=("rmse", "max"), MAE=("mae", "mean"),
                                  偏差=("bias", "mean")).sort_values("日均RMSE")
    print(summ.round(4).to_string())

    # 与台账里的主模型/影子对照
    if LEDGER.exists():
        led = pd.read_csv(LEDGER, encoding="utf-8-sig")
        wide = pd.read_csv(WIDE, usecols=["operating_day", "hour_ending", "da_lmp"])
        for name, key in [("ledger_main", "main"), ("ledger_shadow", "shadow")]:
            s = led[(led.model == key) & led.operating_day.isin(test_days)]
            if s.empty:
                continue
            m = s.merge(wide, on=["operating_day", "hour_ending"], how="inner")
            m["e"] = m.pred - m.da_lmp
            dd = m.groupby("operating_day").apply(
                lambda g: np.sqrt((g.e ** 2).mean()), include_groups=False)
            print(f"  {name:14s} 日均 {dd.mean():.4f}  天数 {len(dd)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
