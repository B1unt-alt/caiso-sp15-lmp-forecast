#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""用 sklearn 实现的深度森林（gcForest）回归器。

官方 `deep-forest` 包只提供 cp36–cp39 轮子，本机 Python 3.13 / 3.10 都装不上，
这里按 gcForest 的核心机制自实现：

  每一层由若干森林（ExtraTrees / RandomForest 交替）组成；
  层内用 K 折交叉验证产生「层外预测」作为增广特征（避免泄露），与原始特征拼接后送入下一层；
  用内部留出集做早停，保留验证误差最优的层数。

预测时逐层前推，取最后一层各森林预测的均值。

用法：
    from gcforest_regressor import GCForestRegressor
    m = GCForestRegressor(n_layers=3, n_forests=4).fit(X, y)
    m.predict(X_test)
"""
from __future__ import annotations

import copy

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.model_selection import KFold


class GCForestRegressor:
    def __init__(self, n_layers: int = 3, n_forests: int = 4, n_estimators: int = 100,
                 max_depth: int | None = None, min_samples_leaf: int = 1,
                 max_features: float | str = 0.7, n_folds: int = 3,
                 val_frac: float = 0.15, tol_rounds: int = 1,
                 random_state: int = 42, n_jobs: int = 2):
        self.n_layers = n_layers
        self.n_forests = n_forests
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.n_folds = n_folds
        self.val_frac = val_frac
        self.tol_rounds = tol_rounds
        self.random_state = random_state
        self.n_jobs = n_jobs

    # -------------------------------------------------- 内部
    def _forests(self, seed: int):
        out = []
        for i in range(self.n_forests):
            cls = ExtraTreesRegressor if i % 2 == 0 else RandomForestRegressor
            out.append(cls(n_estimators=self.n_estimators, max_depth=self.max_depth,
                           min_samples_leaf=self.min_samples_leaf,
                           max_features=self.max_features, n_jobs=self.n_jobs,
                           random_state=seed + 101 * i))
        return out

    def _layer_fit(self, X: np.ndarray, y: np.ndarray):
        """返回 (fitted_forests, oof_predictions)。"""
        forests = self._forests(self.random_state)
        oof = np.zeros((len(X), self.n_forests))
        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
        for tr, va in kf.split(X):
            for j, f in enumerate(forests):
                m = clone(f).fit(X[tr], y[tr])
                oof[va, j] = m.predict(X[va])
        fitted = [clone(f).fit(X, y) for f in forests]
        return fitted, oof

    # -------------------------------------------------- 对外
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if np.isnan(X).any() or np.isnan(y).any():
            raise ValueError("输入含 NaN")

        rng = np.random.RandomState(self.random_state)
        idx = rng.permutation(len(X))
        n_val = max(24, int(len(X) * self.val_frac))
        val, trn = idx[:n_val], idx[n_val:]

        cur_tr, cur_val = X[trn], X[val]
        y_tr, y_val = y[trn], y[val]

        layers, best_layers, best_rmse, bad = [], 0, np.inf, 0
        for _ in range(self.n_layers):
            fitted, oof = self._layer_fit(cur_tr, y_tr)
            val_pred = np.column_stack([m.predict(cur_val) for m in fitted])
            rmse = float(np.sqrt(((val_pred.mean(axis=1) - y_val) ** 2).mean()))
            layers.append(fitted)
            if rmse < best_rmse - 1e-4:
                best_rmse, best_layers, bad = rmse, len(layers), 0
            else:
                bad += 1
                if bad >= self.tol_rounds:
                    break
            cur_tr = np.hstack([cur_tr, oof])
            cur_val = np.hstack([cur_val, val_pred])

        self.layers_ = layers[:max(best_layers, 1)]
        self.n_layers_ = len(self.layers_)
        self.val_rmse_ = best_rmse
        return self

    def predict(self, X):
        Z = np.asarray(X, dtype=float)
        preds = None
        for fitted in self.layers_:
            preds = np.column_stack([m.predict(Z) for m in fitted])
            Z = np.hstack([Z, preds])
        return preds.mean(axis=1)
