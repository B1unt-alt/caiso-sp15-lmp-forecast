# -*- coding: utf-8 -*-
"""直接读取Excel/CSV，每次调用重新训练RF、残差MLP、GBDT，输出最后24点均权预测。

使用：修改INPUT_FILE直接运行；也可from predict_rf_mlp_gbdt import predict_last24后调用。
每次调用都重新创建并拟合三个模型。OUTPUT_FILE留空时结果保存到输入文件旁。
原文件保持不变；末24个LMP已有值时，在内存中隐藏，自动按模拟预测处理。
Python3.9，依赖版本见requirements.txt。
"""

# ===== 只需在这里配置输入文件路径 =====
INPUT_FILE = r"C:/Users/Administrator/Desktop/面板回归-最终确定版本(2).csv"
OUTPUT_FILE = ""  # 留空：自动保存在输入文件旁；也可填写完整CSV输出路径。
SHEET_NAME = 0    # Excel读取第一个工作表，也可改为工作表名称。

from pathlib import Path
import argparse
import warnings
import numpy as np
import pandas as pd
import sklearn
from sklearn.neural_network import MLPRegressor
from sklearn.neural_network._base import ACTIVATIONS, DERIVATIVES, LOSS_FUNCTIONS
from sklearn.utils.extmath import safe_sparse_dot
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.ensemble import GradientBoostingRegressor
from threadpoolctl import threadpool_limits
from pytz.exceptions import AmbiguousTimeError, NonExistentTimeError

TIMEZONE = 'America/Los_Angeles'
TEST_POINTS = 24


class ResidualMLPRegressor(MLPRegressor):
    """h1=ReLU(W1*x+b1), h2=ReLU(W2*h1+b2+h1), h3=ReLU(W3*h2+b3)."""
    def fit(self, X, y):
        if sklearn.__version__ != '1.0.2':
            raise RuntimeError('请安装 scikit-learn==1.0.2，与前次模型保持一致。')
        if tuple(self.hidden_layer_sizes) != (64, 64, 32) or self.activation != 'relu' or self.solver != 'adam':
            raise ValueError('残差模型需使用 (64,64,32)、ReLU 和 Adam。')
        return super().fit(X, y)

    def _forward_pass(self, activations):
        for i in range(self.n_layers_ - 1):
            z = safe_sparse_dot(activations[i], self.coefs_[i]) + self.intercepts_[i]
            if i == 1:
                z += activations[1]
            ACTIVATIONS[self.out_activation_ if i == self.n_layers_ - 2 else self.activation](z)
            activations[i + 1] = z
        return activations

    def _forward_pass_fast(self, X):
        X = self._validate_data(X, accept_sparse=['csr', 'csc'], reset=False)
        return self._forward_pass([X] + [None] * (self.n_layers_ - 1))[-1]

    def _backprop(self, X, y, activations, deltas, coef_grads, intercept_grads):
        n = X.shape[0]
        activations = self._forward_pass(activations)
        loss = LOSS_FUNCTIONS[self.loss](y, activations[-1])
        loss += 0.5 * self.alpha * sum(np.dot(w.ravel(), w.ravel()) for w in self.coefs_) / n
        last = self.n_layers_ - 2
        deltas[last] = activations[-1] - y
        self._compute_loss_grad(last, n, activations, deltas, coef_grads, intercept_grads)
        for i in range(last, 0, -1):
            delta = safe_sparse_dot(deltas[i], self.coefs_[i].T)
            if i == 1:
                delta += deltas[1]
            DERIVATIVES[self.activation](activations[i], delta)
            deltas[i - 1] = delta
            self._compute_loss_grad(i - 1, n, activations, deltas, coef_grads, intercept_grads)
        return loss, coef_grads, intercept_grads


def _read_table(path, sheet_name):
    kwargs = dict(na_values=['', ' ', 'NA', 'N/A', 'null', 'None'], keep_default_na=True)
    if path.suffix.lower() == '.csv':
        raw = pd.read_csv(path, encoding='utf-8-sig', float_precision='round_trip', **kwargs)
    elif path.suffix.lower() == '.xlsx':
        raw = pd.read_excel(path, sheet_name=sheet_name, **kwargs)
    else:
        raise ValueError('输入应为 .xlsx 或 .csv 文件。')
    return raw.replace(r'^\s*$', np.nan, regex=True)


def _california_times(values):
    """含UTC偏移时按实际时刻转换；Excel无时区时间按加州当地时间解释。"""
    parsed = []
    for value in values:
        try:
            t = pd.Timestamp(value)
            if pd.isna(t):
                parsed.append(pd.NaT)
            elif t.tzinfo is None:
                parsed.append(t.tz_localize(TIMEZONE, ambiguous='raise', nonexistent='raise'))
            else:
                parsed.append(t.tz_convert(TIMEZONE))
        except (ValueError, TypeError, OverflowError, AmbiguousTimeError, NonExistentTimeError):
            # 无法定位的时间属于无效输入，随后按训练/测试规则分别处理。
            parsed.append(pd.NaT)
    return pd.Series(pd.to_datetime(parsed, utc=True).tz_convert(TIMEZONE), index=values.index)


def _models():
    rf = RandomForestRegressor(
        n_estimators=150, max_depth=None, min_samples_leaf=20,
        max_features=1.0, random_state=42, n_jobs=4)
    gbdt = GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.05, max_depth=3,
        min_samples_leaf=20, subsample=1.0, loss='squared_error',
        n_iter_no_change=None, random_state=42)
    reg = ResidualMLPRegressor(
        hidden_layer_sizes=(64, 64, 32), alpha=0.1,
        learning_rate_init=0.001, max_iter=10000, n_iter_no_change=20,
        tol=0.0001, solver='adam', activation='relu', early_stopping=False,
        shuffle=True, random_state=42, warm_start=False, batch_size=200)
    mlp = TransformedTargetRegressor(
        regressor=Pipeline([('scale', StandardScaler()), ('regressor', reg)]),
        transformer=StandardScaler())
    return rf, mlp, gbdt


def predict_last24(input_path, output_path=None, *, sheet_name=0,
                   time_col='interval_start_local', verbose=True):
    """直接读取文件，每次重新拟合RF、残差MLP、GBDT，以前N-24行训练并预测末24行。

    参数
    ----
    input_path : .xlsx / .csv 路径。最后一列为LMP，其余列均为输入。
    output_path : 输出CSV路径；省略时在输入文件旁生成“_RF_MLP_GBDT_最后24点预测.csv”。
    sheet_name : Excel工作表序号（默认0）或名称。
    time_col : 时间输入列名称，默认 interval_start_local。

    要求：末尾24行只作为预测集，已有LMP会在内存中隐藏；输入变量需完整。此前行中，任意列缺失
    或无效的样本整行排除。有效时间需按时间升序且无重复实际时刻。
    原输入文件只读。返回列为加州当地时间、原LMP列名；只输出均权结果。
    """
    if sklearn.__version__ != '1.0.2':
        raise RuntimeError('本脚本需 scikit-learn==1.0.2，请安装 requirements.txt。')
    source = Path(input_path).expanduser().resolve()
    destination = (source.with_name(source.stem + '_RF_MLP_GBDT_最后24点预测.csv')
                   if output_path is None else Path(output_path).expanduser().resolve())
    if source == destination:
        raise ValueError('输出路径必须与原输入不同。')
    if destination.suffix.lower() != '.csv':
        raise ValueError('输出路径请使用 .csv；结果可直接用Excel打开。')
    raw = _read_table(source, sheet_name)
    if len(raw) <= TEST_POINTS or raw.shape[1] < 2:
        raise ValueError('至少需要25行：前面训练，最后24行预测。')
    target = raw.columns[-1]
    if time_col not in raw.columns[:-1]:
        raise ValueError(f'输入列中缺少时间列 {time_col!r}，最后一列应为LMP。')
    if raw.columns.duplicated().any():
        raise ValueError('列名必须唯一。')
    if 'timestamp_unix_s' in raw.columns and time_col != 'timestamp_unix_s':
        raise ValueError('输入已有 timestamp_unix_s，不能与时间转换列重名。')
    cut = len(raw) - TEST_POINTS
    tail = raw.iloc[cut:]
    simulation = bool(tail[target].notna().any())
    if simulation:
        raw = raw.copy(deep=True)
        raw.iloc[cut:, -1] = np.nan
        tail = raw.iloc[cut:]
        if verbose:
            print('末24个LMP已有值：已在内存中隐藏，按模拟预测处理。')

    local = _california_times(raw[time_col])
    numeric = raw.drop(columns=[time_col]).apply(pd.to_numeric, errors='coerce')
    feature_names = ['timestamp_unix_s' if c == time_col else c for c in raw.columns[:-1]]
    prepared = numeric.copy()
    prepared['timestamp_unix_s'] = local.map(lambda t: np.nan if pd.isna(t) else int(t.timestamp()))
    X = prepared[feature_names]
    test_invalid = (tail.iloc[:, :-1].isna().any(axis=1)
                    | X.iloc[cut:].isna().any(axis=1)
                    | ~np.isfinite(X.iloc[cut:]).all(axis=1))
    if test_invalid.any():
        rows = (tail.index[test_invalid] + 2).tolist()
        raise ValueError(f'最后24行的输入变量或时间缺失/无效，不能补全预测。源文件行号：{rows}')
    valid_times = local.dropna()
    if valid_times.duplicated().any() or not valid_times.is_monotonic_increasing:
        raise ValueError('请按时间升序排列，且UTC实际时刻不得重复；回拨小时请保留UTC偏移。')
    keep = (~raw.iloc[:cut].isna().any(axis=1)
            & prepared.iloc[:cut].notna().all(axis=1)
            & np.isfinite(prepared.iloc[:cut]).all(axis=1))
    train_X = X.iloc[:cut].loc[keep]
    train_y = prepared.iloc[:cut].loc[keep, target]
    if len(train_X) == 0:
        raise ValueError('剔除缺失/无效行后没有可用训练样本。')
    if local.iloc[:cut].loc[keep].max() >= local.iloc[cut:].min():
        raise ValueError('训练时刻必须严格早于最后24个预测时刻。')

    rf, mlp, gbdt = _models()
    with threadpool_limits(limits=1, user_api='blas'):
        rf.fit(train_X, train_y)
        gbdt.fit(train_X, train_y)
        with warnings.catch_warnings(record=True) as messages:
            warnings.simplefilter('always', ConvergenceWarning)
            mlp.fit(train_X, train_y)
        reg = mlp.regressor_.named_steps['regressor']
        best = float('inf')
        count = 0
        for loss in reg.loss_curve_:
            count = count + 1 if loss > best - reg.tol else 0
            best = min(best, loss)
        stopped = (reg.n_iter_ < reg.max_iter and count > reg.n_iter_no_change
                   and not any(issubclass(w.category, ConvergenceWarning) for w in messages))
        if not stopped:
            raise RuntimeError(f'MLP未按损失条件在训练上限前停止（{reg.n_iter_}/{reg.max_iter}），不输出预测。')
        components = np.column_stack([
            np.asarray(model.predict(X.iloc[cut:]), dtype=np.float64)
            for model in (rf, mlp, gbdt)])
    prediction = components.mean(axis=1)
    if not np.isfinite(prediction).all():
        raise RuntimeError('预测出现无效数值，未保存结果。')
    result = pd.DataFrame({time_col: local.iloc[cut:].astype(str).to_numpy(), target: prediction})
    destination.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(destination, index=False, encoding='utf-8-sig')
    result.attrs.update(train_rows=len(train_X), excluded_train_rows=int(cut - keep.sum()),
                        test_rows=TEST_POINTS, simulation=simulation, feature_count=len(feature_names),
                        mlp_epochs=int(reg.n_iter_), mlp_stopped_before_limit=True,
                        output_path=str(destination),models=['RF','ResidualMLP','GBDT'],model_fit_calls=3)
    if verbose:
        print(f'完成：RF、残差MLP、GBDT本次各重新训练1次；有效训练{len(train_X)}行，剔除{cut-int(keep.sum())}行，预测24点；MLP {reg.n_iter_}轮停止。')
        print(result.to_string(index=False))
        print(f'已保存：{destination}')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('input_file', nargs='?', default=INPUT_FILE, help='Excel或CSV路径；省略时读取顶部INPUT_FILE')
    parser.add_argument('-o', '--output', default=OUTPUT_FILE or None, help='只含24点时间与融合预测的CSV路径')
    parser.add_argument('--sheet', default=str(SHEET_NAME), help='Excel工作表序号或名称，默认0')
    args = parser.parse_args()
    sheet = int(args.sheet) if args.sheet.isdigit() else args.sheet
    predict_last24(args.input_file, args.output, sheet_name=sheet)
