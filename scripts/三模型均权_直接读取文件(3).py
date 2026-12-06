# -*- coding: utf-8 -*-
"""读取 Excel/CSV，重新训练 LightGBM 和 GBDT，五五融合预测最后 24 行。

修改 INPUT_FILE 后直接运行，或导入 predict_last24(input_path, output_path)。
最后一列为 LMP。按加州当地时间从 2026 年 1 月 1 日起取训练样本。
最后 24 行仅用于预测，输出 CSV 的两列为加州当地时间和融合 LMP。
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from pytz.exceptions import AmbiguousTimeError, NonExistentTimeError
from sklearn.ensemble import GradientBoostingRegressor
from threadpoolctl import threadpool_limits


INPUT_FILE = r"C:/Users/Administrator/Desktop/面板回归-最终确定版本 (3).csv"
OUTPUT_FILE = ""  # 留空时在输入文件旁保存结果。
SHEET_NAME = 0
TIMEZONE = "America/Los_Angeles"
TRAIN_START = "2026-01-01"
TEST_POINTS = 24


def _read_table(path, sheet_name):
    options = {"na_values": ["", " ", "NA", "N/A", "null", "None"]}
    if path.suffix.lower() == ".csv":
        raw = pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip", **options)
    elif path.suffix.lower() == ".xlsx":
        raw = pd.read_excel(path, sheet_name=sheet_name, **options)
    else:
        raise ValueError("输入应为 .xlsx 或 .csv 文件。")
    return raw.replace(r"^\s*$", np.nan, regex=True)


def _california_times(values):
    """无时区的日期按加州当地时间解释。有偏移的日期保留其实际时刻。"""
    parsed = []
    for value in values:
        try:
            instant = pd.Timestamp(value)
            if pd.isna(instant):
                parsed.append(pd.NaT)
            elif instant.tzinfo is None:
                parsed.append(instant.tz_localize(TIMEZONE, ambiguous="raise", nonexistent="raise"))
            else:
                parsed.append(instant.tz_convert(TIMEZONE))
        except (ValueError, TypeError, OverflowError, AmbiguousTimeError, NonExistentTimeError):
            parsed.append(pd.NaT)
    return pd.Series(pd.to_datetime(parsed, utc=True).tz_convert(TIMEZONE), index=values.index)


def predict_last24(input_path, output_path=None, *, sheet_name=0,
                   time_col="interval_start_local", verbose=True):
    """每次新建并训练两个模型，返回时间和融合 LMP 的 DataFrame，并保存 CSV。"""
    source = Path(input_path).expanduser().resolve()
    destination = (source.with_name(source.stem + "_LightGBM_GBDT_五五融合_最后24点预测.csv")
                   if output_path is None else Path(output_path).expanduser().resolve())
    if source == destination:
        raise ValueError("输出路径必须与输入文件不同。")
    if destination.suffix.lower() != ".csv":
        raise ValueError("输出路径请使用 .csv。")

    raw = _read_table(source, sheet_name)
    if len(raw) <= TEST_POINTS or raw.shape[1] < 2:
        raise ValueError("至少需要 25 行，最后 24 行用于预测。")
    if time_col not in raw.columns[:-1]:
        raise ValueError(f"输入列中缺少时间列 {time_col!r}。最后一列应为 LMP。")
    if raw.columns.duplicated().any():
        raise ValueError("列名必须唯一。")
    if "timestamp_unix_s" in raw.columns and time_col != "timestamp_unix_s":
        raise ValueError("原表已有 timestamp_unix_s，不能与转换后的时间戳列重名。")

    target = raw.columns[-1]
    cut = len(raw) - TEST_POINTS
    local = _california_times(raw[time_col])
    cutoff = pd.Timestamp(TRAIN_START, tz=TIMEZONE)
    features = ["timestamp_unix_s" if name == time_col else name for name in raw.columns[:-1]]
    numeric = raw.drop(columns=[time_col]).apply(pd.to_numeric, errors="coerce")
    numeric["timestamp_unix_s"] = local.map(lambda t: np.nan if pd.isna(t) else int(t.timestamp()))
    test_x = numeric[features].iloc[cut:]
    invalid_test = ~np.isfinite(test_x).all(axis=1)
    if invalid_test.any():
        rows = (test_x.index[invalid_test] + 2).tolist()
        raise ValueError(f"最后 24 行的时间或输入特征缺失、无效。文件行号：{rows}")

    valid_times = local.dropna()
    if valid_times.duplicated().any() or not valid_times.is_monotonic_increasing:
        raise ValueError("请按实际时刻升序排列且避免重复。夏令时回拨的两个小时请保留 UTC 偏移。")
    history = numeric.iloc[:cut]
    before_cutoff = local.iloc[:cut].lt(cutoff)
    complete = np.isfinite(history).all(axis=1)
    train = history.loc[complete & ~before_cutoff]
    if train.empty:
        raise ValueError("2026 年 1 月 1 日起，最后 24 行之前没有完整的训练样本。")
    if local.loc[train.index].max() >= local.iloc[cut:].min():
        raise ValueError("训练记录必须严格早于最后 24 行的预测时刻。")

    gbdt = GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.05, max_depth=3, min_samples_leaf=20,
        subsample=1.0, loss="squared_error", n_iter_no_change=None, random_state=42,
    )
    lightgbm = LGBMRegressor(
        objective="regression", n_estimators=200, learning_rate=0.05, max_depth=3,
        num_leaves=8, min_child_samples=20, random_state=42, n_jobs=2,
        deterministic=True, force_col_wise=True, verbosity=-1,
    )
    with threadpool_limits(limits=1, user_api="blas"):
        train_x, train_y = train[features], train[target]
        gbdt.fit(train_x, train_y)
        lightgbm.fit(train_x, train_y)
        prediction = 0.5 * gbdt.predict(test_x) + 0.5 * lightgbm.predict(test_x)
    if not np.isfinite(prediction).all():
        raise RuntimeError("融合预测包含无效数值。")

    result = pd.DataFrame({time_col: local.iloc[cut:].astype(str).to_numpy(), target: prediction})
    destination.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(destination, index=False, encoding="utf-8-sig")
    excluded = int((~before_cutoff & ~complete).sum())
    simulation = bool(raw[target].iloc[cut:].notna().any())
    result.attrs.update(
        train_start=TRAIN_START, train_rows=len(train), excluded_train_rows=excluded,
        before_cutoff_rows=int(before_cutoff.sum()), test_rows=TEST_POINTS,
        simulation=simulation, feature_count=len(features), output_path=str(destination),
        models=["LightGBM", "GBDT"], model_fit_calls=2,
    )
    if verbose:
        if simulation:
            print("最后 24 行已有 LMP，本次按模拟预测处理。")
        print(f"2026 年起有效训练 {len(train):,} 行，缺失或无效 {excluded:,} 行，本次两个模型各训练一次。")
        print(result.to_string(index=False))
        print(f"已保存到 {destination}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_file", nargs="?", default=INPUT_FILE, help="Excel 或 CSV 路径")
    parser.add_argument("-o", "--output", default=OUTPUT_FILE or None, help="输出 CSV 路径")
    parser.add_argument("--sheet", default=str(SHEET_NAME), help="Excel 工作表序号或名称")
    args = parser.parse_args()
    sheet = int(args.sheet) if args.sheet.isdigit() else args.sheet
    predict_last24(args.input_file, args.output, sheet_name=sheet)
