#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""按官方样例格式生成每日电价预测提交表（CSV）。

样例：outputs/catboost_rolling/（2026_11_23_...）AI+电力市场应用大赛结果提交.csv.xlsx
结构：第1行标题 / 第2行表头 / 第3–26行 24 个时段 / 第27行说明。
OPR_DT=运行日（加州），OPR_HR=1..24，GMT 区间按当地零点换算。
pred_da_price 一律写成 **5 位小数，不足用 0 补齐**（f"{v:.5f}"），不要掉零。

输出**CSV**（官方要求的提交格式）。

用法：
  python scripts/make_submission.py --day 2026-11-23 --pred <预测文件>
"""
from __future__ import annotations

import argparse
import re
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTDIR = ROOT / "outputs" / "catboost_rolling"
LA = ZoneInfo("America/Los_Angeles")
UTC = ZoneInfo("UTC")

TITLE = "SOTA研究中心队（团队成员田智睿、李润泽、姚晨、陈曦、赵好）——电价预测结果"
HEADERS = ["序号", "OPR_DT", "OPR_HR", "INTERVALSTARTTIME_GMT", "INTERVALENDTIME_GMT", "pred_da_price"]
NOTE = ("OPR_DT、OPR_HR：加州冬令时运行日期、时段；\n"
        "INTERVALSTARTTIME_GMT、INTERVALENDTIME_GMT:格林尼治标准时间GMT开始时刻、格林尼治标准时间GMT结束时刻\n"
        "pred_da_price：日前市场电价预测值，单位：美元/ MWh，为模型输出的电价预测结果，保留小数点后5位")
SHEET = "（线上线下）AI+电力市场大赛—电价预测结果提交格式-1119"
PRICE_CANDIDATES = ["forecast_main", "forecast_G", "pred", "lmp_pred", "prediction",
                    "lmp_dam_usd_mwh", "forecast", "pred_da_price"]


def load_pred(path: Path, day: date) -> pd.DataFrame:
    d = pd.read_csv(path, encoding="utf-8-sig")
    cols = {c.lower(): c for c in d.columns}

    if "hour_ending" in cols:
        he = pd.to_numeric(d[cols["hour_ending"]], errors="coerce")
    elif "interval_start_local" in cols:
        t = pd.to_datetime(d[cols["interval_start_local"]], utc=True).dt.tz_convert(LA)
        he = pd.Series(t.dt.hour + 1)
    else:
        raise SystemExit(f"{path}: 找不到 hour_ending 或 interval_start_local")

    price_col = next((cols[c] for c in PRICE_CANDIDATES if c in cols), None)
    if price_col is None:
        cands = [c for c in d.columns
                 if c.lower() not in ("operating_day", "hour_ending", "interval_start_local",
                                      "序号", "opr_dt", "opr_hr")]
        if len(cands) != 1:
            raise SystemExit(f"{path}: 无法确定价格列，候选 {cands}")
        price_col = cands[0]

    out = pd.DataFrame({"hour_ending": he.astype("Int64"),
                        "pred": pd.to_numeric(d[price_col], errors="coerce")})
    out = out.dropna().drop_duplicates("hour_ending").sort_values("hour_ending")
    missing = sorted(set(range(1, 25)) - set(out["hour_ending"].astype(int)))
    if missing or len(out) != 24:
        raise SystemExit(f"{path}: 时段不完整, 缺 {missing}, 实际 {len(out)} 行")
    print(f"pred file {path.name}: col={price_col}, 24/24 时段, "
          f"min={out['pred'].min():.2f} max={out['pred'].max():.2f}")
    return out.reset_index(drop=True)


def build_rows(day: date, pred: pd.DataFrame) -> list[list]:
    base = datetime(day.year, day.month, day.day, tzinfo=LA)
    rows = []
    for i, r in enumerate(pred.itertuples(), start=1):
        he = int(r.hour_ending)
        s = (base + timedelta(hours=he - 1)).astimezone(UTC)
        e = s + timedelta(hours=1)
        rows.append([i, datetime(day.year, day.month, day.day), he,
                     s.strftime("%Y-%m-%dT%H:%M:%S-00:00"),
                     e.strftime("%Y-%m-%dT%H:%M:%S-00:00"),
                     round(float(r.pred), 5)])
    return rows


def write_csv(path: Path, rows: list[list]) -> None:
    df = pd.DataFrame(rows, columns=HEADERS)
    df["OPR_DT"] = df["OPR_DT"].dt.strftime("%Y-%m-%d 00:00:00")
    df["pred_da_price"] = df["pred_da_price"].map(lambda v: f"{v:.5f}")
    # 硬性校验：必须是 5 位小数，不足补 0
    bad = [v for v in df["pred_da_price"] if not re.fullmatch(r"-?\d+\.\d{5}", v)]
    if bad:
        raise SystemExit(f"价格格式不合规（需 5 位小数）：{bad[:5]}")
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        fh.write(TITLE + "\n")
        df.to_csv(fh, index=False)
        fh.write(NOTE.replace("\n", " ") + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", required=True, help="运行日（加州日期）YYYY-MM-DD")
    ap.add_argument("--pred", required=True, help="预测 CSV")
    ap.add_argument("--outdir", default=str(OUTDIR))
    args = ap.parse_args()

    day = date.fromisoformat(args.day)
    pred = load_pred(Path(args.pred), day)
    rows = build_rows(day, pred)

    ymd = f"{day.year}_{day.month:02d}_{day.day:02d}"
    stem = f"（{ymd}_SOTA研究中心队_线上组_电价预测）AI+电力市场应用大赛结果提交"
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    csv = outdir / f"{stem}.csv"
    write_csv(csv, rows)
    print(f"written {csv}")
    print(f"OPR_DT={day} HE1..24, 价格 {rows[0][5]:.5f} ~ {max(r[5] for r in rows):.5f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
