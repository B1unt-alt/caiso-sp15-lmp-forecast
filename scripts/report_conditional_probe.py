#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""汇总 conditional_fields_probe.csv：每个数据集首次可得时刻、距截止分钟数、时间线。"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "data_raw" / "experiments" / "conditional_fields_probe.csv"
LA = ZoneInfo("America/Los_Angeles")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(DEFAULT))
    ap.add_argument("--target-day", default=None)
    args = ap.parse_args()

    df = pd.read_csv(args.csv, encoding="utf-8-sig")
    df["probe_dt"] = pd.to_datetime(df["probe_time_pt"], format="mixed")
    if args.target_day:
        df = df[df["target_day"] == args.target_day]
    if df.empty:
        print("no rows")
        return

    for target, g in df.groupby("target_day"):
        cutoff = pd.to_datetime(g["cutoff_pt"].iloc[0])
        print(f"\n===== target_day {target} | cutoff_pt {cutoff} | "
              f"probes {g['probe_time_pt'].nunique()} | "
              f"{g['probe_dt'].min():%H:%M}–{g['probe_dt'].max():%H:%M} PT =====")
        print(f"{'dataset':10s} {'first_avail_pt':>25s} {'min_before_cutoff':>18s} "
              f"{'first_complete_pt':>26s} {'rows':>5s}")
        for ds, d in g.groupby("dataset"):
            d = d.sort_values("probe_dt")
            av = d[d["available"].astype(str).str.lower() == "true"]
            cp = d[d["complete"].astype(str).str.lower() == "true"]
            fa = av["probe_dt"].min() if len(av) else None
            fc = cp["probe_dt"].min() if len(cp) else None
            mb = "" if fa is None else f"{(cutoff - fa).total_seconds() / 60:+.0f}"
            print(f"{ds:10s} {('—' if fa is None else f'{fa:%Y-%m-%d %H:%M}'):>25s} "
                  f"{mb:>18s} {('—' if fc is None else f'{fc:%Y-%m-%d %H:%M}'):>26s} {len(d):5d}")

        piv = g.pivot_table(index="probe_time_pt", columns="dataset",
                            values="available", aggfunc="last")
        # 区分「未发布」与「本次探测网络失败」，否则 SSL 全挂会被误读成数据撤回
        err = g.pivot_table(index="probe_time_pt", columns="dataset",
                            values="error", aggfunc="last")
        st = piv.astype(object)
        for i in st.index:
            for c in st.columns:
                e = err.loc[i, c] if c in err.columns else ""
                e = "" if pd.isna(e) else str(e)
                if bool(piv.loc[i, c]):
                    st.loc[i, c] = "OK"
                elif e and "no csv" not in e.lower() and "no_data" not in e.lower():
                    st.loc[i, c] = "ERR"
                else:
                    st.loc[i, c] = "-"
        print("\ntimeline (OK=可得 / -=未发布 / ERR=探测失败):")
        print(st.to_string())


if __name__ == "__main__":
    main()
