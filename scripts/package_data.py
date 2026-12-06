#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
把 data_raw 下的原始数据打包成一个 zip。

默认包含：
- oasis/<dataset>/raw/*.zip      OASIS 原始 ZIP
- oasis/<dataset>/csv/*.csv      解压后的 CSV
- todays_outlook/<report>/*.csv  每日 5 分钟 CSV
- vari/*                         外部参照 LMP
- manifest/*                     请求/失败记录
- README.md, verification_report.md
默认包含 combined/（派生合并表），可用 --no-combined 排除。

用法：
python scripts/package_data.py
python scripts/package_data.py --out CAISO_raw_2025-01-01_2026-11-18.zip
python scripts/package_data.py --no-raw-zips
python scripts/package_data.py --include-combined
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data_raw"


def collect(include_raw: bool, include_csv: bool, include_combined: bool) -> list[Path]:
    files: list[Path] = []
    if include_raw:
        files += sorted(DATA.glob("oasis/*/raw/*.zip"))
    if include_csv:
        files += sorted(DATA.glob("oasis/*/csv/*.csv"))
    files += sorted(DATA.glob("todays_outlook/*/*.csv"))
    files += sorted(DATA.glob("vari/*"))
    files += sorted(DATA.glob("manifest/*.csv"))
    for name in ("README.md", "verification_report.md", "continuity_report.md"):
        p = DATA / name
        if p.exists():
            files.append(p)
    if include_combined:
        files += sorted(DATA.glob("combined/*.csv.gz"))
        idx = DATA / "combined" / "_dataset_index.csv"
        if idx.exists():
            files.append(idx)
    # 去重、排序
    seen = set()
    out = []
    for p in files:
        if p.is_file() and p not in seen:
            seen.add(p)
            out.append(p)
    return out


def package_readme(include_raw: bool, include_csv: bool,
                   include_combined: bool) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    parts = [
        "# CAISO 原始数据包",
        "",
        f"- 生成时间：{now}",
        "- 时间范围：2024-01-01 至 2026-11-18（America/Los_Angeles）",
        "- 赛题：全国“AI+电力市场”应用大赛 · 线上组电价预测赛道",
        "- 节点：CAISO SP15 `TH_SP15_GEN-APND`，日前市场 DAM",
        "",
        "## 目录",
        "",
    ]
    if include_raw:
        parts.append("- `oasis/<dataset>/raw/`：CAISO OASIS 原始 ZIP")
    if include_csv:
        parts.append("- `oasis/<dataset>/csv/`：从 ZIP 解压的 CSV")
    if include_combined:
        parts.append("- `combined/`：合并、去重后的分析表（`.csv.gz`）")
    parts += [
        "- `todays_outlook/<report>/`：Today's Outlook 每日 5 分钟 CSV",
        "- `vari/`：外部参照 LMP 文件",
        "- `manifest/`：下载请求与失败记录",
        "- `verification_report.md`：完整校验报告",
        "",
        "## 数据口径",
        "",
        "- OASIS 原始时间为 GMT；合并/校验时会额外生成 `interval_start_utc`、"
        "`interval_start_local`、`operating_day`、`hour_ending`。",
        "- LMP 单位 `$/MWh`；负荷/风光/AS 单位 `MW`。",
        "- `SLD_FCST` 的 `CA ISO-TAC` 行是 CAISO 系统合计。",
        "- `SLD_REN_FCST` 的 `TRADING_HUB=SP15`，含 Solar / Wind 两类。",
        "",
        "## 已核对",
        "",
        "- DA LMP：25,272 行，1053 天，每日 24 时段；重复时间戳 0；"
        "恒等式 `LMP=ENERGY+CONG+LOSS+GHG` 最大残差 0.000050。",
        "- 外部 SP15 参照：2026-11-11~11-18，192 小时，"
        "max abs diff 0.000000，corr 1.000000。",
        "- Today's Outlook：demand/netdemand/fuelsource 各 1053 天，"
        "每日 5 分钟数据，重复时间戳 0；fuelsource 有 6 天为部分数据。",
        "",
        "## 缺口（源数据缺失，不是下载失败）",
        "",
        "- ren_dam / ren_hasp：2024-03-03~04-02；2025-03-04~04-03；"
        "2026-02-08~03-10（各 93 天）",
        "- ren_rtpd：2024-03-04~03-10；2025-03-05~03-11；"
        "2026-03-04~03-10（21 天）",
        "- ren_rtd：2024-03-07~03-09；2025-03-08~03-10；"
        "2026-03-06~03-08（9 天）",
        "- atc_dam：2026-05-01~05-04（4 天）",
        "- 2026-11-18 的 load_actual / ren_actual / RT LMP 尚未完整，属当天数据未出。",
        "",
        "## 注意",
        "",
        "- OASIS 是市场出清数据，Today's Outlook 是实时遥测，二者不可混用。",
        "- D 日实际负荷/实际风光/实时电价不能作为 D 日同日特征。",
        "- `SLD_FCST` DAM 的 CSV 没有发布时间字段，无法从历史文件回溯"
        "“D-1 10:00 前是否已发布”；实测前建议 D 日特征先用 2DA/7DA。",
        "",
    ]
    if include_combined:
        parts.append("- 本包包含 `combined/` 派生合并表（`.csv.gz`），是分析用表，不是原始文件。")
        parts.append("")
    return "\n".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser(description="打包 data_raw 原始数据")
    ap.add_argument("--out", default="CAISO_raw_2024-01-01_2026-11-18.zip",
                    help="输出 zip 路径")
    ap.add_argument("--no-raw-zips", action="store_true", help="不包含 OASIS 原始 ZIP")
    ap.add_argument("--no-csv", action="store_true", help="不包含解压后的 CSV")
    ap.add_argument("--include-combined", dest="include_combined",
                    action="store_true", default=True,
                    help="包含 combined/ 派生合并表（默认包含）")
    ap.add_argument("--no-combined", dest="include_combined",
                    action="store_false",
                    help="不包含 combined/ 派生合并表")
    args = ap.parse_args()

    if not DATA.exists():
        print(f"找不到 {DATA}")
        return 1

    include_raw = not args.no_raw_zips
    include_csv = not args.no_csv
    files = collect(include_raw, include_csv, args.include_combined)
    if not files:
        print("没有可打包的文件")
        return 1

    total = sum(p.stat().st_size for p in files)
    print(f"文件数：{len(files)}；未压缩总大小：{total / 1e9:.2f} GB")
    print(f"输出：{args.out}")

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)

    root_prefix = "CAISO_raw_2024-01-01_2026-11-18"
    readme = package_readme(include_raw, include_csv, args.include_combined)

    started = time.time()
    with zipfile.ZipFile(out, "w", allowZip64=True,
                         compression=zipfile.ZIP_DEFLATED,
                         compresslevel=6) as zf:
        # 包内说明
        zf.writestr(f"{root_prefix}/PACKAGE_README.md", readme.encode("utf-8"))

        for i, p in enumerate(files, 1):
            rel = p.relative_to(DATA).as_posix()
            arc = f"{root_prefix}/{rel}"
            # 已压缩的容器不再 deflate，省时间
            if p.suffix.lower() in (".zip", ".gz", ".jpg", ".jpeg", ".png"):
                comp = zipfile.ZIP_STORED
            else:
                comp = zipfile.ZIP_DEFLATED
            zf.write(p, arcname=arc, compress_type=comp)
            if i % 100 == 0 or i == len(files):
                done = sum(q.stat().st_size for q in files[:i])
                pct = done / total * 100 if total else 0
                print(f"  {i}/{len(files)} 文件，{done / 1e9:.2f} GB，{pct:.1f}%，"
                      f"{time.time() - started:.0f}s", flush=True)

    size = out.stat().st_size
    print(f"完成：{out}（{size / 1e9:.2f} GB，{len(files)} 个文件 + PACKAGE_README.md，"
          f"用时 {time.time() - started:.0f}s）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
