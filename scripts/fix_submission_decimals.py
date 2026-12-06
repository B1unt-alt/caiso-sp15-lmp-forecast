#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""检查并修复提交表：pred_da_price 必须 5 位小数，不足补 0。

只改价格字段，其余字节（标题、OPR_DT 写法、行尾逗号、CRLF、BOM）原样保留。
Excel 打开另存会把 `48.32090` 写成 `48.3209`，用这个脚本补回来。

用法：
  python scripts/fix_submission_decimals.py <提交.csv>            # 只检查
  python scripts/fix_submission_decimals.py <提交.csv> --write     # 修复并写回
"""
from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
from pathlib import Path

PATTERN = re.compile(r"-?\d+\.\d{5}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    p = Path(args.path)
    raw = p.read_bytes()
    bom = raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig")
    newline = "\r\n" if "\r\n" in text else "\n"
    lines = text.split(newline)

    bad: list[tuple[int, int, str, str]] = []  # (line_idx, he, old, new)
    seen_he = []
    for i, line in enumerate(lines):
        parts = next(csv.reader([line])) if line.strip() else []
        if len(parts) != 6:
            continue
        try:
            he = int(parts[2])
        except ValueError:
            continue
        if not (1 <= he <= 24):
            continue
        seen_he.append(he)
        v = parts[5]
        if PATTERN.fullmatch(v):
            continue
        if not line.endswith(v) or line.endswith(","):
            raise SystemExit(f"第 {i+1} 行结构异常，拒绝修改：{line!r}")
        new = f"{float(v):.5f}"
        bad.append((i, he, v, new))
        lines[i] = line[: line.rfind(",") + 1] + new

    print(f"数据行 {len(seen_he)}，HE 完整={seen_he == list(range(1, 25))}")
    if not bad:
        print("全部符合 5 位小数，无需修改")
        return 0
    print(f"不符合 5 位小数：{len(bad)} 行")
    for _, he, old, new in bad:
        print(f"  HE{he:2d}: {old!r} -> {new!r}")

    if not args.write:
        print("（只检查；加 --write 才会写回）")
        return 1

    backup = p.with_name(p.stem + ".before_decimal_fix.csv")
    if not backup.exists():
        shutil.copy2(p, backup)
    out = newline.join(lines)
    p.write_bytes((b"\xef\xbb\xbf" if bom else b"") + out.encode("utf-8"))
    print(f"已写回 {p}\n备份 {backup}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
