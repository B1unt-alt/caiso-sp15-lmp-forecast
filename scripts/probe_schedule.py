#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""手动控制「条件字段可得性」探测任务（Windows 任务计划）。

用户要求：探测不常驻，喊开始才开，喊停止就停。

用法：
  python scripts/probe_schedule.py start                 # 启用并立刻跑一次，之后每 3 分钟
  python scripts/probe_schedule.py start --minutes 15    # 改频率（会按新频率重建任务）
  python scripts/probe_schedule.py stop                  # 停掉并禁用（保留任务定义，方便再次启动）
  python scripts/probe_schedule.py status                # 查看状态
  python scripts/probe_schedule.py register --minutes 3  # 重建任务（任务丢了或 16 天窗口过期时用）
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK = "CAISO_ConditionalProbe"
LEGACY_TASK = "CAISO_ConditionalProbe_15min"  # 旧名字，注册新任务时顺手删掉
DEFAULT_MINUTES = 3
SENTINEL = 2  # schtasks 找不到任务


def _run(args: list[str], quiet: bool = False) -> int:
    r = subprocess.run(args, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    if not quiet:
        out = (r.stdout or "").strip() or (r.stderr or "").strip()
        if out:
            print(out)
    return r.returncode


def exists() -> bool:
    return _run(["schtasks", "/Query", "/TN", TASK], quiet=True) == 0


def status() -> int:
    if not exists():
        print(f"{TASK}: 未注册（先跑 register）")
        return 1
    ps = ("Get-ScheduledTask -TaskName '%s' | "
          "Select-Object -ExpandProperty State" % TASK)
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    state = (r.stdout or "").strip()
    info = subprocess.run(["schtasks", "/Query", "/TN", TASK, "/FO", "LIST"],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(f"{TASK}: {state or 'UNKNOWN'}  间隔 {current_minutes()} 分钟")
    for line in (info.stdout or "").splitlines():
        if any(k in line for k in ("Next", "下次", "上次", "Last", "状态", "Status")):
            print("  " + line.strip())
    return 0


def current_minutes() -> int | None:
    """从任务 XML 里读重复间隔（PT3M -> 3）；读不到返回 None。"""
    r = subprocess.run(["schtasks", "/Query", "/TN", TASK, "/XML"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        return None
    m = re.search(r"<Interval>PT(\d+)M</Interval>", r.stdout or "")
    return int(m.group(1)) if m else None


def register(minutes: int = DEFAULT_MINUTES) -> int:
    py = sys.executable
    script = ROOT / "scripts" / "probe_conditional_dam_fields.py"
    # 单轮正常只需数秒；网络抖动时 fetch 会重试，给足余量避免被计划器中途杀掉
    limit = max(minutes * 5, 15)
    ps = f"""$ErrorActionPreference = 'Stop'
try {{ Stop-ScheduledTask -TaskName '{TASK}' -ErrorAction SilentlyContinue }} catch {{}}
try {{ Unregister-ScheduledTask -TaskName '{LEGACY_TASK}' -Confirm:$false -ErrorAction SilentlyContinue }} catch {{}}
$act = New-ScheduledTaskAction -Execute '{py}' -Argument '"{script}"' -WorkingDirectory '{ROOT}'
$trg = New-ScheduledTaskTrigger -Once -At ((Get-Date).AddMinutes(1)) `
    -RepetitionInterval (New-TimeSpan -Minutes {minutes}) `
    -RepetitionDuration (New-TimeSpan -Days 16)
$set = New-ScheduledTaskSettingsSet -StartWhenAvailable `
    -ExecutionTimeLimit (New-TimeSpan -Minutes {limit}) -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName '{TASK}' -Action $act -Trigger $trg -Settings $set `
    -Description 'Probe CAISO conditional DAM fields before 10:00 PT cutoff' -Force | Out-Null
Write-Output 'registered {TASK} every {minutes} min'
"""
    tmp = Path(tempfile.mkdtemp()) / "register_probe.ps1"
    tmp.write_text(ps, encoding="utf-8-sig")  # PS 5.1 需要 BOM 才按 UTF-8 读中文路径
    return _run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(tmp)])


def start(minutes: int = DEFAULT_MINUTES) -> int:
    if not exists():
        print("任务不存在，先注册")
        rc = register(minutes)
        if rc != 0:
            return rc
    else:
        cur = current_minutes()
        if cur != minutes:
            print(f"当前间隔 {cur} 分钟，改为 {minutes} 分钟，重建任务")
            rc = register(minutes)
            if rc != 0:
                return rc
    _run(["schtasks", "/Change", "/TN", TASK, "/ENABLE"], quiet=True)
    rc = _run(["schtasks", "/Run", "/TN", TASK], quiet=True)
    print(f"{TASK}: 已启用并触发一次（之后每 {minutes} 分钟）" if rc == 0 else f"启动失败 rc={rc}")
    return rc


def stop() -> int:
    if not exists():
        print(f"{TASK}: 任务不存在，无需停止")
        return 0
    _run(["schtasks", "/End", "/TN", TASK], quiet=True)
    _run(["schtasks", "/Change", "/TN", TASK, "/DISABLE"], quiet=True)
    print(f"{TASK}: 已停止并禁用")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["start", "stop", "status", "register"])
    ap.add_argument("--minutes", type=int, default=DEFAULT_MINUTES,
                    help=f"重复间隔（分钟），默认 {DEFAULT_MINUTES}")
    args = ap.parse_args()
    if args.action in ("start", "register"):
        return {"start": start, "register": register}[args.action](args.minutes)
    return {"stop": stop, "status": status}[args.action]()


if __name__ == "__main__":
    sys.exit(main())
