#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
CAISO 数据批量下载器（线上组 · 电价预测赛道）

下载内容
--------
1. OASIS 市场数据（按调研报告的表 1）：
   - SP15 日前节点电价：PRC_LMP, DAM, TH_SP15_GEN-APND
   - SP15 实时节点电价：PRC_INTVL_LMP, RTM
   - 系统负荷：SLD_FCST 的 ACTUAL / DAM / 2DA / 7DA / RTM
   - 风电光伏：SLD_REN_FCST 的 ACTUAL / DAM / HASP / RTPD / RTD（SP15）
   - 日前调度：ENE_SLRS, DAM
   - 可用输电容量：TRNS_ATC, DAM
   - 输电停运：TRNS_OUTAGE
   - 辅助服务：AS_REQ / AS_RESULTS / PRC_AS, DAM
2. Today's Outlook 五分钟遥测：
   - fuelsource.csv：发电结构、电池充放电、进口
   - demand.csv：实际负荷
   - netdemand.csv：实际净负荷

输出目录
--------
<out>/
  oasis/<dataset>/raw/*.zip          原始 ZIP
  oasis/<dataset>/csv/*.csv          解压后的 CSV
  todays_outlook/<report>/*.csv      每日 CSV（文件名即日期）
  combined/*.csv.gz                  合并后的单文件（每个数据集一个）
  combined/_dataset_index.csv        文件清单
  manifest/download_manifest.csv     每次请求的记录
  manifest/failures.csv              失败记录
  README.md                          目录说明

用法
----
python scripts/download_caiso_data.py --dry-run
python scripts/download_caiso_data.py --start 2025-01-01 --end 2026-11-18
python scripts/download_caiso_data.py --only lmp_dam_sp15,load_2da --start 2025-10-01 --end 2025-10-31
python scripts/download_caiso_data.py --only outlook_fuelsource --start 2025-01-01 --end 2025-01-03
python scripts/download_caiso_data.py --proxy http://127.0.0.1:7890
python scripts/download_caiso_data.py --combine-only

说明
----
- OASIS 时间参数为 GMT，脚本按 America/Los_Angeles 的本地日边界换算。
- OASIS 请求间隔默认 5.2 秒；遇到 429 会退避重试。
- 如果单次时间跨度过大，脚本会自动二分拆小；1 天仍失败则记录失败。
- 首次运行建议先用 --dry-run 看请求量，再用小日期范围试跑。
- 如果 oasis.caiso.com 在你的网络不可达，可用 --proxy 指定代理；
  www.caiso.com 的 Today's Outlook 走 CloudFront，通常可直连。
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import re
import sys
import time
import zipfile
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib.parse import urlparse


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
LA = ZoneInfo("America/Los_Angeles")
UTC = timezone.utc
OASIS_BASE = "https://oasis.caiso.com/oasisapi/SingleZip"
OUTLOOK_BASE = "https://www.caiso.com/outlook"
DEFAULT_START = date(2024, 1, 1)
DEFAULT_DELAY_OASIS = 5.2
DEFAULT_DELAY_WEB = 1.0
USER_AGENT = "caiso-data-downloader/1.0 (competition research; contact: team)"

MANIFEST_FIELDS = [
    "dataset", "queryname", "market_run_id", "node", "trading_hub",
    "chunk_start", "chunk_end", "url", "status", "http_code", "bytes",
    "file_path", "fetched_at_utc", "error",
]
FAIL_FIELDS = [
    "dataset", "chunk_start", "chunk_end", "url", "status", "error",
    "fetched_at_utc",
]


# ---------------------------------------------------------------------------
# 数据集定义
# ---------------------------------------------------------------------------
@dataclass
class Spec:
    key: str
    queryname: str
    desc: str
    param_variants: list[dict]
    chunk_days: int = 31


SPECS: list[Spec] = [
    Spec("lmp_dam_sp15", "PRC_LMP", "SP15 日前节点电价",
         [{"market_run_id": "DAM", "node": "TH_SP15_GEN-APND"}], 31),
    Spec("lmp_rtm_sp15", "PRC_INTVL_LMP", "SP15 实时节点电价",
         [{"market_run_id": "RTM", "node": "TH_SP15_GEN-APND"}], 7),
    Spec("load_actual", "SLD_FCST", "系统负荷实际值",
         [{"market_run_id": "ACTUAL"}], 31),
    Spec("load_dam", "SLD_FCST", "系统负荷日前预测",
         [{"market_run_id": "DAM"}], 31),
    Spec("load_2da", "SLD_FCST", "系统负荷提前两天预测",
         [{"market_run_id": "2DA"}], 31),
    Spec("load_7da", "SLD_FCST", "系统负荷提前七天预测",
         [{"market_run_id": "7DA"}], 31),
    Spec("load_rtm", "SLD_FCST", "系统负荷实时滚动预测",
         [{"market_run_id": "RTM"}], 31),
    Spec("ren_actual", "SLD_REN_FCST", "风光实际出力（SP15）",
         [{"market_run_id": "ACTUAL", "trading_hub": "SP15"},
          {"market_run_id": "ACTUAL"}], 31),
    Spec("ren_dam", "SLD_REN_FCST", "风光日前预测（SP15）",
         [{"market_run_id": "DAM", "trading_hub": "SP15"},
          {"market_run_id": "DAM"}], 31),
    Spec("ren_hasp", "SLD_REN_FCST", "风光小时前预测（SP15）",
         [{"market_run_id": "HASP", "trading_hub": "SP15"},
          {"market_run_id": "HASP"}], 31),
    Spec("ren_rtpd", "SLD_REN_FCST", "风光 15 分钟滚动预测（SP15）",
         [{"market_run_id": "RTPD", "trading_hub": "SP15"},
          {"market_run_id": "RTPD"}], 7),
    Spec("ren_rtd", "SLD_REN_FCST", "风光 5 分钟滚动预测（SP15）",
         [{"market_run_id": "RTD", "trading_hub": "SP15"},
          {"market_run_id": "RTD"}], 3),
    Spec("slrs_dam", "ENE_SLRS", "日前发电/进口/出口调度",
         [{"market_run_id": "DAM"}], 31),
    Spec("atc_dam", "TRNS_ATC", "可用输电容量",
         [{"market_run_id": "DAM"}, {}], 31),
    Spec("outage", "TRNS_OUTAGE", "输电停运/计划检修",
         [{"market_run_id": "DAM"}, {}], 31),
    Spec("as_req", "AS_REQ", "辅助服务需求",
         [{"market_run_id": "DAM", "as_type": "ALL", "as_region": "ALL"},
          {"market_run_id": "DAM"}], 31),
    Spec("as_results", "AS_RESULTS", "辅助服务采购结果",
         [{"market_run_id": "DAM", "as_type": "ALL", "as_region": "ALL"},
          {"market_run_id": "DAM"}], 31),
    Spec("as_price", "PRC_AS", "辅助服务价格",
         [{"market_run_id": "DAM", "as_type": "ALL", "as_region": "ALL"},
          {"market_run_id": "DAM"}], 31),
]

OUTLOOK_REPORTS = ["fuelsource", "demand", "netdemand"]
OUTLOOK_KEYS = [f"outlook_{r}" for r in OUTLOOK_REPORTS]

# 合并去重的业务主键：同一天的 1-day 更新块会与旧 31-day 块重叠，
# 不能按“所有列”去重（GROUP/POS 会不同），要按业务主键保留最新一条。
BIZ_KEYS = {
    "lmp_dam_sp15": ["INTERVALSTARTTIME_GMT", "NODE", "MARKET_RUN_ID", "XML_DATA_ITEM"],
    "lmp_rtm_sp15": ["INTERVALSTARTTIME_GMT", "NODE", "MARKET_RUN_ID", "XML_DATA_ITEM"],
    "load_actual": ["OPR_DT", "OPR_HR", "OPR_INTERVAL", "TAC_AREA_NAME", "XML_DATA_ITEM"],
    "load_dam": ["OPR_DT", "OPR_HR", "OPR_INTERVAL", "TAC_AREA_NAME", "XML_DATA_ITEM"],
    "load_2da": ["OPR_DT", "OPR_HR", "OPR_INTERVAL", "TAC_AREA_NAME", "XML_DATA_ITEM"],
    "load_7da": ["OPR_DT", "OPR_HR", "OPR_INTERVAL", "TAC_AREA_NAME", "XML_DATA_ITEM"],
    "load_rtm": ["OPR_DT", "OPR_HR", "OPR_INTERVAL", "TAC_AREA_NAME", "XML_DATA_ITEM"],
    "ren_actual": ["OPR_DT", "OPR_HR", "OPR_INTERVAL", "TRADING_HUB", "RENEWABLE_TYPE", "XML_DATA_ITEM"],
    "ren_dam": ["OPR_DT", "OPR_HR", "OPR_INTERVAL", "TRADING_HUB", "RENEWABLE_TYPE", "XML_DATA_ITEM"],
    "ren_hasp": ["OPR_DT", "OPR_HR", "OPR_INTERVAL", "TRADING_HUB", "RENEWABLE_TYPE", "XML_DATA_ITEM"],
    "ren_rtpd": ["OPR_DT", "OPR_HR", "OPR_INTERVAL", "TRADING_HUB", "RENEWABLE_TYPE", "XML_DATA_ITEM"],
    "ren_rtd": ["OPR_DT", "OPR_HR", "OPR_INTERVAL", "TRADING_HUB", "RENEWABLE_TYPE", "XML_DATA_ITEM"],
    "slrs_dam": ["OPR_DT", "OPR_HR", "OPR_INTERVAL", "SLRS_TYPE", "TAC_ZONE_NAME", "SCHEDULE", "XML_DATA_ITEM"],
    "atc_dam": ["OPR_DT", "OPR_HR", "TI_ID", "TI_DIRECTION", "TI_CONSTRAINT_ID", "XML_DATA_ITEM"],
    "outage": ["TI_ID", "START_DATE", "START_HOUR", "END_DATE", "END_HOUR", "EQUIPMENT_OUTAGE"],
    "as_req": ["OPR_DT", "OPR_HR", "ANC_TYPE", "ANC_REGION", "XML_DATA_ITEM"],
    "as_results": ["OPR_DT", "OPR_HR", "ANC_TYPE", "ANC_REGION", "XML_DATA_ITEM", "RESULT_TYPE"],
    "as_price": ["OPR_DT", "OPR_HR", "ANC_TYPE", "ANC_REGION", "XML_DATA_ITEM", "OPR_TYPE"],
}


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------
class NetworkError(RuntimeError):
    pass


class OasisError(RuntimeError):
    pass


class DateRangeError(OasisError):
    pass


class ParamError(OasisError):
    pass


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def fmt_oasis_gmt(dt: datetime) -> str:
    """OASIS 需要 YYYYMMDDTHH:MM-0000。dt 必须是 UTC。"""
    return dt.astimezone(UTC).strftime("%Y%m%dT%H:%M-0000")


def local_midnight_utc(d: date) -> datetime:
    return datetime(d.year, d.month, d.day, 0, 0, tzinfo=LA).astimezone(UTC)


def date_chunks(start: date, end: date, days: int) -> Iterable[tuple[date, date]]:
    if days < 1:
        days = 1
    cur = start
    while cur <= end:
        chunk_end = min(cur + timedelta(days=days - 1), end)
        yield cur, chunk_end
        cur = chunk_end + timedelta(days=1)


def count_chunks(start: date, end: date, days: int) -> int:
    return sum(1 for _ in date_chunks(start, end, days))


def is_dns_error(exc: BaseException) -> bool:
    s = str(exc).lower()
    return any(x in s for x in [
        "name resolution", "getaddrinfo", "failed to resolve",
        "nodename nor servname", "name or service not known",
    ])


def now_utc_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# 日志文件
# ---------------------------------------------------------------------------
def append_csv(path: Path, fields: list[str], row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if not exists:
            w.writeheader()
        w.writerow(row)


# ---------------------------------------------------------------------------
# 网络请求
# ---------------------------------------------------------------------------
class HostSSLAdapter(HTTPAdapter):
    """
    当系统 DNS 无法解析某个域名时，用已知 IP 连接，同时保留原始 Host 和 SNI。
    适用于 DNS 被污染/拦截，但目标 IP 可达的情况。
    """

    def __init__(self, hostname: str, ip: str, **kwargs):
        self.hostname = hostname
        self.ip = ip
        super().__init__(**kwargs)

    def init_poolmanager(self, *args, **kwargs):
        kwargs["server_hostname"] = self.hostname
        kwargs["assert_hostname"] = self.hostname
        return super().init_poolmanager(*args, **kwargs)

    def send(self, request, **kwargs):
        p = urlparse(request.url)
        if p.hostname == self.hostname:
            request.url = request.url.replace(f"//{p.hostname}", f"//{self.ip}", 1)
            request.headers["Host"] = self.hostname
        return super().send(request, **kwargs)


def resolve_doh(host: str, timeout: int = 12) -> list[str]:
    """通过 Google DoH 解析 A 记录（系统 DNS 不可用时使用）。"""
    try:
        r = requests.get(
            "https://dns.google/resolve",
            params={"name": host, "type": "A"},
            timeout=timeout,
            headers={"User-Agent": USER_AGENT},
        )
        answers = r.json().get("Answer", [])
        return [a["data"] for a in answers if a.get("type") == 1]
    except Exception:
        return []


def make_session(proxy: str | None, doh: bool = False) -> requests.Session:
    s = requests.Session()
    s.headers.update({
        "User-Agent": USER_AGENT,
        "Accept": "*/*",
    })
    if proxy:
        s.proxies.update({"http": proxy, "https": proxy})
    elif doh:
        for host in ("www.caiso.com", "oasis.caiso.com"):
            ips = resolve_doh(host)
            if ips:
                log(f"DoH 解析 {host} -> {ips[0]}")
                s.mount(f"https://{host}/", HostSSLAdapter(host, ips[0]))
            else:
                log(f"DoH 解析 {host} 失败，使用系统 DNS")
    return s


def request_with_retry(
    session: requests.Session,
    url: str,
    params: dict | None = None,
    timeout: int = 90,
    attempts: int = 5,
    base_sleep: float = 10.0,
) -> requests.Response:
    last_exc: Exception | None = None
    for i in range(attempts):
        try:
            r = session.get(url, params=params, timeout=timeout)
            if r.status_code == 429:
                retry_after = r.headers.get("Retry-After")
                wait = float(retry_after) if retry_after else base_sleep
                wait = max(wait, 10.0)
                log(f"  429 限流，等待 {wait:.0f}s 后重试")
                time.sleep(wait)
                continue
            if r.status_code >= 500:
                raise requests.HTTPError(f"HTTP {r.status_code}")
            return r
        except requests.exceptions.ConnectionError as e:
            if is_dns_error(e):
                raise NetworkError(str(e)) from e
            last_exc = e
        except requests.RequestException as e:
            last_exc = e
        if i < attempts - 1:
            wait = min(60.0, base_sleep * (2 ** i))
            log(f"  请求失败（{type(last_exc).__name__}），{wait:.0f}s 后重试")
            time.sleep(wait)
    raise NetworkError(f"请求失败：{last_exc}")


# ---------------------------------------------------------------------------
# OASIS 下载
# ---------------------------------------------------------------------------
def classify_oasis_error(text: str) -> OasisError:
    low = text.lower()
    if any(x in low for x in ["no data", "no result", "no results", "1003"]):
        return OasisError("NO_DATA: " + text[:300])
    if any(x in low for x in [
        "date range", "too large", "exceed", "maximum", "1004",
        "range of dates", "date range is",
    ]):
        return DateRangeError(text[:500])
    if any(x in low for x in [
        "parameter", "invalid", "not valid", "unrecognized",
        "missing", "required", "1002",
    ]):
        return ParamError(text[:500])
    return OasisError(text[:500])


def extract_oasis_zip(content: bytes, zip_path: Path, csv_dir: Path) -> list[Path]:
    """保存 ZIP，解压其中的 CSV；如果没有 CSV，解析错误信息。"""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    csv_dir.mkdir(parents=True, exist_ok=True)
    zip_path.write_bytes(content)

    try:
        zf = zipfile.ZipFile(io.BytesIO(content))
    except zipfile.BadZipFile as e:
        raise OasisError(f"返回内容不是 ZIP：{content[:200]!r}") from e

    with zf:
        names = zf.namelist()
        csv_names = [n for n in names if n.lower().endswith(".csv")]
        if csv_names:
            saved: list[Path] = []
            for name in csv_names:
                member = Path(name).name
                out = csv_dir / f"{zip_path.stem}__{member}"
                out.write_bytes(zf.read(name))
                saved.append(out)
            return saved

        # 没有 CSV：读取 XML / 文本错误
        texts: list[str] = []
        for name in names:
            if name.lower().endswith((".xml", ".txt", ".html")):
                try:
                    texts.append(zf.read(name).decode("utf-8", "replace"))
                except Exception:
                    pass
            elif not name.endswith("/"):
                try:
                    texts.append(zf.read(name).decode("utf-8", "replace"))
                except Exception:
                    pass
        text = "\n".join(texts) if texts else content[:1000].decode("utf-8", "replace")
        m = re.search(r"<ERR_DESC>(.*?)</ERR_DESC>", text, re.S | re.I)
        if m:
            text = m.group(1)
        m = re.search(r"<ERR_CODE>(.*?)</ERR_CODE>", text, re.S | re.I)
        code = m.group(1).strip() if m else ""
        raise classify_oasis_error((f"ERR_CODE={code}; " if code else "") + text)


def download_chunk(
    session: requests.Session,
    spec: Spec,
    start: date,
    end: date,
    out_root: Path,
    delay: float,
    timeout: int,
    force: bool,
    manifest_path: Path,
    fail_path: Path,
    attempts: int = 4,
) -> str:
    """下载一个日期块。返回 success / skip / fail。"""
    ds_dir = out_root / "oasis" / spec.key
    raw_dir = ds_dir / "raw"
    csv_dir = ds_dir / "csv"
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_dir.mkdir(parents=True, exist_ok=True)

    stem = f"{start.isoformat()}_{end.isoformat()}"
    zip_path = raw_dir / f"{stem}.zip"
    existing_csvs = list(csv_dir.glob(f"{stem}__*.csv"))
    if not force and zip_path.exists() and zip_path.stat().st_size > 0 and existing_csvs:
        return "skip"

    last_error = ""
    for variant_idx, variant in enumerate(spec.param_variants):
        params = {
            "queryname": spec.queryname,
            "version": "1",
            "resultformat": "6",
            "startdatetime": fmt_oasis_gmt(local_midnight_utc(start)),
            "enddatetime": fmt_oasis_gmt(local_midnight_utc(end + timedelta(days=1))),
        }
        params.update(variant)
        url = OASIS_BASE + "?" + "&".join(f"{k}={v}" for k, v in params.items())

        try:
            r = request_with_retry(session, OASIS_BASE, params=params,
                                   timeout=timeout, attempts=attempts)
            if r.status_code >= 400:
                text = r.text[:800]
                raise classify_oasis_error(f"HTTP {r.status_code}: {text}")

            saved = extract_oasis_zip(r.content, zip_path, csv_dir)
            append_csv(manifest_path, MANIFEST_FIELDS, {
                "dataset": spec.key,
                "queryname": spec.queryname,
                "market_run_id": variant.get("market_run_id", ""),
                "node": variant.get("node", ""),
                "trading_hub": variant.get("trading_hub", ""),
                "chunk_start": start.isoformat(),
                "chunk_end": end.isoformat(),
                "url": url,
                "status": "success",
                "http_code": r.status_code,
                "bytes": len(r.content),
                "file_path": str(zip_path),
                "fetched_at_utc": now_utc_iso(),
                "error": "",
            })
            log(f"  OK  {spec.key} {stem}  ({len(r.content)/1024:.0f} KB, {len(saved)} CSV)")
            time.sleep(delay)
            return "success"

        except DateRangeError as e:
            # 日期范围过大：二分
            if end > start:
                mid = start + (end - start) // 2
                log(f"  范围过大，拆分 {stem} -> {start}..{mid} / {mid+timedelta(days=1)}..{end}")
                s1 = download_chunk(session, spec, start, mid, out_root, delay, timeout,
                                    force, manifest_path, fail_path, attempts)
                s2 = download_chunk(session, spec, mid + timedelta(days=1), end, out_root,
                                    delay, timeout, force, manifest_path, fail_path, attempts)
                return "success" if "success" in (s1, s2) else "fail"
            last_error = str(e)
            break

        except ParamError as e:
            last_error = str(e)
            if variant_idx + 1 < len(spec.param_variants):
                log(f"  参数不被接受，尝试下一组参数：{spec.param_variants[variant_idx+1]}")
                continue
            break

        except OasisError as e:
            last_error = str(e)
            if "NO_DATA" in last_error:
                append_csv(manifest_path, MANIFEST_FIELDS, {
                    "dataset": spec.key,
                    "queryname": spec.queryname,
                    "market_run_id": variant.get("market_run_id", ""),
                    "node": variant.get("node", ""),
                    "trading_hub": variant.get("trading_hub", ""),
                    "chunk_start": start.isoformat(),
                    "chunk_end": end.isoformat(),
                    "url": url,
                    "status": "no_data",
                    "http_code": 200,
                    "bytes": 0,
                    "file_path": "",
                    "fetched_at_utc": now_utc_iso(),
                    "error": last_error,
                })
                return "no_data"
            break

    append_csv(fail_path, FAIL_FIELDS, {
        "dataset": spec.key,
        "chunk_start": start.isoformat(),
        "chunk_end": end.isoformat(),
        "url": "",
        "status": "fail",
        "error": last_error[:1000],
        "fetched_at_utc": now_utc_iso(),
    })
    log(f"  FAIL {spec.key} {stem}: {last_error[:160]}")
    return "fail"


def run_spec(
    session: requests.Session,
    spec: Spec,
    start: date,
    end: date,
    out_root: Path,
    delay: float,
    timeout: int,
    force: bool,
    manifest_path: Path,
    fail_path: Path,
    attempts: int = 4,
) -> dict:
    counts = {"success": 0, "skip": 0, "fail": 0, "no_data": 0}
    for cs, ce in date_chunks(start, end, spec.chunk_days):
        for outer in range(3):
            try:
                status = download_chunk(session, spec, cs, ce, out_root, delay,
                                        timeout, force, manifest_path, fail_path,
                                        attempts)
                counts[status] = counts.get(status, 0) + 1
                break
            except NetworkError as e:
                if is_dns_error(e):
                    log(f"{spec.key}: DNS 不可达，停止该数据集")
                    counts["fail"] += 1
                    return counts
                wait = 30 * (outer + 1)
                log(f"  {spec.key} {cs}..{ce} 网络错误（{outer+1}/3），"
                    f"{wait}s 后重试")
                if outer < 2:
                    time.sleep(wait)
                else:
                    counts["fail"] += 1
                    append_csv(fail_path, FAIL_FIELDS, {
                        "dataset": spec.key,
                        "chunk_start": cs.isoformat(),
                        "chunk_end": ce.isoformat(),
                        "url": "",
                        "status": "network_fail",
                        "error": str(e)[:1000],
                        "fetched_at_utc": now_utc_iso(),
                    })
    log(f"{spec.key} 完成：{counts}")
    return counts


# ---------------------------------------------------------------------------
# Today's Outlook 下载
# ---------------------------------------------------------------------------
def outlook_url(report: str, d: date, today: date) -> str:
    if d == today:
        return f"{OUTLOOK_BASE}/current/{report}.csv"
    return f"{OUTLOOK_BASE}/history/{d:%Y%m%d}/{report}.csv"


def download_outlook(
    session: requests.Session,
    report: str,
    start: date,
    end: date,
    out_root: Path,
    today: date,
    delay: float,
    timeout: int,
    force: bool,
    manifest_path: Path,
    fail_path: Path,
    attempts: int = 4,
) -> dict:
    key = f"outlook_{report}"
    out_dir = out_root / "todays_outlook" / report
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {"success": 0, "skip": 0, "fail": 0}
    cur = start
    while cur <= end and cur <= today:
        path = out_dir / f"{cur:%Y-%m-%d}.csv"
        if not force and path.exists() and path.stat().st_size > 0:
            counts["skip"] += 1
            cur += timedelta(days=1)
            continue
        url = outlook_url(report, cur, today)
        try:
            r = request_with_retry(session, url, timeout=timeout,
                                   attempts=attempts, base_sleep=5.0)
            if r.status_code == 404:
                raise OasisError("HTTP 404")
            if r.status_code >= 400:
                raise OasisError(f"HTTP {r.status_code}")
            path.write_bytes(r.content)
            append_csv(manifest_path, MANIFEST_FIELDS, {
                "dataset": key,
                "queryname": report,
                "market_run_id": "",
                "node": "",
                "trading_hub": "",
                "chunk_start": cur.isoformat(),
                "chunk_end": cur.isoformat(),
                "url": url,
                "status": "success",
                "http_code": r.status_code,
                "bytes": len(r.content),
                "file_path": str(path),
                "fetched_at_utc": now_utc_iso(),
                "error": "",
            })
            counts["success"] += 1
            if counts["success"] % 50 == 0:
                log(f"  {key}: {counts['success']} 天已下载")
            time.sleep(delay)
        except NetworkError as e:
            counts["fail"] += 1
            append_csv(fail_path, FAIL_FIELDS, {
                "dataset": key,
                "chunk_start": cur.isoformat(),
                "chunk_end": cur.isoformat(),
                "url": url,
                "status": "network_fail",
                "error": str(e)[:500],
                "fetched_at_utc": now_utc_iso(),
            })
            if is_dns_error(e):
                log(f"{key}: DNS 不可达，停止该报告（建议使用 --doh 或 --proxy）")
                break
        except OasisError as e:
            counts["fail"] += 1
            append_csv(fail_path, FAIL_FIELDS, {
                "dataset": key,
                "chunk_start": cur.isoformat(),
                "chunk_end": cur.isoformat(),
                "url": url,
                "status": "fail",
                "error": str(e)[:500],
                "fetched_at_utc": now_utc_iso(),
            })
        cur += timedelta(days=1)
    log(f"{key} 完成：{counts}")
    return counts


# ---------------------------------------------------------------------------
# 合并
# ---------------------------------------------------------------------------
def read_oasis_csv(path: Path) -> pd.DataFrame:
    try:
        raw = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    except Exception:
        return pd.DataFrame()
    if not raw:
        return pd.DataFrame()

    header_idx = None
    keys = ("INTERVALSTARTTIME_GMT", "LMP_PRC", "RENEW_FCST",
            "TAC_AREA_NAME", "TRADING_HUB")
    for i, line in enumerate(raw):
        up = line.upper()
        if any(k in up for k in keys):
            header_idx = i
            break
    if header_idx is None:
        for i, line in enumerate(raw):
            up = line.upper().strip()
            if up.startswith("TIME,") or ",MW," in up or up.endswith(",MW"):
                header_idx = i
                break
    if header_idx is None:
        return pd.DataFrame()

    text = "\n".join(raw[header_idx:])
    try:
        df = pd.read_csv(io.StringIO(text), on_bad_lines="skip")
    except Exception:
        return pd.DataFrame()

    if "INTERVALSTARTTIME_GMT" in df.columns:
        s = df["INTERVALSTARTTIME_GMT"].astype(str)
        df = df[s.str.match(r"^\d{4}-\d{2}-\d{2}", na=False)].copy()
    return df


def combine_oasis(out_root: Path) -> list[dict]:
    index: list[dict] = []
    oasis_root = out_root / "oasis"
    combined_dir = out_root / "combined"
    combined_dir.mkdir(parents=True, exist_ok=True)
    if not oasis_root.exists():
        return index

    for ds_dir in sorted(p for p in oasis_root.iterdir() if p.is_dir()):
        csv_dir = ds_dir / "csv"
        files = sorted(csv_dir.glob("*.csv")) if csv_dir.exists() else []
        if not files:
            continue
        frames = []
        for p in files:
            df = read_oasis_csv(p)
            if df.empty:
                continue
            df["source_file"] = p.name
            frames.append(df)
        if not frames:
            log(f"合并 {ds_dir.name}: 没有可解析的 CSV")
            continue
        out = pd.concat(frames, ignore_index=True)

        # 重叠分片去重：按业务主键保留最新分片（source_file 排序后 1-day 更新块在最后）
        before = len(out)
        key = [c for c in BIZ_KEYS.get(ds_dir.name, []) if c in out.columns]
        if not key:
            key = [c for c in out.columns if c != "source_file"]
        if "source_file" in out.columns:
            out = out.sort_values("source_file", kind="mergesort")
        out = out.drop_duplicates(subset=key, keep="last")
        if len(out) != before:
            log(f"去重 {ds_dir.name}: {before} -> {len(out)}")

        # 时间戳标准化
        if "INTERVALSTARTTIME_GMT" in out.columns:
            out["interval_start_utc"] = pd.to_datetime(
                out["INTERVALSTARTTIME_GMT"], utc=True, errors="coerce")
            out["interval_start_local"] = out["interval_start_utc"].dt.tz_convert(LA)
            out["operating_day"] = out["interval_start_local"].dt.strftime("%Y-%m-%d")
            # OASIS 的 OPR_HR 是权威 HE 标签；夏令时回拨日会到 HE25。
            # 不能简单用 local_hour+1，否则回拨日的 HE 会错位。
            if "OPR_HR" in out.columns:
                out["hour_ending"] = pd.to_numeric(out["OPR_HR"], errors="coerce")
            else:
                out["hour_ending"] = out["interval_start_local"].dt.hour + 1
            out = out.sort_values("interval_start_utc")

        out_path = combined_dir / f"oasis_{ds_dir.name}.csv.gz"
        out.to_csv(out_path, index=False, encoding="utf-8-sig", compression="gzip")
        index.append({
            "dataset": f"oasis_{ds_dir.name}",
            "file": str(out_path.relative_to(out_root)),
            "rows": len(out),
            "columns": ",".join(map(str, out.columns)),
            "bytes": out_path.stat().st_size,
            "generated_at_utc": now_utc_iso(),
        })
        log(f"合并 {ds_dir.name}: {len(out)} 行 -> {out_path.name}")

        # 电价数据额外生成宽表：一行一个时段，LMP 各分量一列
        if (ds_dir.name.startswith("lmp_")
                and "XML_DATA_ITEM" in out.columns and "MW" in out.columns):
            try:
                key_cols = [c for c in [
                    "INTERVALSTARTTIME_GMT", "INTERVALENDTIME_GMT",
                    "OPR_DT", "OPR_HR", "NODE", "MARKET_RUN_ID",
                    "interval_start_utc", "interval_start_local",
                    "operating_day", "hour_ending",
                ] if c in out.columns]
                wide = out.pivot_table(
                    index=key_cols, columns="XML_DATA_ITEM",
                    values="MW", aggfunc="first",
                ).reset_index()
                wide.columns.name = None
                wide = wide.rename(columns={
                    "LMP_PRC": "LMP",
                    "LMP_ENE_PRC": "LMP_ENERGY",
                    "LMP_CONG_PRC": "LMP_CONGESTION",
                    "LMP_LOSS_PRC": "LMP_LOSS",
                    "LMP_GHG_PRC": "LMP_GHG",
                })
                wide_path = combined_dir / f"oasis_{ds_dir.name}_wide.csv.gz"
                wide.to_csv(wide_path, index=False, encoding="utf-8-sig",
                            compression="gzip")
                index.append({
                    "dataset": f"oasis_{ds_dir.name}_wide",
                    "file": str(wide_path.relative_to(out_root)),
                    "rows": len(wide),
                    "columns": ",".join(map(str, wide.columns)),
                    "bytes": wide_path.stat().st_size,
                    "generated_at_utc": now_utc_iso(),
                })
                log(f"电价格式转换 {ds_dir.name}: {len(wide)} 行 -> {wide_path.name}")
            except Exception as e:
                log(f"电价宽表生成失败 {ds_dir.name}: {e}")
    return index


def combine_outlook(out_root: Path) -> list[dict]:
    index: list[dict] = []
    base = out_root / "todays_outlook"
    combined_dir = out_root / "combined"
    combined_dir.mkdir(parents=True, exist_ok=True)
    if not base.exists():
        return index

    for report_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        files = sorted(report_dir.glob("*.csv"))
        if not files:
            continue
        frames = []
        for p in files:
            try:
                df = pd.read_csv(p, encoding="utf-8-sig")
            except Exception:
                continue
            if df.empty:
                continue
            df["date"] = p.stem
            df["source_file"] = p.name
            frames.append(df)
        if not frames:
            continue
        out = pd.concat(frames, ignore_index=True)
        # 每日文件末尾会重复一个 00:00（实际是 24:00），去掉重复边界
        before = len(out)
        if "date" in out.columns and "Time" in out.columns:
            out = out.drop_duplicates(subset=["date", "Time"], keep="first")
        if len(out) != before:
            log(f"去重 outlook_{report_dir.name}: {before} -> {len(out)}")
        if "Time" in out.columns:
            out["timestamp_local"] = pd.to_datetime(
                out["date"].astype(str) + " " + out["Time"].astype(str),
                errors="coerce")
        out_path = combined_dir / f"todays_outlook_{report_dir.name}.csv.gz"
        out.to_csv(out_path, index=False, encoding="utf-8-sig", compression="gzip")
        index.append({
            "dataset": f"todays_outlook_{report_dir.name}",
            "file": str(out_path.relative_to(out_root)),
            "rows": len(out),
            "columns": ",".join(map(str, out.columns)),
            "bytes": out_path.stat().st_size,
            "generated_at_utc": now_utc_iso(),
        })
        log(f"合并 outlook_{report_dir.name}: {len(out)} 行 -> {out_path.name}")
    return index


def write_index(out_root: Path, index: list[dict]) -> None:
    if not index:
        return
    path = out_root / "combined" / "_dataset_index.csv"
    pd.DataFrame(index).to_csv(path, index=False, encoding="utf-8-sig")
    log(f"写入 {path}")


def write_readme(out_root: Path, start: date, end: date,
                 oasis_blocked: bool, oasis_attempted: bool = True) -> None:
    text = f"""# CAISO 数据下载目录

生成时间：{now_utc_iso()}
时间范围：{start.isoformat()} 至 {end.isoformat()}（America/Los_Angeles）

## 目录

- `oasis/<dataset>/raw/`：OASIS 原始 ZIP
- `oasis/<dataset>/csv/`：解压后的 CSV
- `todays_outlook/<report>/`：每日五分钟 CSV，文件名即日期
- `combined/`：每个数据集合并后的单文件（`.csv.gz`），以及 `_dataset_index.csv`
- `manifest/download_manifest.csv`：每次请求的记录
- `manifest/failures.csv`：失败记录

## 数据集

### OASIS

| key | 内容 | queryname | 关键参数 |
|---|---|---|---|
| lmp_dam_sp15 | SP15 日前节点电价 | PRC_LMP | market_run_id=DAM, node=TH_SP15_GEN-APND |
| lmp_rtm_sp15 | SP15 实时节点电价 | PRC_INTVL_LMP | market_run_id=RTM, node=TH_SP15_GEN-APND |
| load_actual | 系统负荷实际值 | SLD_FCST | market_run_id=ACTUAL |
| load_dam | 系统负荷日前预测 | SLD_FCST | market_run_id=DAM |
| load_2da | 提前两天负荷预测 | SLD_FCST | market_run_id=2DA |
| load_7da | 提前七天负荷预测 | SLD_FCST | market_run_id=7DA |
| load_rtm | 实时滚动负荷预测 | SLD_FCST | market_run_id=RTM |
| ren_actual | 风光实际出力（SP15） | SLD_REN_FCST | market_run_id=ACTUAL |
| ren_dam | 风光日前预测（SP15） | SLD_REN_FCST | market_run_id=DAM |
| ren_hasp | 风光小时前预测（SP15） | SLD_REN_FCST | market_run_id=HASP |
| ren_rtpd | 风光 15 分钟滚动（SP15） | SLD_REN_FCST | market_run_id=RTPD |
| ren_rtd | 风光 5 分钟滚动（SP15） | SLD_REN_FCST | market_run_id=RTD |
| slrs_dam | 日前发电/进口/出口调度 | ENE_SLRS | market_run_id=DAM |
| atc_dam | 可用输电容量 | TRNS_ATC | market_run_id=DAM |
| outage | 输电停运/计划检修 | TRNS_OUTAGE | 优先 DAM |
| as_req | 辅助服务需求 | AS_REQ | market_run_id=DAM, as_type=ALL, as_region=ALL |
| as_results | 辅助服务采购结果 | AS_RESULTS | 同上 |
| as_price | 辅助服务价格 | PRC_AS | 同上 |

### Today's Outlook

- `fuelsource`：发电结构、电池充放电、进口电力（Batteries 正放电、负充电）
- `demand`：实际负荷
- `netdemand`：实际净负荷

## 口径提醒

- OASIS 时间均为 GMT；合并文件中已增加 `interval_start_utc`、`interval_start_local`、
  `operating_day`、`hour_ending`。
- LMP 单位 `$/MWh`；功率单位 `MW`。
- OASIS 与 Today's Outlook 口径不同：前者是市场出清，后者是实时遥测，不要混用作标签。
- 净负荷预测 = 系统负荷预测 − 风光预测；脚本保留原始分量，未强行合并，避免口径错误。
- 区域约束没有独立公开报表，本目录不含该项。

## 网络说明

{("**本次运行未能连接 oasis.caiso.com（DNS/连接被拦截/超时），OASIS 数据可能为空。请在本机、境外服务器或代理环境重新运行。**" if oasis_blocked else ("本次运行已尝试访问 OASIS。" if oasis_attempted else "本次运行未选择 OASIS 数据集。"))}
Today's Outlook 走 `www.caiso.com` CloudFront，通常可直连；如果返回 403，说明当前网络出口被 CAISO 的 WAF 拦截，
换网络、开 VPN 或使用 `--proxy` 后重跑。Edge 和 requests 走同一个出口，通常不能绕过 WAF；
如果 Edge 能打开，说明出口已经通了，脚本也可以跑。

## 重跑

```bash
python scripts/download_caiso_data.py --start 2025-01-01 --end 2026-11-18
python scripts/download_caiso_data.py --combine-only
```
"""
    (out_root / "README.md").write_text(text, encoding="utf-8")
    log(f"写入 {out_root / 'README.md'}")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def parse_date(s: str) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date()


def select_specs(only: str | None, skip: str | None) -> list[Spec]:
    specs = SPECS
    if only:
        keys = {x.strip() for x in only.split(",") if x.strip()}
        specs = [s for s in specs if s.key in keys]
    if skip:
        keys = {x.strip() for x in skip.split(",") if x.strip()}
        specs = [s for s in specs if s.key not in keys]
    return specs


def select_outlook(only: str | None, skip: str | None) -> list[str]:
    reports = OUTLOOK_REPORTS
    if only:
        keys = {x.strip() for x in only.split(",") if x.strip()}
        reports = [r for r in reports if f"outlook_{r}" in keys]
    if skip:
        keys = {x.strip() for x in skip.split(",") if x.strip()}
        reports = [r for r in reports if f"outlook_{r}" not in keys]
    return reports


def dry_run(specs: list[Spec], reports: list[str], start: date, end: date,
            delay_oasis: float, delay_web: float) -> None:
    days = (end - start).days + 1
    print(f"时间范围：{start} 至 {end}（{days} 天）")
    print(f"OASIS 间隔：{delay_oasis}s；网页间隔：{delay_web}s\n")
    total_oasis = 0
    total_web = 0
    print(f"{'数据集':<28} {'请求数':>8} {'预计耗时':>12}")
    print("-" * 52)
    for s in specs:
        n = count_chunks(start, end, s.chunk_days)
        total_oasis += n
        est = n * delay_oasis / 60
        print(f"{s.key:<28} {n:>8} {est:>9.1f} 分钟")
    for r in reports:
        n = days
        total_web += n
        est = n * delay_web / 60
        print(f"{'outlook_' + r:<28} {n:>8} {est:>9.1f} 分钟")
    print("-" * 52)
    print(f"OASIS 合计：{total_oasis} 次，约 {total_oasis * delay_oasis / 60:.1f} 分钟")
    print(f"网页合计：{total_web} 次，约 {total_web * delay_web / 60:.1f} 分钟")
    print(f"总预计：{(total_oasis * delay_oasis + total_web * delay_web) / 60:.1f} 分钟"
          f"（不含重试和拆分）")


def main() -> int:
    ap = argparse.ArgumentParser(description="CAISO 数据批量下载器")
    ap.add_argument("--start", default=DEFAULT_START.isoformat(),
                    help="开始日期 YYYY-MM-DD（默认 2025-01-01）")
    ap.add_argument("--end", default=date.today().isoformat(),
                    help="结束日期 YYYY-MM-DD（默认今天）")
    ap.add_argument("--out", default="data_raw", help="输出目录（默认 data_raw）")
    ap.add_argument("--only", default=None,
                    help="只下载这些 key，逗号分隔，例如 lmp_dam_sp15,load_2da")
    ap.add_argument("--skip", default=None, help="跳过这些 key，逗号分隔")
    ap.add_argument("--force", action="store_true", help="覆盖已存在文件")
    ap.add_argument("--dry-run", action="store_true", help="只打印计划，不发请求")
    ap.add_argument("--no-combine", action="store_true", help="不执行合并")
    ap.add_argument("--combine-only", action="store_true", help="只执行合并")
    ap.add_argument("--delay-oasis", type=float, default=DEFAULT_DELAY_OASIS,
                    help="OASIS 请求间隔秒数（默认 5.2）")
    ap.add_argument("--delay-web", type=float, default=DEFAULT_DELAY_WEB,
                    help="网页请求间隔秒数（默认 1.0）")
    ap.add_argument("--timeout", type=int, default=90, help="单次请求超时秒数")
    ap.add_argument("--attempts", type=int, default=4, help="单次请求最大尝试次数")
    ap.add_argument("--proxy", default=None, help="HTTP/HTTPS 代理，例如 http://127.0.0.1:7890")
    ap.add_argument("--doh", action="store_true",
                    help="系统 DNS 不可用时，用 Google DoH 解析 CAISO 域名")
    args = ap.parse_args()

    start = parse_date(args.start)
    end = parse_date(args.end)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    specs = select_specs(args.only, args.skip)
    reports = select_outlook(args.only, args.skip)

    if args.dry_run:
        dry_run(specs, reports, start, end, args.delay_oasis, args.delay_web)
        return 0

    if args.combine_only:
        index = combine_oasis(out_root) + combine_outlook(out_root)
        write_index(out_root, index)
        return 0

    manifest_path = out_root / "manifest" / "download_manifest.csv"
    fail_path = out_root / "manifest" / "failures.csv"
    session = make_session(args.proxy, doh=args.doh)

    log(f"输出目录：{out_root.resolve()}")
    log(f"时间范围：{start} 至 {end}")
    oasis_blocked = False
    summary: dict[str, dict] = {}

    for spec in specs:
        if oasis_blocked:
            break
        log(f"=== {spec.key} | {spec.desc} ===")
        try:
            summary[spec.key] = run_spec(
                session, spec, start, end, out_root,
                args.delay_oasis, args.timeout, args.force,
                manifest_path, fail_path, args.attempts,
            )
        except NetworkError as e:
            append_csv(fail_path, FAIL_FIELDS, {
                "dataset": spec.key,
                "chunk_start": start.isoformat(),
                "chunk_end": end.isoformat(),
                "url": OASIS_BASE,
                "status": "network_fail",
                "error": str(e)[:1000],
                "fetched_at_utc": now_utc_iso(),
            })
            if is_dns_error(e):
                oasis_blocked = True
                log(f"OASIS DNS 不可达：{e}")
                log("跳过剩余 OASIS 数据集；Today's Outlook 仍会继续。")
                break
            else:
                log(f"{spec.key} 网络错误，已记录；继续下一个数据集。")
                continue
        except Exception as e:
            log(f"{spec.key} 异常：{type(e).__name__}: {e}")
            append_csv(fail_path, FAIL_FIELDS, {
                "dataset": spec.key,
                "chunk_start": start.isoformat(),
                "chunk_end": end.isoformat(),
                "url": OASIS_BASE,
                "status": "exception",
                "error": f"{type(e).__name__}: {e}"[:1000],
                "fetched_at_utc": now_utc_iso(),
            })

    for report in reports:
        log(f"=== outlook_{report} ===")
        try:
            summary[f"outlook_{report}"] = download_outlook(
                session, report, start, end, out_root, date.today(),
                args.delay_web, args.timeout, args.force,
                manifest_path, fail_path, args.attempts,
            )
        except Exception as e:
            log(f"outlook_{report} 异常：{type(e).__name__}: {e}")

    if not args.no_combine:
        log("开始合并 ...")
        index = combine_oasis(out_root) + combine_outlook(out_root)
        write_index(out_root, index)

    write_readme(out_root, start, end, oasis_blocked, oasis_attempted=bool(specs))

    log("\n汇总：")
    for k, v in summary.items():
        log(f"  {k}: {v}")
    if oasis_blocked:
        log("\n注意：本次未能连接 oasis.caiso.com。请在本机/境外服务器/代理环境重跑 OASIS 部分。")
    log(f"\n完成。输出目录：{out_root.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
