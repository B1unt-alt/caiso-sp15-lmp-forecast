#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 Markdown 手册渲染成排版良好的中文 PDF（reportlab + 系统字体）。

支持子集：H1–H4、段落、粗体/行内代码、无序/有序列表、引用块、
围栏代码块、管道表格、分隔线；封面、目录（自动页码）、页眉页脚。

用法：
    python tools/md_to_pdf.py docs/02_电力市场电价预测方法与实践.md \
        docs/02_电力市场电价预测方法与实践.pdf
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Flowable,
    Frame,
    HRFlowable,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Preformatted,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ---------------------------------------------------------------- 字体

FONT_DIR = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"

FONT_CANDIDATES = {
    "SimSun": [("simsun.ttc", 0), ("SimSun.ttf", 0)],
    "SimHei": [("simhei.ttf", 0), ("SimHei.ttf", 0)],
    "KaiTi": [("simkai.ttf", 0), ("SimKai.ttf", 0)],
    "YaHei": [("msyh.ttc", 0), ("msyh.ttf", 0)],
    "YaHei-Bold": [("msyhbd.ttc", 0), ("msyhbd.ttf", 0)],
}


def register_fonts() -> dict[str, str]:
    found: dict[str, str] = {}
    for name, cands in FONT_CANDIDATES.items():
        for fname, idx in cands:
            path = FONT_DIR / fname
            if not path.exists():
                continue
            try:
                pdfmetrics.registerFont(TTFont(name, str(path), subfontIndex=idx))
                found[name] = str(path)
                break
            except Exception as exc:  # pragma: no cover
                print(f"[warn] 注册字体 {name} 失败: {exc}")
    if "SimSun" not in found:
        raise SystemExit("找不到中文字体（SimSun）。请在 Windows 上运行，或修改 FONT_DIR。")
    body = "SimSun"
    bold = "SimHei" if "SimHei" in found else body
    italic = "KaiTi" if "KaiTi" in found else body
    pdfmetrics.registerFontFamily(body, normal=body, bold=bold, italic=italic, boldItalic=bold)
    if "SimHei" in found:
        pdfmetrics.registerFontFamily("SimHei", normal="SimHei", bold="SimHei",
                                      italic=italic, boldItalic="SimHei")
    return found


# ---------------------------------------------------------------- 颜色

INK = colors.HexColor("#1A1A1A")
NAVY = colors.HexColor("#1F3A5F")
ACCENT = colors.HexColor("#B03A2E")
MUTED = colors.HexColor("#5B6770")
RULE = colors.HexColor("#D5D8DC")
CODE_BG = colors.HexColor("#F6F7F9")
CODE_BORDER = colors.HexColor("#DDE1E6")
TABLE_HEAD = colors.HexColor("#E8EDF3")
TABLE_ZEBRA = colors.HexColor("#F8FAFC")
QUOTE_BAR = colors.HexColor("#B03A2E")
QUOTE_BG = colors.HexColor("#FBF7F5")


# ---------------------------------------------------------------- 样式


def make_styles() -> dict[str, ParagraphStyle]:
    base = dict(fontName="SimSun", wordWrap="CJK", textColor=INK)
    return {
        "H1": ParagraphStyle(
            "H1", fontName="SimHei", fontSize=16.5, leading=24,
            textColor=NAVY, spaceBefore=22, spaceAfter=10,
            wordWrap="CJK", keepWithNext=1,
        ),
        "H2": ParagraphStyle(
            "H2", fontName="SimHei", fontSize=12.5, leading=19,
            textColor=NAVY, spaceBefore=15, spaceAfter=6,
            wordWrap="CJK", keepWithNext=1,
        ),
        "H3": ParagraphStyle(
            "H3", fontName="SimHei", fontSize=11, leading=17,
            textColor=ACCENT, spaceBefore=11, spaceAfter=4,
            wordWrap="CJK", keepWithNext=1,
        ),
        "H4": ParagraphStyle(
            "H4", fontName="SimHei", fontSize=10.2, leading=16,
            textColor=MUTED, spaceBefore=8, spaceAfter=3,
            wordWrap="CJK", keepWithNext=1,
        ),
        "Body": ParagraphStyle(
            "Body", fontSize=10.2, leading=17.0, alignment=TA_JUSTIFY,
            firstLineIndent=0, spaceBefore=5, spaceAfter=6, **base,
        ),
        "Bullet": ParagraphStyle(
            "Bullet", fontSize=10.2, leading=16.6, leftIndent=14,
            bulletIndent=2, spaceBefore=1, spaceAfter=3.5, **base,
        ),
        "Quote": ParagraphStyle(
            "Quote", fontSize=9.8, leading=16,
            leftIndent=10, rightIndent=6, spaceBefore=1, spaceAfter=1,
            **{**base, "textColor": colors.HexColor("#3D3D3D")},
        ),
        "Code": ParagraphStyle(
            "Code", fontName="SimSun", fontSize=8.3, leading=11.6,
            textColor=colors.HexColor("#24313B"),
        ),
        "Cell": ParagraphStyle(
            "Cell", fontName="SimSun", fontSize=8.1, leading=10.8,
            wordWrap="CJK", textColor=INK,
        ),
        "CellHead": ParagraphStyle(
            "CellHead", fontName="SimHei", fontSize=8.1, leading=10.8,
            wordWrap="CJK", textColor=NAVY,
        ),
        "TOC0": ParagraphStyle(
            "TOC0", fontName="SimHei", fontSize=11, leading=19,
            leftIndent=0, spaceBefore=5, textColor=NAVY,
        ),
        "TOC1": ParagraphStyle(
            "TOC1", fontName="SimSun", fontSize=9.8, leading=15, leftIndent=18,
            textColor=colors.HexColor("#333333"),
        ),
    }


# ---------------------------------------------------------------- 行内标记

CODE_TAG = r'<font name="SimSun" color="#B03A2E">\g<1></font>'


def esc(text: str) -> str:
    # SimSun 缺少 U+2212（减号）与不换行空格，统一成安全字符
    text = text.replace("−", "-").replace(" ", " ").replace(" ", " ")
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def inline(text: str) -> str:
    """转义后应用 **粗体** 与 `行内代码`。"""
    out = esc(text)
    out = re.sub(r"`([^`]+)`", CODE_TAG, out)
    out = re.sub(r"\*\*([^*]+)\*\*", r"<b>\g<1></b>", out)
    out = re.sub(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])", r"<i>\g<1></i>", out)
    return out


def smart_join(parts: list[str]) -> str:
    out = ""
    for p in parts:
        if not out:
            out = p
            continue
        a, b = out[-1], p[0]
        ascii_pair = a.isascii() and b.isascii() and (a.isalnum() or a in ",.;:)]}") \
            and (b.isalnum() or b in "([{")
        out += (" " if ascii_pair else "") + p
    return out


# ---------------------------------------------------------------- 解析

BLOCK_START = ("#", "```", "|", ">", "---", "***")


def parse_table_rows(rows: list[str]) -> list[list[str]]:
    parsed: list[list[str]] = []
    for r in rows:
        cells = [c.strip() for c in r.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
            continue
        parsed.append(cells)
    width = max((len(r) for r in parsed), default=0)
    return [r + [""] * (width - len(r)) for r in parsed]


def parse_markdown(text: str) -> list[tuple]:
    lines = text.replace("\r\n", "\n").split("\n")
    blocks: list[tuple] = []
    i, n = 0, len(lines)
    while i < n:
        raw = lines[i]
        s = raw.strip()
        if not s:
            i += 1
            continue

        if s.startswith("```"):
            i += 1
            buf = []
            while i < n and not lines[i].strip().startswith("```"):
                buf.append(lines[i].rstrip())
                i += 1
            i += 1
            blocks.append(("code", buf))
            continue

        m = re.match(r"^(#{1,4})\s+(.*)$", s)
        if m:
            blocks.append(("h%d" % len(m.group(1)), m.group(2).strip()))
            i += 1
            continue

        if s in ("---", "***", "___"):
            blocks.append(("hr", None))
            i += 1
            continue

        if s.startswith("|"):
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append(lines[i].strip())
                i += 1
            blocks.append(("table", parse_table_rows(rows)))
            continue

        if s.startswith(">"):
            buf = []
            while i < n and lines[i].strip().startswith(">"):
                buf.append(lines[i].strip().lstrip(">").strip())
                i += 1
            blocks.append(("quote", smart_join([b for b in buf if b])))
            continue

        m = re.match(r"^(\s*)[-*+]\s+(.*)$", raw)
        if m:
            blocks.append(("li", (len(m.group(1)), m.group(2).strip())))
            i += 1
            continue

        m = re.match(r"^(\s*)(\d+)[.)]\s+(.*)$", raw)
        if m:
            blocks.append(("oli", (len(m.group(1)), m.group(2), m.group(3).strip())))
            i += 1
            continue

        # 段落：吃到空行或下一个块起始
        buf = [s]
        i += 1
        while i < n:
            t = lines[i].strip()
            if not t:
                break
            if t.startswith(BLOCK_START):
                break
            if re.match(r"^\s*([-*+])\s+", lines[i]) or re.match(r"^\s*\d+[.)]\s+", lines[i]):
                break
            buf.append(t)
            i += 1
        blocks.append(("p", smart_join(buf)))
    return blocks


# ---------------------------------------------------------------- 表格宽度


def display_width(text: str) -> int:
    w = 0
    for ch in text:
        w += 2 if ord(ch) > 0x2E80 else 1
    return w


def table_col_widths(rows: list[list[str]], avail: float) -> list[float]:
    if not rows:
        return [avail]
    ncol = len(rows[0])
    weights = []
    for c in range(ncol):
        mx = max((display_width(r[c]) for r in rows), default=4)
        weights.append(min(max(mx, 4), 46) ** 0.85)
    total = sum(weights) or 1.0
    widths = [avail * w / total for w in weights]

    # 太窄的列抬到下限，差额从其余列按比例扣
    min_w = min(1.6 * cm, avail / max(ncol, 1))
    for _ in range(3):
        narrow = [i for i, w in enumerate(widths) if w < min_w]
        if not narrow:
            break
        take = sum(min_w - widths[i] for i in narrow)
        for i in narrow:
            widths[i] = min_w
        flexible = [i for i, w in enumerate(widths) if w > min_w]
        pool = sum(widths[i] - min_w for i in flexible)
        if pool <= 0:
            break
        for i in flexible:
            widths[i] -= take * (widths[i] - min_w) / pool
    scale = avail / sum(widths)
    return [w * scale for w in widths]


# ---------------------------------------------------------------- 代码块


class CodeBlock(Flowable):
    """带浅灰背景与细边框的代码块；支持跨页拆分。"""

    def __init__(self, lines: list[str], width: float):
        super().__init__()
        # 代码块直接用 canvas 画字，不经过 inline()/esc()，这里单独做字符替换
        self.lines = [ln.replace("−", "-").replace(" ", " ")
                      for ln in (lines or [""])]
        self.width = width
        self.pad = 7
        self.font_size = 8.3
        self.leading = 11.6
        self.height = len(self.lines) * self.leading + 2 * self.pad

    def wrap(self, availWidth, availHeight):
        self.width = min(self.width, availWidth)
        return self.width, self.height

    def draw(self):
        h = self.height
        canvas = self.canv
        canvas.saveState()
        canvas.setFillColor(CODE_BG)
        canvas.setStrokeColor(CODE_BORDER)
        canvas.setLineWidth(0.4)
        canvas.roundRect(0, 0, self.width, h, 3, stroke=1, fill=1)
        canvas.setFillColor(colors.HexColor("#24313B"))
        y = h - self.pad - self.font_size
        for ln in self.lines:
            ascii_only = all(ord(ch) < 128 for ch in ln)
            canvas.setFont("Courier" if ascii_only else "SimSun", self.font_size)
            canvas.drawString(self.pad, y, ln)
            y -= self.leading
        canvas.restoreState()

    def split(self, availWidth, availHeight):
        if self.height <= availHeight or availHeight < 3 * self.leading:
            return []
        count = int((availHeight - 2 * self.pad) // self.leading)
        if count < 2:
            return []
        first = CodeBlock(self.lines[:count], availWidth)
        rest = CodeBlock(self.lines[count:], availWidth)
        return [first, rest]


# ---------------------------------------------------------------- 文档类


class HandbookDoc(BaseDocTemplate):
    def __init__(self, filename: str, *, title: str, subtitle: str, author: str, **kw):
        self.doc_title = title
        self.doc_subtitle = subtitle
        self.doc_author = author
        self.cover_meta: list[tuple[str, str]] = []
        super().__init__(
            filename, pagesize=A4,
            leftMargin=2.15 * cm, rightMargin=2.15 * cm,
            topMargin=2.0 * cm, bottomMargin=1.85 * cm,
            title=title, author=author, subject=subtitle,
            **kw,
        )
        frame = Frame(
            self.leftMargin, self.bottomMargin,
            self.width, self.height, id="body",
            leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0,
        )
        self.addPageTemplates([
            PageTemplate(id="cover", frames=[frame], onPage=self._draw_cover),
            PageTemplate(id="body", frames=[frame], onPage=self._draw_body_page),
        ])

    # -- 目录条目 --
    def beforeDocument(self):
        self._toc_n = 0

    def afterFlowable(self, flowable):
        if not isinstance(flowable, Paragraph):
            return
        name = flowable.style.name
        # 文档标题（H1）不进目录；章（H2）作为一级条目
        if name != "H2":
            return
        level = 0
        text = flowable.getPlainText()
        key = f"toc-{self._toc_n}"
        self._toc_n = getattr(self, "_toc_n", 0) + 1
        self.canv.bookmarkPage(key)
        self.canv.addOutlineEntry(text, key, level=level, closed=False)
        self.notify("TOCEntry", (level, text, self.page, key))

    # -- 封面 --
    def _draw_cover(self, canvas, doc):
        W, H = A4
        canvas.saveState()
        canvas.setFillColor(colors.white)
        canvas.rect(0, 0, W, H, stroke=0, fill=1)

        band = 3.1 * cm
        canvas.setFillColor(NAVY)
        canvas.rect(0, H - band, W, band, stroke=0, fill=1)
        canvas.setFillColor(colors.HexColor("#8FA6C0"))
        canvas.setFont("SimHei", 9.2)
        canvas.drawString(2.15 * cm, H - 1.35 * cm, "电 力 市 场   ·   电 价 预 测   ·   方 法 手 册")
        canvas.setFillColor(colors.HexColor("#C9D6E5"))
        canvas.setFont("SimSun", 8.6)
        canvas.drawRightString(W - 2.15 * cm, H - 1.35 * cm, "CAISO SP15 · Day-Ahead LMP")

        y = H - band - 3.4 * cm
        canvas.setFillColor(NAVY)
        canvas.setFont("SimHei", 29)
        canvas.drawString(2.15 * cm, y, "电力市场电价预测")
        y -= 1.55 * cm
        canvas.setFillColor(ACCENT)
        canvas.setFont("SimHei", 17.5)
        canvas.drawString(2.15 * cm, y, "从特征到交付的方法与实践")

        y -= 1.05 * cm
        canvas.setStrokeColor(ACCENT)
        canvas.setLineWidth(2.2)
        canvas.line(2.15 * cm, y, 6.6 * cm, y)

        y -= 1.15 * cm
        canvas.setFillColor(MUTED)
        canvas.setFont("SimSun", 11)
        canvas.drawString(2.15 * cm, y, self.doc_subtitle)

        y -= 2.3 * cm
        canvas.setFillColor(INK)
        canvas.setFont("SimSun", 9.6)
        intro = [
            "问题定义 · 数据 as-of · 特征工程 · 模型与集成 · 残差校准",
            "回测评估 · 生产运维 · 人工调整 · 赛后复盘",
        ]
        for line in intro:
            canvas.drawString(2.15 * cm, y, line)
            y -= 0.62 * cm

        # 下部信息块
        yb = 5.15 * cm
        canvas.setFillColor(colors.HexColor("#F4F6F9"))
        canvas.roundRect(2.15 * cm, yb - 3 * 0.72 * cm - 0.45 * cm,
                         W - 4.3 * cm, 3.06 * cm, 4, stroke=0, fill=1)
        yy = yb
        for label, value in self.cover_meta:
            canvas.setFillColor(MUTED)
            canvas.setFont("SimHei", 8.6)
            canvas.drawString(2.55 * cm, yy, label)
            canvas.setFillColor(INK)
            canvas.setFont("SimSun", 9.6)
            canvas.drawString(5.1 * cm, yy, value)
            yy -= 0.72 * cm

        canvas.setFillColor(colors.HexColor("#9AA5B1"))
        canvas.setFont("SimSun", 8.2)
        canvas.drawString(2.15 * cm, 1.9 * cm,
                          "配套代码、数据与实验记录见本仓库；项目全流程复盘见 docs/01_全流程复盘.md")
        canvas.restoreState()

    # -- 正文页 --
    def _draw_body_page(self, canvas, doc):
        W, H = A4
        canvas.saveState()
        canvas.setStrokeColor(RULE)
        canvas.setLineWidth(0.5)
        canvas.line(2.15 * cm, H - 1.35 * cm, W - 2.15 * cm, H - 1.35 * cm)
        canvas.setFillColor(MUTED)
        canvas.setFont("SimSun", 8.2)
        canvas.drawString(2.15 * cm, H - 1.28 * cm, self.doc_title)
        canvas.drawRightString(W - 2.15 * cm, H - 1.28 * cm, self.doc_subtitle)
        canvas.line(2.15 * cm, 1.35 * cm, W - 2.15 * cm, 1.35 * cm)
        canvas.setFont("SimSun", 9)
        canvas.setFillColor(MUTED)
        canvas.drawCentredString(W / 2, 0.95 * cm, f"— {doc.page} —")
        canvas.restoreState()


# ---------------------------------------------------------------- 组装


def build_story(blocks: list[tuple], styles: dict, avail: float) -> list:
    story: list = []
    h1_count = 0
    bullet_stack: list[int] = []

    for kind, payload in blocks:
        if kind == "h1":
            h1_count += 1
            if h1_count == 1:
                # 首个 H1 即文档标题，已在封面呈现
                continue
            story.append(HRFlowable(width="100%", thickness=1.1, color=NAVY,
                                    spaceBefore=4, spaceAfter=2))
            story.append(Paragraph(inline(payload), styles["H1"]))
            bullet_stack.clear()
        elif kind == "h2":
            story.append(Paragraph(inline(payload), styles["H2"]))
            bullet_stack.clear()
        elif kind == "h3":
            story.append(Paragraph(inline(payload), styles["H3"]))
        elif kind == "h4":
            story.append(Paragraph(inline(payload), styles["H4"]))
        elif kind == "p":
            story.append(Paragraph(inline(payload), styles["Body"]))
        elif kind == "li":
            indent, text = payload
            level = min(indent // 2, 3)
            style = ParagraphStyle(
                f"B{level}", parent=styles["Bullet"],
                leftIndent=14 + level * 12, bulletIndent=2 + level * 12,
            )
            if text.startswith("[ ] "):
                text, mark = text[4:], "□"
            elif text.lower().startswith("[x] "):
                text, mark = text[4:], "■"
            else:
                mark = "•" if level == 0 else ("–" if level == 1 else "·")
            story.append(Paragraph(inline(text), style, bulletText=mark))
        elif kind == "oli":
            indent, num, text = payload
            level = min(indent // 2, 3)
            style = ParagraphStyle(
                f"O{level}", parent=styles["Bullet"],
                leftIndent=16 + level * 12, bulletIndent=2 + level * 12,
            )
            story.append(Paragraph(inline(text), style, bulletText=f"{num}."))
        elif kind == "quote":
            inner = Paragraph(inline(payload), styles["Quote"])
            box = Table([[inner]], colWidths=[avail])
            box.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), QUOTE_BG),
                ("LINEBEFORE", (0, 0), (0, -1), 2.6, QUOTE_BAR),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]))
            story.append(Spacer(1, 3))
            story.append(box)
            story.append(Spacer(1, 5))
        elif kind == "code":
            lines: list[str] = []
            for ln in payload:
                if display_width(ln) > 92:
                    # 按显示宽度硬折行
                    cur, w = "", 0
                    for ch in ln:
                        cw = 2 if ord(ch) > 0x2E80 else 1
                        if w + cw > 92:
                            lines.append(cur)
                            cur, w = "    " + ch, 4 + cw
                        else:
                            cur += ch
                            w += cw
                    lines.append(cur)
                else:
                    lines.append(ln)
            story.append(Spacer(1, 4))
            story.append(CodeBlock(lines, avail))
            story.append(Spacer(1, 8))
        elif kind == "table":
            rows = payload
            if not rows:
                continue
            widths = table_col_widths(rows, avail)
            data = []
            for r_i, row in enumerate(rows):
                style = styles["CellHead"] if r_i == 0 else styles["Cell"]
                data.append([Paragraph(inline(c), style) for c in row])
            tbl = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
            cmds = [
                ("BACKGROUND", (0, 0), (-1, 0), TABLE_HEAD),
                ("LINEBELOW", (0, 0), (-1, 0), 0.8, NAVY),
                ("LINEBELOW", (0, -1), (-1, -1), 0.6, RULE),
                ("INNERGRID", (0, 1), (-1, -1), 0.25, colors.HexColor("#E3E7EC")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
                ("TOPPADDING", (0, 0), (-1, -1), 3.6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.6),
            ]
            for r_i in range(2, len(rows), 2):
                cmds.append(("BACKGROUND", (0, r_i), (-1, r_i), TABLE_ZEBRA))
            tbl.setStyle(TableStyle(cmds))
            story.append(Spacer(1, 3))
            story.append(tbl)
            story.append(Spacer(1, 8))
        elif kind == "hr":
            story.append(HRFlowable(width="100%", thickness=0.8, color=RULE,
                                    spaceBefore=8, spaceAfter=8))
    return story


def main() -> int:
    ap = argparse.ArgumentParser(description="Markdown → 中文 PDF")
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--title", default=None)
    ap.add_argument("--subtitle", default="CAISO SP15 日前电价案例（2026）")
    ap.add_argument("--author", default="SOTA研究中心队")
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    text = src.read_text(encoding="utf-8")

    # 标题：取首个 H1
    m = re.search(r"^#\s+(.+)$", text, flags=re.M)
    title = args.title or (m.group(1).strip() if m else src.stem)

    register_fonts()
    styles = make_styles()

    blocks = parse_markdown(text)

    doc = HandbookDoc(str(dst), title=title, subtitle=args.subtitle, author=args.author)
    doc.cover_meta = [
        ("文  档", "方法手册（配套 PDF）"),
        ("案  例", "CAISO SP15 日前 LMP · 2026-11-23 ~ 12-06"),
        ("版  本", "v1.0"),
        ("编  写", args.author),
    ]

    avail = doc.width
    content = build_story(blocks, styles, avail)

    toc = TableOfContents()
    toc.levelStyles = [styles["TOC0"], styles["TOC1"]]
    toc.dotsMinLevel = 0

    toc_title = Paragraph("目　录", ParagraphStyle(
        "TOCTitle", fontName="SimHei", fontSize=18, leading=26,
        textColor=NAVY, spaceAfter=16,
    ))

    # 第 1 页用封面模板，之后切到正文模板
    story = [NextPageTemplate("body"), PageBreak(), toc_title, toc, PageBreak()] + content

    doc.multiBuild(story)

    print(f"written: {dst}  ({dst.stat().st_size/1024:.1f} KB)")
    print(f"title  : {title}")
    print(f"blocks : {len(blocks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
