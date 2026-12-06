# -*- coding: utf-8 -*-
"""
生成《线上组数据调研报告》PDF。
数据来源：CAISO 官方公开文档与接口；本地赛事手册与数据清单图片。
"""

import os
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, KeepTogether, HRFlowable, Preformatted
)
from reportlab.pdfgen import canvas


# ---------------------------------------------------------------- fonts
pdfmetrics.registerFont(TTFont('SimSun', 'C:/Windows/Fonts/simsun.ttc', subfontIndex=0))
pdfmetrics.registerFont(TTFont('SimHei', 'C:/Windows/Fonts/simhei.ttf'))
pdfmetrics.registerFont(TTFont('MSYH', 'C:/Windows/Fonts/msyh.ttc', subfontIndex=0))


# ---------------------------------------------------------------- palette
PRIMARY = colors.HexColor('#1F3864')
ACCENT = colors.HexColor('#2E75B6')
INK = colors.HexColor('#262626')
GRAY = colors.HexColor('#666666')
LIGHT_GRAY = colors.HexColor('#F2F2F2')
GRID = colors.HexColor('#BFBFBF')
ROW_ALT = colors.HexColor('#F7F9FC')
LIGHT_BLUE = colors.HexColor('#EAF1FB')
LIGHT_BLUE_BORDER = colors.HexColor('#BDD7EE')
CODE_BG = colors.HexColor('#F5F7FA')

OK_BG = colors.HexColor('#E2EFDA')
OK_TXT = colors.HexColor('#375623')
WARN_BG = colors.HexColor('#FFF2CC')
WARN_TXT = colors.HexColor('#7F6000')
NO_BG = colors.HexColor('#F2F2F2')
NO_TXT = colors.HexColor('#808080')
TAG_BG = colors.HexColor('#DDEBF7')
TAG_TXT = colors.HexColor('#1F4E79')


# ---------------------------------------------------------------- styles
title = ParagraphStyle(
    'title', fontName='SimHei', fontSize=24, leading=32,
    textColor=PRIMARY, alignment=TA_LEFT, spaceAfter=6
)
subtitle = ParagraphStyle(
    'subtitle', fontName='SimHei', fontSize=12, leading=19,
    textColor=ACCENT, alignment=TA_LEFT, spaceAfter=3
)
subtitle2 = ParagraphStyle(
    'subtitle2', fontName='SimSun', fontSize=10.5, leading=17,
    textColor=GRAY, alignment=TA_LEFT, spaceAfter=10
)
h1 = ParagraphStyle(
    'h1', fontName='SimHei', fontSize=14.5, leading=21,
    textColor=PRIMARY, spaceBefore=14, spaceAfter=7
)
h2 = ParagraphStyle(
    'h2', fontName='SimHei', fontSize=10.8, leading=16,
    textColor=ACCENT, spaceBefore=8, spaceAfter=4
)
body = ParagraphStyle(
    'body', fontName='SimSun', fontSize=9.4, leading=15.2,
    textColor=INK, alignment=TA_LEFT, wordWrap='CJK', spaceAfter=4
)
body_small = ParagraphStyle(
    'body_small', parent=body, fontSize=8.4, leading=13.2
)
note = ParagraphStyle(
    'note', fontName='SimSun', fontSize=7.9, leading=12.2,
    textColor=GRAY, wordWrap='CJK', spaceAfter=3
)
cell = ParagraphStyle(
    'cell', fontName='SimSun', fontSize=7.3, leading=10.2,
    textColor=INK, wordWrap='CJK'
)
cell_small = ParagraphStyle(
    'cell_small', parent=cell, fontSize=6.9, leading=9.6
)
th = ParagraphStyle(
    'th', fontName='SimHei', fontSize=7.5, leading=10.4,
    textColor=colors.white, alignment=TA_CENTER, wordWrap='CJK'
)
meta_k = ParagraphStyle(
    'meta_k', fontName='SimHei', fontSize=8.2, leading=12,
    textColor=PRIMARY
)
meta_v = ParagraphStyle(
    'meta_v', fontName='SimSun', fontSize=8.2, leading=12,
    textColor=INK, wordWrap='CJK'
)
code_style = ParagraphStyle(
    'code', fontName='Courier', fontSize=6.8, leading=9.7,
    textColor=INK, backColor=CODE_BG, borderPadding=6,
    borderWidth=0.4, borderColor=GRID
)


# ---------------------------------------------------------------- helpers
def P(text, style=body):
    return Paragraph(text, style)


def status_colors(text):
    if '不可用' in text:
        return NO_BG, NO_TXT
    if '有条件' in text or '部分' in text or '除外' in text:
        return WARN_BG, WARN_TXT
    if '标签' in text:
        return TAG_BG, TAG_TXT
    if '可用' in text or '可获取' in text:
        return OK_BG, OK_TXT
    return None, None


def styled_table(data, widths, status_cols=None, header=True, font_size=7.3):
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    cmds = [
        ('GRID', (0, 0), (-1, -1), 0.4, GRID),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('LEFTPADDING', (0, 0), (-1, -1), 3.2),
        ('RIGHTPADDING', (0, 0), (-1, -1), 3.2),
        ('TOPPADDING', (0, 0), (-1, -1), 3.4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3.4),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, ROW_ALT]),
    ]
    if header:
        cmds += [
            ('BACKGROUND', (0, 0), (-1, 0), PRIMARY),
            ('LINEBELOW', (0, 0), (-1, 0), 0.8, ACCENT),
        ]
    if status_cols:
        for c in status_cols:
            cmds += [
                ('FONTNAME', (c, 1), (c, -1), 'SimHei'),
                ('FONTSIZE', (c, 1), (c, -1), font_size),
                ('ALIGN', (c, 1), (c, -1), 'CENTER'),
            ]
        for r in range(1, len(data)):
            for c in status_cols:
                val = data[r][c]
                if isinstance(val, str):
                    bg, fg = status_colors(val)
                    if bg:
                        cmds.append(('BACKGROUND', (c, r), (c, r), bg))
                    if fg:
                        cmds.append(('TEXTCOLOR', (c, r), (c, r), fg))
    t.setStyle(TableStyle(cmds))
    return t


def section_rule():
    return HRFlowable(width='100%', thickness=0.7, color=LIGHT_BLUE_BORDER,
                      spaceBefore=2, spaceAfter=8)


# ---------------------------------------------------------------- page furniture
def on_page(cnv, doc):
    cnv.saveState()
    # top accent bar
    cnv.setFillColor(PRIMARY)
    cnv.rect(0, A4[1] - 0.32 * cm, A4[0], 0.32 * cm, fill=1, stroke=0)
    # header text (not on cover)
    if doc.page > 1:
        cnv.setFont('SimSun', 7.4)
        cnv.setFillColor(GRAY)
        cnv.drawString(1.6 * cm, A4[1] - 1.02 * cm,
                       '全国“AI+电力市场”应用大赛 · 线上组电价预测赛道')
        cnv.drawRightString(A4[0] - 1.6 * cm, A4[1] - 1.02 * cm, '数据调研报告')
    # footer rule
    cnv.setStrokeColor(GRID)
    cnv.setLineWidth(0.4)
    cnv.line(1.6 * cm, 1.36 * cm, A4[0] - 1.6 * cm, 1.36 * cm)
    cnv.setFont('SimSun', 7.2)
    cnv.setFillColor(GRAY)
    cnv.drawString(1.6 * cm, 1.02 * cm,
                   '资料来源：CAISO 官方公开文档与接口；编制日期：2026-11-18')
    cnv.restoreState()


class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        canvas.Canvas.__init__(self, *args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        n = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_number(n)
            canvas.Canvas.showPage(self)
        canvas.Canvas.save(self)

    def draw_page_number(self, page_count):
        self.setFont('SimSun', 7.2)
        self.setFillColor(GRAY)
        self.drawRightString(A4[0] - 1.6 * cm, 1.02 * cm,
                             f'第 {self._pageNumber} 页 / 共 {page_count} 页')


# ---------------------------------------------------------------- content
story = []

# ============================== COVER ==============================
story.append(Spacer(1, 1.6 * cm))
story.append(P('数据调研报告', title))
story.append(P('全国“AI+电力市场”应用大赛 · 线上组电价预测赛道', subtitle))
story.append(P('CAISO 公开数据的可获取性、获取途径与任务阶段适用性评估', subtitle2))
story.append(HRFlowable(width='100%', thickness=2.0, color=ACCENT,
                        spaceBefore=2, spaceAfter=12))

meta_rows = [
    [P('文档版本', meta_k), P('v1.0', meta_v)],
    [P('编制日期', meta_k), P('2026-11-18', meta_v)],
    [P('适用赛题', meta_k), P('线上组 · 电价预测赛道；预测标的为 CAISO SP15 交易枢纽日前节点电价（TH_SP15_GEN-APND），每小时一个价格', meta_v)],
    [P('调研对象', meta_k), P('《需要获取的其他官方数据.png》所列六类 CAISO 公开数据：系统负荷、风电光伏、净负荷、发电结构与储能、输电系统、辅助服务', meta_v)],
    [P('数据基准', meta_k), P('CAISO SP15 日前市场（DAM），节点代码 TH_SP15_GEN-APND，运行日 D 的 24 个时段', meta_v)],
    [P('调研方法', meta_k), P('赛事手册解读 + CAISO 官方接口/文档调研 + 发布时间与任务阶段对照', meta_v)],
]
meta = Table(meta_rows, colWidths=[3.0 * cm, 14.8 * cm])
meta.setStyle(TableStyle([
    ('BACKGROUND', (0, 0), (0, -1), LIGHT_BLUE),
    ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
    ('GRID', (0, 0), (-1, -1), 0.35, LIGHT_BLUE_BORDER),
    ('LEFTPADDING', (0, 0), (-1, -1), 6),
    ('RIGHTPADDING', (0, 0), (-1, -1), 6),
    ('TOPPADDING', (0, 0), (-1, -1), 5),
    ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
]))
story.append(meta)
story.append(Spacer(1, 0.55 * cm))

summary_text = (
    '<font name="SimHei" color="#1F3864" size="10.5">调研结论</font><br/><br/>'
    '• 六类数据均可从 CAISO 官方公开渠道获取，没有“拿不到”的类别。<br/>'
    '• 真正的限制不是“有没有”，而是“什么时候能拿到”：预测类可进 D 日模型，实况类只能做滞后特征或赛后分析。<br/>'
    '• 三项发布时间需赛前实测：SLD_FCST 的 DAM 负荷预测、AS_REQ、TRNS_ATC；晚于加州 D-1 10:00 即不可用。<br/>'
    '• 一个缺口：区域约束没有独立公开报表，只能用 AS 区域、ATC、计划停运近似，不应虚构字段。<br/>'
    '• 推荐优先级：P0 电价 + 2DA/7DA 负荷预测 + SP15 风光 DAM 预测；P1 计划停运、AS 需求、ATC；P2 实况类滞后特征。'
)
summary = Table([[P(summary_text, body)]], colWidths=[17.8 * cm])
summary.setStyle(TableStyle([
    ('BACKGROUND', (0, 0), (-1, -1), LIGHT_BLUE),
    ('BOX', (0, 0), (-1, -1), 0.5, LIGHT_BLUE_BORDER),
    ('LINEBEFORE', (0, 0), (0, -1), 3.0, ACCENT),
    ('LEFTPADDING', (0, 0), (-1, -1), 11),
    ('RIGHTPADDING', (0, 0), (-1, -1), 11),
    ('TOPPADDING', (0, 0), (-1, -1), 9),
    ('BOTTOMPADDING', (0, 0), (-1, -1), 9),
]))
story.append(summary)
story.append(Spacer(1, 0.45 * cm))
story.append(P('阅读说明：本报告只回答三个问题——能不能拿、怎么拿、在任务哪个阶段能用。'
               '“能获取”不等于“能用于 D 日预测”，后者详见第 4 节。', note))
story.append(PageBreak())

# ============================== 1 ==============================
story.append(P('1. 调研背景与范围', h1))
story.append(section_rule())
story.append(P(
    '线上组电价预测赛道要求参赛者预测 CAISO（加州独立系统运营商）SP15 交易枢纽的'
    '日前市场节点电价，节点代码为 TH_SP15_GEN-APND，时间粒度为每小时，评分指标为日 RMSE。'
    '手册明确：比赛平台使用 CAISO 公开市场价格核验预测结果，参赛者需自行通过 CAISO 官方公开渠道'
    '获取数据，并遵守其适用使用条款及接口访问限制。', body))
story.append(P(
    '本报告以 2026-11-18 为基准日。线上组赛程为北京时间 2026-11-23 至 12-06，'
    '对应的加州运行日为 2026-11-23 至 12-06；提交截止为北京 D 日 02:00，'
    '即加州 D-1 日 10:00。', body))

story.append(P('1.1 调研对象', h2))
story.append(P(
    '调研对象为《需要获取的其他官方数据.png》列出的六类 CAISO 公开数据：', body))
for item in [
    '系统负荷：实际需求、日前负荷预测、提前两天和七天负荷预测、实时滚动预测；',
    '风电、光伏：实际出力、日前预测、小时前预测、15 分钟和 5 分钟滚动预测；',
    '净负荷：系统负荷减去风电、光伏出力，含实际值与预测趋势；',
    '发电结构与储能：各能源类型出力、电池充放电功率、进口电力；',
    '输电系统：输电检修、停运、输电容量和可用输电容量；',
    '辅助服务：辅助服务需求、区域约束、采购及市场结果。',
]:
    story.append(P('• ' + item, body_small))
story.append(Spacer(1, 0.15 * cm))

story.append(P('1.2 调研问题', h2))
story.append(P(
    '（1）这些数据能否从 CAISO 官方公开渠道获取？（2）通过什么报表、接口和参数获取？'
    '（3）在赛前建模、赛前回测、赛中 D 日推理、赛后复盘四个阶段中，各阶段能否使用？', body))

story.append(P('1.3 四个任务阶段的定义', h2))
stage_rows = [
    [P('阶段', th), P('时间', th), P('数据使用规则', th)],
    [P('<font name="SimHei">赛前建模/训练</font>', cell), P('开赛前', cell),
     P('历史实际值可作为标签或滞后特征；历史预测按发布时间使用，不能用事后修订版。', cell)],
    [P('<font name="SimHei">赛前回测</font>', cell), P('开赛前', cell),
     P('严格按加州 D-1 10:00 截止回放，只允许使用当时已经发布的数据。', cell)],
    [P('<font name="SimHei">赛中 D 日推理</font>', cell), P('北京 D 02:00 前', cell),
     P('只使用截止前已发布的预测、计划和日历信息；不得使用任何 D 日实况。', cell)],
    [P('<font name="SimHei">赛后复盘</font>', cell), P('每日/赛后', cell),
     P('可以使用全部数据，包括 D 日实际值，用于误差分析、答辩和 D+1 训练更新。', cell)],
]
story.append(styled_table(stage_rows, [3.0 * cm, 3.0 * cm, 11.8 * cm], header=True))
story.append(Spacer(1, 0.25 * cm))

# ============================== 2 ==============================
story.append(P('2. 调研结论摘要', h1))
story.append(section_rule())
for txt in [
    '<font name="SimHei" color="#1F3864">六类数据全部可获取。</font>'
    '系统负荷、风光、净负荷、发电结构与储能、输电、辅助服务均有 CAISO 官方公开入口；'
    '没有“必须付费”或“必须申请特殊权限”的硬性缺口。输电长期停运报告需要有效用户证书，'
    '但短期报告已覆盖未来 7 天，足够赛程使用。',
    '<font name="SimHei" color="#1F3864">限制在“可用时点”，不在“有无”。</font>'
    '预测类数据（2DA/7DA 负荷预测、SP15 风光 DAM 预测）可以进 D 日模型；'
    '计划类数据（检修停运、ATC、AS 需求）提前发布即可用，但需实测发布时间；'
    '实况类数据（实际负荷、实际风光、燃料结构、电池、进口、AS 价格）只能做滞后特征或赛后分析。',
    '<font name="SimHei" color="#1F3864">三项需要赛前实测发布时间。</font>'
    'SLD_FCST 的 DAM 负荷预测、AS_REQ、TRNS_ATC 的发布时点没有足够明确的官方时钟时间；'
    '若晚于加州 D-1 10:00，一律不纳入 D 日特征。建议赛前连续 3–5 天记录实际发布时间。',
    '<font name="SimHei" color="#1F3864">一个公开数据缺口：区域约束。</font>'
    'CAISO 没有把“区域约束”作为独立序列发布。可用 AS_REQ 的 as_region、TRNS_ATC 和计划停运'
    '做近似，但不要把它当成完整约束数据。',
    '<font name="SimHei" color="#1F3864">推荐数据优先级。</font>'
    'P0：SP15 日前电价、SLD_FCST 2DA/7DA、SLD_REN_FCST DAM（SP15）；'
    'P1：计划停运、AS_REQ、TRNS_ATC、NP15/ZP26 风光预测；'
    'P2：实况类滞后特征（燃料结构、电池、进口、DA-RT 价差）。',
]:
    story.append(P('• ' + txt, body))
story.append(Spacer(1, 0.15 * cm))

# ============================== 3 ==============================
story.append(PageBreak())
story.append(P('3. 数据可获取性与获取途径', h1))
story.append(section_rule())
story.append(P(
    '表 1 按 PNG 的六类数据逐项列出：可否获取、官方获取途径、关键参数与粒度。'
    '“可否获取”只表示能否从 CAISO 官方公开渠道拿到，不代表能否用于 D 日预测；'
    '后者见表 2。', body))
story.append(Spacer(1, 0.15 * cm))

t1_header = [P('数据类别与具体内容', th), P('可否获取', th),
             P('官方获取途径', th), P('关键参数 / 方法与粒度', th)]

t1_rows = [
    [P('<font name="SimHei" color="#1F3864">系统负荷</font><br/>'
       '实际需求；日前负荷预测；提前两天/七天负荷预测；实时滚动预测', cell),
     '可获取',
     P('CAISO OASIS：<font name="SimHei">SLD_FCST</font><br/>'
       'Today\'s Outlook：<font name="SimHei">demand.csv</font>', cell),
     P('<font name="SimHei">参数：</font>market_run_id = ACTUAL / DAM / 2DA / 7DA / RTM<br/>'
       '<font name="SimHei">粒度：</font>OASIS 每小时；Today\'s Outlook 5 分钟<br/>'
       '<font name="SimHei">时点：</font>2DA 于 D-2 18:00 前发布；实际值 D 日后发布', cell)],
    [P('<font name="SimHei" color="#1F3864">风电、光伏</font><br/>'
       '实际出力；日前预测；小时前预测；15 分钟/5 分钟滚动预测', cell),
     '可获取',
     P('OASIS：<font name="SimHei">SLD_REN_FCST</font><br/>'
       'Today\'s Outlook：<font name="SimHei">fuelsource.csv</font>', cell),
     P('<font name="SimHei">参数：</font>market_run_id = ACTUAL / DAM / HASP / RTPD / RTD；'
       'trading_hub = SP15<br/>'
       '<font name="SimHei">粒度：</font>DAM/HASP 每小时；RTPD/RTD 15/5 分钟；'
       '按 NP15/SP15/ZP26 聚合<br/>'
       '<font name="SimHei">时点：</font>DAM 约 D-1 07:00 发布（建议实测）', cell)],
    [P('<font name="SimHei" color="#1F3864">净负荷</font><br/>'
       '系统负荷减风光出力；实际值与预测趋势', cell),
     '可获取',
     P('由 SLD_FCST 与 SLD_REN_FCST 派生<br/>'
       'Today\'s Outlook：<font name="SimHei">netdemand.csv</font>', cell),
     P('<font name="SimHei">方法：</font>系统负荷 减 风光出力；注意系统级与 hub 级口径差异<br/>'
       '<font name="SimHei">粒度：</font>每小时或 5 分钟<br/>'
       '<font name="SimHei">时点：</font>取决于所用分量', cell)],
    [P('<font name="SimHei" color="#1F3864">发电结构与储能</font><br/>'
       '各能源类型出力；电池充放电功率；进口电力', cell),
     '可获取',
     P('Today\'s Outlook：<font name="SimHei">fuelsource.csv</font>（当前/历史日）<br/>'
       'OASIS：<font name="SimHei">ENE_SLRS</font>（日前调度）', cell),
     P('<font name="SimHei">字段：</font>Solar、Wind、…、Batteries、Imports；'
       'Batteries 正放电、负充电<br/>'
       '<font name="SimHei">参数：</font>ENE_SLRS market_run_id = DAM<br/>'
       '<font name="SimHei">粒度：</font>5 分钟遥测；日前调度每小时', cell)],
    [P('<font name="SimHei" color="#1F3864">输电系统</font><br/>'
       '输电检修、停运、输电容量、可用输电容量', cell),
     '部分可获取',
     P('CAISO Outages / OMS：短期报告（未来 7 天，逐小时）<br/>'
       '长期报告（未来 1000 天，需证书）<br/>'
       'OASIS：<font name="SimHei">TRNS_OUTAGE</font>、<font name="SimHei">TRNS_ATC</font>', cell),
     P('<font name="SimHei">条件：</font>短期报告公开；长期报告需有效用户证书<br/>'
       '<font name="SimHei">参数：</font>TRNS_ATC market_run_id = DAM<br/>'
       '<font name="SimHei">粒度：</font>按线路/通道、每小时', cell)],
    [P('<font name="SimHei" color="#1F3864">辅助服务</font><br/>'
       '辅助服务需求；区域约束；采购及市场结果', cell),
     '部分可获取',
     P('OASIS：<font name="SimHei">AS_REQ</font>、<font name="SimHei">AS_RESULTS</font>、'
       '<font name="SimHei">PRC_AS</font>', cell),
     P('<font name="SimHei">参数：</font>market_run_id = DAM；as_type = ALL；as_region = ALL<br/>'
       '<font name="SimHei">缺口：</font>区域约束无独立公开报表，只能用 as_region、ATC、停运近似<br/>'
       '<font name="SimHei">粒度：</font>按 AS 类型/区域/小时', cell)],
]
t1 = styled_table([t1_header] + t1_rows, [5.2 * cm, 2.2 * cm, 5.1 * cm, 5.3 * cm],
                  status_cols=[1])
story.append(t1)
story.append(Spacer(1, 0.2 * cm))
story.append(P(
    '注：OASIS 时间均为 GMT，使用前需转换为 America/Los_Angeles；OASIS 在线保留约 39 个月，'
    '请求间隔约 5 秒，单次时间跨度有上限。trading_hub 参数名以接口规范为准；若返回参数错误，'
    '去掉该参数拉全量后按列筛选。', note))
story.append(P('3.1 表 1 解读', h2))
for txt in [
    '系统负荷与风光数据都区分“预测/实际”和“不同提前期”，同一类别下有多个子序列，'
    '不能只拉一个序列就当完整数据。',
    '发电结构、储能和进口电力主要来自 Today\'s Outlook 的 5 分钟遥测；OASIS 的 ENE_SLRS '
    '是日前调度口径，两者不能混用。',
    '输电和辅助服务不是“全有或全无”：短期停运公开、长期报告需证书；AS 需求/结果/价格可拉，'
    '区域约束只能近似。',
]:
    story.append(P('• ' + txt, body))

# ============================== 4 ==============================
story.append(PageBreak())
story.append(P('4. 数据可用性与任务阶段', h1))
story.append(section_rule())
story.append(P(
    '表 2 回答第二个问题：这些数据在任务的哪个阶段可用。“赛中 D 日推理”指北京 D 日 02:00'
    '（加州 D-1 日 10:00）提交 D 日 24 小时预测时。', body))
story.append(P(
    '<font name="SimHei" color="#375623">可用</font>：可在该阶段使用；'
    '<font name="SimHei" color="#375623">可用（滞后）</font>：只能使用过去运行日的值，同日值不可用；'
    '<font name="SimHei" color="#7F6000">有条件</font>：发布时间或参数需赛前实测，默认不纳入；'
    '<font name="SimHei" color="#808080">不可用</font>：该阶段拿不到，使用即构成泄漏；'
    '<font name="SimHei" color="#1F4E79">标签</font>：只能作为预测目标 y，不能作为特征 x。', note))
story.append(Spacer(1, 0.12 * cm))

t2_header = [P('数据项', th), P('赛前建模/训练', th), P('赛前回测', th),
             P('赛中 D 日推理', th), P('赛后复盘', th), P('说明 / 用法', th)]

t2_rows = [
    ['实际需求', '可用（滞后）', '可用（滞后）', '不可用', '可用',
     '过去运行日的实际负荷；同日值不可用'],
    ['日前负荷预测（DAM）', '可用', '有条件', '有条件', '可用',
     '发布时间需实测；晚于截止则退回 2DA'],
    ['提前两天负荷预测（2DA）', '可用', '可用', '可用', '可用',
     'D-2 18:00 前发布，安全'],
    ['提前七天负荷预测（7DA）', '可用', '可用', '可用', '可用',
     '每日更新，作为趋势特征'],
    ['实时滚动负荷预测（RTM）', '可用（滞后）', '可用（滞后）', '不可用', '可用',
     '仅过去运行日'],
    ['风光实际出力', '可用（滞后）', '可用（滞后）', '不可用', '可用',
     '过去运行日'],
    ['风光日前预测（DAM）', '可用', '可用', '可用', '可用',
     'SP15 hub 级，最直接'],
    ['风光小时前预测（HASP）', '可用（滞后）', '可用（滞后）', '不可用', '可用',
     'D 日发布，不能用于 D 日预测'],
    ['风光 15/5 分钟滚动（RTPD/RTD）', '可用（滞后）', '可用（滞后）', '不可用', '可用',
     '仅过去运行日'],
    ['净负荷实际值', '可用（滞后）', '可用（滞后）', '不可用', '可用',
     '系统级派生'],
    ['净负荷预测（派生）', '可用', '可用', '可用', '可用',
     '2DA/7DA 减 SP15 风光 DAM'],
    ['各能源类型实际出力', '可用（滞后）', '可用（滞后）', '不可用', '可用',
     '昨日燃料结构'],
    ['电池充放电实际功率', '可用（滞后）', '可用（滞后）', '不可用', '可用',
     '昨日充放模式'],
    ['进口电力实际值', '可用（滞后）', '可用（滞后）', '不可用', '可用',
     '昨日进口水平'],
    ['日前发电/进口/出口调度（ENE_SLRS）', '可用（滞后）', '可用（滞后）', '不可用', '可用',
     '与 DAM 结果同步'],
    ['计划检修/停运', '可用', '可用', '可用', '可用',
     'OMS 短期报告，覆盖未来 7 天'],
    ['实际停运/可用容量状态', '可用（滞后）', '可用（滞后）', '不可用', '可用',
     '仅历史'],
    ['输电容量/ATC', '可用', '可用', '有条件', '可用',
     '日前 ATC 发布时间需实测'],
    ['辅助服务需求（AS_REQ）', '可用', '可用', '有条件', '可用',
     'DAM 需求发布时间需实测'],
    ['辅助服务采购结果（AS_RESULTS）', '可用（滞后）', '可用（滞后）', '不可用', '可用',
     '与 DAM 结果同步'],
    ['辅助服务价格（PRC_AS）', '可用（滞后）', '可用（滞后）', '不可用', '可用',
     '滞后价格/波动率'],
    ['区域约束', '有条件', '有条件', '有条件', '可用',
     '无独立报表；用 as_region/ATC/停运近似'],
]

t2_data = [t2_header]
for row in t2_rows:
    t2_data.append([
        P(f'<font name="SimHei">{row[0]}</font>', cell),
        row[1], row[2], row[3], row[4],
        P(row[5], cell),
    ])

t2 = styled_table(t2_data, [4.7 * cm, 2.2 * cm, 2.1 * cm, 2.4 * cm, 2.1 * cm, 4.3 * cm],
                  status_cols=[1, 2, 3, 4], font_size=6.9)
story.append(t2)
story.append(Spacer(1, 0.2 * cm))
story.append(P(
    '注 1：“可用（滞后）”在训练/回测中均指过去运行日的值；不得把同一运行日的实际值拼进特征。'
    '注 2：“有条件”的三项是 SLD_FCST 的 DAM 预测、AS_REQ、TRNS_ATC，建议赛前连续 3–5 天'
    '记录实际发布时间。注 3：D 日日前电价本身是标签，不是特征；训练时作为 y 合法，'
    '推理时作为 x 即标签泄漏。注 4：本表针对线上组；线下组由平台按时点喂数据，阶段划分可能不同。', note))

# ============================== 5 ==============================
story.append(P('5. 结论与建议', h1))
story.append(section_rule())
story.append(P('5.1 六类数据均可获取，没有硬性缺口', h2))
story.append(P(
    '六类数据都有 CAISO 官方公开入口。输电长期停运报告需要证书，但短期报告覆盖未来 7 天，'
    '赛程内足够；区域约束没有独立报表，是唯一需要“近似”的项，不属于获取失败。', body))

story.append(P('5.2 可用性分三层', h2))
for txt in [
    '<font name="SimHei">预测类</font>：2DA/7DA 负荷预测、SP15 风光 DAM 预测、天气预报。'
    '可直接进 D 日模型，是主力特征。',
    '<font name="SimHei">计划类</font>：检修停运、ATC、AS 需求。提前发布即可用，但发布时间需实测；'
    '适合做供给紧张度和通道约束特征。',
    '<font name="SimHei">实况类</font>：实际负荷、实际风光、燃料结构、电池、进口、AS 价格。'
    '只能做滞后特征或赛后分析，不能进 D 日同日特征。',
]:
    story.append(P('• ' + txt, body))

story.append(P('5.3 三项需要赛前实测', h2))
story.append(P(
    'SLD_FCST 的 DAM 负荷预测、AS_REQ、TRNS_ATC：官方文档没有给出足够明确的时钟时间。'
    '建议赛前连续 3–5 天在 07:00、09:00、10:00（加州时间）记录一次实际发布时间；'
    '若晚于 10:00，一律不纳入 D 日特征，改用 2DA/7DA 或滞后值。', body))

story.append(P('5.4 一个缺口：区域约束', h2))
story.append(P(
    '区域约束没有独立公开报表。可用 AS_REQ 的 as_region、TRNS_ATC 和计划停运做近似；'
    '在特征说明和答辩中写清“近似”，不要把它描述成完整的区域约束数据。', body))

story.append(P('5.5 推荐数据优先级', h2))
prio_rows = [
    [P('优先级', th), P('数据', th), P('理由', th)],
    [P('<font name="SimHei" color="#375623">P0</font>', cell),
     P('SP15 日前电价、SLD_FCST 2DA/7DA、SLD_REN_FCST DAM（SP15）', cell),
     P('标签 + 最直接的供需与新能源特征；截止前确定可得。', cell)],
    [P('<font name="SimHei" color="#7F6000">P1</font>', cell),
     P('计划停运、AS_REQ、TRNS_ATC、NP15/ZP26 风光预测', cell),
     P('解释拥堵、备用紧张度和南北价差；部分需实测发布时间。', cell)],
    [P('<font name="SimHei" color="#808080">P2</font>', cell),
     P('燃料结构、电池、进口、DA-RT 价差等实况类滞后特征', cell),
     P('只做滞后/波动率/形态特征，不能做同日特征。', cell)],
]
story.append(styled_table(prio_rows, [2.2 * cm, 8.2 * cm, 7.4 * cm], header=True))
story.append(Spacer(1, 0.2 * cm))

story.append(P('5.6 合规与留痕', h2))
story.append(P(
    '只从 CAISO 官方渠道取数；每个文件记录 URL、参数、抓取 UTC 时间、数据覆盖区间和哈希；'
    '训练与回测按加州 D-1 10:00 做 as-of 过滤；气象数据（如使用）单独标注来源并提前向组委会确认。', body))

# ============================== 6 ==============================
story.append(P('6. 获取方法速查', h1))
story.append(section_rule())
story.append(P(
    '所有 OASIS 查询均走 SingleZip，时间参数为 GMT，resultformat=6 返回 ZIP + CSV。'
    '下表只列 queryname 与关键参数，完整 URL 见代码块。', body))

q_rows = [
    [P('数据', th), P('queryname', th), P('关键参数', th)],
    [P('SP15 日前电价', cell), P('PRC_LMP', cell),
     P('market_run_id=DAM；node=TH_SP15_GEN-APND', cell)],
    [P('SP15 实时电价', cell), P('PRC_INTVL_LMP', cell),
     P('market_run_id=RTM；node=TH_SP15_GEN-APND', cell)],
    [P('系统负荷', cell), P('SLD_FCST', cell),
     P('market_run_id=ACTUAL / DAM / 2DA / 7DA / RTM', cell)],
    [P('风电、光伏', cell), P('SLD_REN_FCST', cell),
     P('market_run_id=ACTUAL / DAM / HASP / RTPD / RTD；trading_hub=SP15', cell)],
    [P('日前调度', cell), P('ENE_SLRS', cell),
     P('market_run_id=DAM', cell)],
    [P('输电容量', cell), P('TRNS_ATC', cell),
     P('market_run_id=DAM', cell)],
    [P('辅助服务', cell), P('AS_REQ / AS_RESULTS / PRC_AS', cell),
     P('market_run_id=DAM；as_type=ALL；as_region=ALL', cell)],
]
story.append(styled_table(q_rows, [3.4 * cm, 5.2 * cm, 9.2 * cm], header=True))
story.append(Spacer(1, 0.3 * cm))

code = """BASE  https://oasis.caiso.com/oasisapi/SingleZip
LMP   ?queryname=PRC_LMP&version=1&market_run_id=DAM
      &node=TH_SP15_GEN-APND
      &startdatetime=20261123T08:00-0000
      &enddatetime=20261124T08:00-0000&resultformat=6

LOAD  ?queryname=SLD_FCST&version=1&market_run_id=2DA
      &startdatetime=...&enddatetime=...&resultformat=6

REN   ?queryname=SLD_REN_FCST&version=1&market_run_id=DAM
      &trading_hub=SP15
      &startdatetime=...&enddatetime=...&resultformat=6

AS    ?queryname=AS_REQ&version=1&market_run_id=DAM
      &as_type=ALL&as_region=ALL
      &startdatetime=...&enddatetime=...&resultformat=6

CSV   https://www.caiso.com/outlook/current/fuelsource.csv
      https://www.caiso.com/outlook/history/20261116/fuelsource.csv
      Also: demand.csv, netdemand.csv, co2.csv

OMS   https://www.caiso.com/market-operations/outages"""
story.append(Preformatted(code, code_style))
story.append(Spacer(1, 0.2 * cm))
story.append(P(
    '说明：2026-11-23 起加州为 PST（UTC-8），运行日 00:00 对应 08:00-0000；'
    '历史 7–10 月为 PDT，对应 07:00-0000。Python 中用 requests 的 params 字典传参，'
    '避免手工拼接 URL。失败时 OASIS 也可能返回 HTTP 200 的错误 ZIP，解压后需检查内容。', note))

# ============================== 7 ==============================
story.append(P('7. 参考来源', h1))
story.append(section_rule())
sources = [
    '赛事手册（本地）：预测pdf/赛事说明-全国AI电力市场应用大赛_预测.pdf',
    'CAISO OASIS FAQ：https://www.caiso.com/documents/oasis-frequently-asked-questions.pdf',
    'CAISO OASIS Interface Specification v5.1.2：https://www.caiso.com/documents/oasis-interfacespecification_v5_1_2redline_fall2017release.pdf',
    'CAISO OASIS API Specification：https://www.caiso.com/documents/oasisapispecification-redline.pdf',
    'CAISO Market Instruments BPM：https://bpmcm.caiso.com/BPM%20Document%20Library/Market%20Instruments/BPM_for_Market%20Instruments_V44_redline.pdf',
    'CAISO Market Operations BPM：https://bpmcm.caiso.com/BPM%20Document%20Library/Market%20Operations/BPM_for_Market%20Operations_V96_Redline.pdf',
    'CAISO Developer Portal：https://developer.caiso.com',
    'CAISO Outages：https://www.caiso.com/market-operations/outages',
    'CAISO OASIS 入口：https://www.caiso.com/systems-applications/portals-applications/open-access-same-time-information-system-oasis',
    'CAISO Historical OASIS 公告：https://www.caiso.com/notices/new-tool-now-available-on-caiso-oasis-website',
    '第三方客户端参考：https://github.com/gridstatus/gridstatus',
]
for s in sources:
    story.append(P('• ' + s, body_small))
story.append(Spacer(1, 0.2 * cm))

# ============================== appendix ==============================
story.append(P('附录：口径提醒', h1))
story.append(section_rule())
for txt in [
    '<font name="SimHei">时间：</font>OASIS 返回 GMT；CAISO 使用 Hour Ending（HE1 = 00:00–01:00）。'
    '统一转换为 America/Los_Angeles，保留 operating_day + HE 双键。',
    '<font name="SimHei">夏令时：</font>2026-11-01 美国夏令时结束；赛程 11-23 至 12-06 为 PST（UTC-8）。'
    '历史 2025-07 至 2026-10 为 PDT（UTC-7），不要用固定偏移硬转。',
    '<font name="SimHei">口径：</font>OASIS 是市场出清数据；Today\'s Outlook 是实时遥测，二者不可混用。',
    '<font name="SimHei">符号：</font>fuelsource.csv 中 Batteries 正放电、负充电；Imports 为净进口。',
    '<font name="SimHei">负电价：</font>CAISO 允许负 LMP，不要做截断。',
    '<font name="SimHei">限制：</font>OASIS 在线保留约 39 个月；请求间隔约 5 秒；单次跨度有上限。',
    '<font name="SimHei">标签与特征：</font>D 日日前电价是标签；D 日实际负荷、实际风光、实时电价是实况，'
    '只能做滞后特征或赛后分析。',
]:
    story.append(P('• ' + txt, body_small))

# ---------------------------------------------------------------- build
out_dir = str(Path(__file__).resolve().parents[1] / 'outputs')
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, '线上组数据调研报告.pdf')

doc = SimpleDocTemplate(
    out_path, pagesize=A4,
    leftMargin=1.6 * cm, rightMargin=1.6 * cm,
    topMargin=1.8 * cm, bottomMargin=1.7 * cm,
    title='线上组数据调研报告',
    author='电价预测大赛数据组',
    subject='CAISO 公开数据可获取性与任务阶段适用性评估'
)
doc.build(story, onFirstPage=on_page, onLaterPages=on_page, canvasmaker=NumberedCanvas)
print('WROTE', out_path)
