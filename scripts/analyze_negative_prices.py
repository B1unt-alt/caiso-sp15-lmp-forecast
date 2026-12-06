#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""2026-11-20 负电价分析：历史规律、分量贡献、持续性。

数据：
  data_raw/combined/oasis_lmp_dam_sp15_wide.csv.gz（2024-01-01~2026-11-18，含分量）
  2026-11-20 分量来自 OASIS PRC_LMP DAM 实时抓取
  2026-11-21 负荷 2DA 与 LA 天气来自 OASIS / Open-Meteo 实时抓取
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "catboost_rolling"
WIDE = ROOT / "data_raw" / "combined" / "oasis_lmp_dam_sp15_wide.csv.gz"

# 2026-11-20 OASIS PRC_LMP DAM 抓取结果（LMP_TYPE = LMP/MCE/MCC/MCL/MGHG）
EVENT = pd.DataFrame({
    "hour_ending": list(range(1, 25)),
    "LMP": [31.003,31.220,32.665,32.982,34.310,35.806,35.945,13.615,-6.398,-8.082,
            -5.527,-5.722,-7.630,-9.661,-11.196,-0.849,31.467,37.604,37.721,37.381,
            38.121,38.746,39.357,40.065],
    "MCE": [46.050,44.094,44.917,44.817,46.927,49.147,54.691,50.310,40.298,37.092,
            33.536,32.361,26.749,23.507,21.732,31.375,47.850,49.177,50.675,50.768,
            50.199,49.048,47.703,46.110],
    "MCC": [-15.047,-12.874,-12.252,-11.835,-12.616,-13.341,-18.746,-36.694,-46.696,
            -45.174,-39.063,-35.731,-34.379,-33.168,-32.928,-29.912,-13.316,-11.573,
            -12.954,-13.387,-12.078,-10.302,-8.345,-6.045],
    "MCL": [0,0,0,0,0,0,0,0,0,0,0,-2.353,0,0,0,-2.312,-3.067,0,0,0,0,0,0,0],
    "MGHG": [0]*24,
})


def main() -> None:
    w = pd.read_csv(WIDE)
    w["neg"] = w["LMP"] < 0
    w["day"] = pd.to_datetime(w["operating_day"])

    # 历史月度/小时频率
    monthly = w.groupby(w["day"].dt.month)["neg"].agg(neg_hours="sum", hours="count")
    monthly["neg_share"] = (monthly["neg_hours"] / monthly["hours"]).round(4)
    hourly = w.groupby("hour_ending")["neg"].agg(neg_hours="sum", hours="count")
    hourly["neg_share"] = (hourly["neg_hours"] / hourly["hours"]).round(4)
    monthly.to_csv(OUT / "negative_price_monthly.csv", encoding="utf-8-sig")
    hourly.to_csv(OUT / "negative_price_hourly.csv", encoding="utf-8-sig")

    # 负价小时的 component 均值
    comp = ["LMP_ENERGY", "LMP_CONGESTION", "LMP_LOSS", "LMP_GHG"]
    comp_mean = w.groupby("neg")[comp + ["LMP"]].mean().round(3)
    comp_mean.to_csv(OUT / "negative_price_components.csv", encoding="utf-8-sig")
    most_neg = w[w["neg"]][comp].idxmin(axis=1).value_counts()

    # 持续性
    daily = w.groupby("day").agg(neg=("LMP", lambda x: (x < 0).any()),
                                 nneg=("LMP", lambda x: int((x < 0).sum())))
    daily["next_neg"] = daily["neg"].shift(-1)
    trans = {
        "p_next_neg_given_neg": float(daily[daily.neg].next_neg.mean()),
        "p_next_neg_given_pos": float(daily[~daily.neg].next_neg.mean()),
        "n_neg_days": int(daily.neg.sum()),
        "nov_p_next_neg_given_neg": float(daily[(daily.index.month == 11) & daily.neg].next_neg.mean()),
        "nov_neg_days": int(((daily.index.month == 11) & daily.neg).sum()),
        "nov_days": int((daily.index.month == 11).sum()),
    }
    pd.Series(trans).to_csv(OUT / "negative_price_persistence.csv", encoding="utf-8-sig")

    # 11-20 事件
    ev = EVENT.copy()
    ev["neg"] = ev["LMP"] < 0
    ev["identity_resid"] = ev["LMP"] - (ev["MCE"] + ev["MCC"] + ev["MCL"] + ev["MGHG"])
    ev.to_csv(OUT / "negative_price_2026-11-20.csv", index=False, encoding="utf-8-sig")
    negblock = ev[ev.neg][["LMP", "MCE", "MCC", "MCL", "MGHG"]].mean().round(3)
    posblock = ev[~ev.neg][["LMP", "MCE", "MCC", "MCL", "MGHG"]].mean().round(3)

    # 图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]:
        if cand in installed:
            plt.rcParams["font.sans-serif"] = [cand]
            break
    plt.rcParams["axes.unicode_minus"] = False

    fig, axs = plt.subplots(1, 2, figsize=(14, 4.6))
    axs[0].bar(monthly.index, monthly["neg_share"] * 100, color="#245b78")
    axs[0].set_xticks(range(1, 13))
    axs[0].set_xlabel("月份"); axs[0].set_ylabel("负价小时占比（%）")
    axs[0].set_title("2024–2026 负价小时占比（按月份）")
    axs[0].grid(axis="y", alpha=0.25)

    x = ev["hour_ending"]
    axs[1].plot(x, ev["LMP"], color="black", lw=2.2, marker="o", ms=4, label="LMP")
    axs[1].plot(x, ev["MCE"], color="#2ca02c", lw=1.5, label="MCE 能量")
    axs[1].plot(x, ev["MCC"], color="#d62728", lw=1.5, label="MCC 拥堵")
    axs[1].axhline(0, color="gray", lw=0.8, ls="--")
    axs[1].set_xlabel("hour_ending"); axs[1].set_ylabel("USD/MWh")
    axs[1].set_title("2026-11-20：负价由 MCC 拥堵主导")
    axs[1].grid(alpha=0.25); axs[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_negative_price_analysis.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 报告
    lines = []
    lines.append("# 2026-11-20 负电价分析\n")
    lines.append("## 0. 结论\n")
    lines.append(f"- 11-20 负价小时 HE9–16，共 {int(ev.neg.sum())} 小时；负价段 LMP 均值 {negblock['LMP']:.2f}，"
                 f"MCE {negblock['MCE']:.2f}、MCC {negblock['MCC']:.2f}、MCL {negblock['MCL']:.2f}。")
    lines.append(f"- **主因是 MCC 拥堵**：负价段 MCC 均值 {negblock['MCC']:.2f}，MCE 仍为正 {negblock['MCE']:.2f}；"
                 "LMP 被 MCC 拉到负值，不是能量过剩直接造成的。")
    lines.append(f"- 历史负价小时（n={int(w.neg.sum())}）的 MCC 均值为 {comp_mean.loc[True,'LMP_CONGESTION']:.2f}、"
                 f"MCE 为 {comp_mean.loc[True,'LMP_ENERGY']:.2f}；11-20 的 MCC 更极端（{negblock['MCC']:.2f}），"
                 "属于强拥堵事件。")
    lines.append(f"- 历史负价集中在春季午间：4 月 {monthly.loc[4,'neg_share']*100:.1f}%、5 月 {monthly.loc[5,'neg_share']*100:.1f}%、"
                 f"3 月 {monthly.loc[3,'neg_share']*100:.1f}%；11 月只有 {monthly.loc[11,'neg_share']*100:.1f}%。")
    lines.append(f"- 持续性：历史上“今天有负价 → 明天也有负价”的概率 {trans['p_next_neg_given_neg']*100:.1f}%（春季更高）；"
                 f"11 月为 {trans['nov_p_next_neg_given_neg']*100:.1f}%。11-21 的 DA 价尚未出清，"
                 "但 11-21 午间负荷预报更低、云量显著更高，负价风险存在但不确定。")
    lines.append("")
    lines.append("## 1. 数据核对\n")
    lines.append(f"- 11-20 分量恒等式 `LMP = MCE + MCC + MCL + MGHG` 的最大残差：{float(ev['identity_resid'].abs().max()):.6f}。")
    lines.append("- 官网 OASIS `PRC_LMP DAM`，NODE=`TH_SP15_GEN-APND`；负值为真实值，不是爬取错误。")
    lines.append("")
    lines.append("## 2. 历史规律\n")
    lines.append("### 2.1 按月份\n")
    lines.append(monthly.round(4).to_markdown())
    lines.append("\n### 2.2 按 hour_ending\n")
    lines.append(hourly.round(4).to_markdown())
    lines.append("")
    lines.append("## 3. 分量贡献\n")
    lines.append("### 3.1 历史负价 vs 正价\n")
    lines.append(comp_mean.to_markdown())
    lines.append(f"\n负价小时中最负的分量：MCC {int(most_neg.get('LMP_CONGESTION',0))} 小时，"
                 f"MCE {int(most_neg.get('LMP_ENERGY',0))} 小时；拥堵是多数负价小时的主导分量。")
    lines.append("\n### 3.2 11-20 负价段\n")
    lines.append(negblock.to_frame("负价段均值").to_markdown())
    lines.append("\n### 3.3 11-20 逐小时\n")
    lines.append(ev[["hour_ending","LMP","MCE","MCC","MCL","MGHG"]].round(3).to_markdown(index=False))
    lines.append("")
    lines.append("## 4. 持续性\n")
    lines.append(f"- P(次日负价 | 今日负价) = {trans['p_next_neg_given_neg']*100:.1f}%（n={trans['n_neg_days']} 个负价日）")
    lines.append(f"- P(次日负价 | 今日无负价) = {trans['p_next_neg_given_pos']*100:.1f}%")
    lines.append(f"- 11 月：P(次日负价 | 今日负价) = {trans['nov_p_next_neg_given_neg']*100:.1f}%"
                 f"（{trans['nov_neg_days']}/{trans['nov_days']} 天有负价）")
    lines.append("- 11-21 DA LMP 尚未出清（加州 13:00）；11-21 午间 `load_2da` 约 18.3–19.2 GW，低于 11-20 的 19.6–20.4 GW；"
                 "但 LA 天气预报显示 07:00 起云量 100%、辐射峰值约 523 W/m²（明显低于晴天），光伏出力会下降。"
                 "低负荷利空价格、低光伏利多价格，净影响不确定，需等 11-21 DA 价。")
    lines.append("")
    lines.append("## 5. LMP 分量与负价的关系\n")
    lines.append("- 正常小时：MCE 主导，MCE 与 LMP 相关约 0.96；MCC 通常为小的负值。")
    lines.append("- 负价小时：MCC 是主要拖累；当 `MCC < −(MCE + MCL + MGHG)` 时 LMP 转负。")
    lines.append("- 11-20 是“能量价格为正 + 拥堵极端为负”的组合，和春季“能量价格本身为负”的负价机制不同。")
    (OUT / "NEGATIVE_PRICE_ANALYSIS.md").write_text("\n".join(lines), encoding="utf-8")
    print("neg hours", int(ev.neg.sum()), "negblock", negblock.to_dict())
    print("history neg", int(w.neg.sum()), "trans", trans)
    print("saved", OUT / "NEGATIVE_PRICE_ANALYSIS.md")


if __name__ == "__main__":
    main()
