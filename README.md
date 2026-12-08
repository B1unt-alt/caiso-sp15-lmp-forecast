# CAISO SP15 日前电价预测

> 全国「AI+电力市场」应用大赛 · 线上组 · 电价预测赛道
> 预测标的：CAISO **SP15** 交易枢纽日前节点电价 `TH_SP15_GEN-APND` · 运行日 24 个时段
> 赛期：2026-11-23 ~ 2026-12-06（14 个评分日）

一套从 OASIS 取数、构建宽表、特征消融、模型滚动回测，到每日提交与赛后归因的完整管线。
**提交版日均 RMSE 4.493、中位 4.205**（逐日 RMSE 再平均）。

![12-06 赛后复盘](results/figs/fig_1206_final_compare.png)

---

## 结果速览

| 运行日 | 实际均价 | 提交 RMSE | 备注 |
|---|---:|---:|---|
| 11-23 | 40.92 | 3.151 | 开场 |
| 11-24 | 36.86 | 6.327 | 中枢下移，肩部高估 |
| 11-25 | 38.89 | 3.349 | — |
| 11-26 | 29.45 | 3.043 | 感恩节，午间贴零 |
| 11-27 | 28.39 | 4.622 | 全场低估 |
| 11-28 | 35.25 | 3.983 | — |
| 11-29 | 29.07 | 5.397 | 早间高估 5–8 |
| **11-30** | 36.28 | **2.924** | 全期最好 |
| **12-01** | 48.81 | **8.476** | GHG 13.5 + 拥堵翻转 |
| 12-02 | 42.08 | 3.520 | — |
| 12-03 | 40.45 | 3.114 | 午间 +4 版可达 1.618（未提交） |
| 12-04 | 28.51 | 4.903 | 肩部 ENERGY 下移 |
| 12-05 | 24.96 | 5.666 | 肩部继续下移 |
| 12-06 | 29.49 | 4.428 | 早间 −1 方向错 |

完整表（含 bias、版本、事件）：[`results/14天提交成绩.csv`](results/14天提交成绩.csv)

---

## 仓库结构

```text
.
├─ README.md
├─ docs/
│  ├─ 01_全流程复盘.md                 # 项目复盘：数据、特征、模型、校准、赛果
│  ├─ 02_电力市场电价预测方法与实践.md   # 方法论手册（PDF 的源文件）
│  └─ 02_电力市场电价预测方法与实践.pdf
├─ scripts/                            # 119 个脚本 + 1 个 XGBoost 滚动 notebook
├─ data_raw/
│  ├─ combined/
│  │  ├─ master_wide_hourly.csv.gz     # 96 列宽表（6.9 MB，一行 = 运行日 × 小时）
│  │  ├─ oasis_lmp_dam_sp15_wide.csv.gz
│  │  ├─ master_wide_README.md         # 宽表列定义与聚合口径
│  │  └─ field_availability.md         # 逐列可得性审计（截止前是否可见）
│  └─ panel/
│     ├─ 面板回归-最终确定版本 (2)(2).csv      # 生产面板（14 列）
│     ├─ 面板回归_主模型_候选_2026.csv         # 候选主面板（14 列 + res_pct_share）
│     ├─ 面板回归_回测_2024_2025.csv           # 2024–2025 独立回测面板
│     └─ panel_exogenous_da_2024_2026_processed.csv  # 含 DA-safe GFS 天气的宽面板
├─ results/
│  ├─ 14天提交成绩.csv
│  ├─ main_candidate_history.csv       # 主模型逐日逐时台账（pred / actual / pred_cal）
│  ├─ shadow_history.csv               # 旧主（影子）台账
│  ├─ 真实DA_LMP_宽表.csv / 逐小时.csv
│  ├─ figs/                            # 关键复盘图
│  ├─ tables/                          # 关键实验汇总（消融、校准扫描、融合网格）
│  └─ blockwise/                       # 赛后：分时段建模 + TabPFN/LEAR 实验（含 README）
└─ tools/
   └─ md_to_pdf.py                     # 方法论文档的 Markdown → PDF 生成器
```

**没有随仓库分发**：`data_raw/oasis/`（约 4.1 GB 原始分片）、`data_raw/todays_outlook/`、
`combined_backup_*`、`CAISO_SP15_weather/`、`*.zip`。这些都可以用
`scripts/download_caiso_data.py` 重新下载，或由原始分片重建。

---

## 快速开始

```bash
pip install -r requirements.txt
```

**复现某一天的预测**（以 2026-12-06 为例）：

```bash
python scripts/predict_main_candidate_cal.py --day 2026-12-06
# -> outputs/catboost_rolling/候选校准预测_2026-12-06.csv   （pred / correction / pred_cal）
# -> outputs/catboost_rolling/主模型_候选校准_2026-12-06.csv （提交用，列 forecast_main）

python scripts/make_submission.py --day 2026-12-06 \
  --pred "outputs/catboost_rolling/主模型_候选校准_2026-12-06.csv"
```

**复现特征消融 / 回测**：

```bash
python scripts/ablate_res_pct_share.py        # res_pct_share vs base13（45 天）
python scripts/ablate_same_month.py           # 同月历史增强
python scripts/eval_candidate_calibrated.py   # 候选 + HE15–16 校准，三窗口
python scripts/calib_strategy_candidate.py    # 28 种校准策略扫描
python scripts/window_blend_backtest.py       # 短/中/长训练窗口融合
```

**重新生成方法论文档 PDF**：

```bash
python tools/md_to_pdf.py "docs/02_电力市场电价预测方法与实践.md" \
                          "docs/02_电力市场电价预测方法与实践.pdf"
```

> 脚本内部路径均以「项目根目录」为基准（`Path(__file__).resolve().parents[1]`），
> 因此在本目录下直接运行即可。

---

## 当前生产口径

- **模型**：3 种子 `[42, 7, 2024]`，**70% CatBoost**（600 棵 / lr 0.08 / depth 4 / l2=3）
  \+ **30% LightGBM**（200 / 0.05 / leaves 8 / depth 3）。
- **特征**（14）：`hour_ending, month, day, weekday, is_weekend, is_holiday,
  load_2da_mw, load_7da_mw, solar_dam_mw, wind_dam_mw, renewable_dam_mw,
  residual_load_2da_mw, timestamp_unix_s, res_pct_share`。
  - `res_pct_share`：当日内对 `residual_load_2da_mw` 去重小时排名，`名次 / 唯一小时数`，
    再广播回同一本地小时（DST 回拨日两个 1 AM 共享同一值）。
- **训练集**：`>= 2026-09-01 且 < D` + **2024/2025 同月**全部行。
- **校准**：近 7 日**同小时**残差均值 × 0.8，**只修 HE15–16**。
- **截止**：北京 D 02:00 = 太平洋时间 D-1 10:00；D 的标签不参与训练。

45 天滚动（2026-10-20 ~ 12-03）日均 RMSE：base13 4.699 → 候选 **4.580** → 候选+校准 **4.520**；
近 14 天 4.544 → 4.125 → **4.012**；近 7 天 4.679 → 3.704 → **3.703**。

---

## 文档

- **[全流程复盘](docs/01_全流程复盘.md)**：任务与评分、三层数据体系、可得性审计、
  特征体检与失败清单、模型四代演进、校准机制、14 天逐日赛果、三次关键失败、十条认知。
- **[方法与实践（PDF）](docs/02_电力市场电价预测方法与实践.pdf)**：可迁移的方法手册——
  LMP 分量结构、as-of 与四类泄漏、水平/形状特征、共线性、建模与融合、残差校准、
  回测协议、生产运维、人工调整纪律、复盘方法、检查清单。

---

## 脚本地图

| 用途 | 脚本 |
|---|---|
| **数据下载与合并** | `download_caiso_data.py`、`merge_incremental_day.py`、`build_master_wide.py`、`update_production_panel.py`、`candidate_panel.py`、`collect_actual_lmp.py` |
| **数据校验** | `verify_data.py`、`check_continuity.py`、`spot_check_tables.py`、`check_recent_completeness.py`、`audit_panel_vs_oasis.py`、`live_oasis_check.py` |
| **发布时点实测** | `probe_oasis_publication.py`、`probe_conditional_dam_fields.py`、`probe_schedule.py`、`watch_load_dam.py`、`poll_dam_publication.py` |
| **面板构建** | `build_exogenous_panel.py`、`add_da_safe_weather_to_panel.py`、`build_block_panel.py` |
| **生产预测** | `predict_main_candidate_cal.py`、`predict_shadow_cal.py`、`predict_both_models.py`、`三模型均权_直接读取文件(3).py` |
| **提交** | `make_submission.py`、`fix_submission_decimals.py`、`export_submission_patch.py` |
| **滚动回测** | `rolling_backtest_3model.py`、`window_backtest.py`、`window_blend_backtest.py`、`eval_candidate_calibrated.py`、`eval_shadow_rolling.py` |
| **特征分析** | `feature_analysis_shadow.py`、`wide_feature_screen.py`、`weather_factor_analysis.py`、`congestion_proxy_check.py` |
| **特征消融** | `ablate_res_pct_share.py`、`ablate_residual_pct.py`、`ablate_same_month.py`、`ablate_dst_fix.py`、`ablate_dropdst_train.py`、`ablate_component_lag.py`、`ablate_day_features.py`、`dayfeat_backtest.py`、`midfeat_backtest.py`、`mid2_54d_cal_backtest.py`、`feature_variants_backtest.py` |
| **模型与融合** | `test_multi_models.py`、`tune_catboost.py`、`tune_3model.py`、`tune_lgb_for_blend.py`、`fusion_weight_optimize.py`、`fusion3_weight_optimize.py`、`fusion_xgb_test.py`、`fusion_hist_test.py` |
| **校准** | `calibrate_predictions.py`、`calib_strategy_candidate.py`、`calibration_c1_c5.py`、`shadow_valley_fix.py` |
| **对照实验** | `m1_lear_asinh.py`、`m2_decay_weights.py`、`m3_negative_gate.py`、`two_stage_model.py`、`block_model_experiment.py`、`day_type_models.py`、`gcforest_regressor.py`、`tune_deep_forest.py` |
| **归因与复盘** | `analyze_1203_blocks.py`、`analyze_1204_shoulders.py`、`analyze_negative_prices.py`、`rmse_1203_versions.py`、`fig_*.py` |

---

## 五条主要结论

1. **模型能学形状，很难学日水平。** 45 天误差拆解：若已知当日整体偏差，RMSE 从 5.55 降到 4.26；
   剩下的 4.0–4.3 才是形状误差。日水平的 1.3 需要新的信息源，不是新特征。
2. **截止前不可见的信息决定上限。** 96 列宽表里只有 13 列能在截止前直接用；气价、进口、
   水电、系统级风光、拥堵约束、碳价都不在数据里。继续加同源特征，收益接近零。
3. **校准只修「形状稳定」的小时。** 同小时残差相关 +0.357、日级残差相关 −0.244，
   所以只修 HE15–16，不修日级、不修早间。
4. **融合的前提是误差多样性。** 同家族、同特征、同窗口的模型误差相关 0.93–0.94，
   三维/四维权重网格里 GBDT/XGB/HistGBR 的最优权重全部为 0。
5. **人工调整要克制。** 12-06 晚峰 −2 让晚峰 RMSE 降到 0.90，同一天早间 −1 却让全天 RMSE 从
   4.24 恶化到 4.43——同样是「肩部」，晚峰可调、早间不可调。

---

## 赛后追加实验：分时段建模与 TabPFN（未采用，留作方向）

比赛结束后补做的一组实验：把一天切成早/中/晚三段，每段单独建模、各用各的特征，
再把 TabPFN / LEAR 放进合适的位置。详细报告见 [`results/blockwise/README.md`](results/blockwise/README.md)。

| 方案 | 48 天日均 RMSE |
|---|---:|
| 生产模型（候选 + 校准） | **4.540** |
| 2 段（HE1–16 / 17–25） | 4.672 |
| 3 段（同特征） | 4.839 |
| 3 段（逐段选特征：早 nocal / 中 slim / 晚 blockstat） | 4.855 |
| 早段 50% TabPFN 混入（未校准） | 4.516（校准后 4.456） |

- **分段越细越差**：3 段比 2 段再差 0.17；选参最优的切点在验证窗口垫底，分区本身是噪声。
- **逐段选特征会过拟合**：1 种子筛选时中段某特征集领先 0.57，换 3 种子只剩 0.07。
- **不是「没学水平」**：把分段预测的日均换成全天模型的日均，4.855 只回到 4.727，仍差 0.12——形状也坏了。
- **TabPFN 只在早段强**（4.315 vs 4.754），混入生产模型后 48 天 −0.09，但 p≈0.25、
  约一半来自 11-01 的 DST 离群、10 月反而变差。**需在 2025 Q4 外部时期复验后再谈接入。**
- **LEAR 无效**：段内 5.2–6.3、全天 5.99，加权权重 0–0.1，作水平提供者全部变差。

**未来可改进方向**：① 只做 2 段且必须嵌套时间验证；② 把 TabPFN 限定在早间爬坡段（HE6–8）
并以 0.3–0.5 权重混入；③ 用模型族多样性而不是特征切分来制造差异。

---

## 使用须知

- **时区**：所有「运行日 / 截止 / hour_ending」均按市场本地时区（PT）解释；DST 回拨日 25 小时、
  前跳日 23 小时，`hour_ending` 直接取数据源的 `OPR_HR`。
- **标签**：只有 `da_lmp` 是目标；`MCE/MCC/MCL/MGHG` 是分量，不是额外目标。
- **数据修订**：`load_2da/7da` 会被 CAISO 事后修订；回测使用当时快照，与最新下载值可能有差异。
- **图中数字**：`results/` 与文档中的 RMSE 均为「逐日 RMSE 再平均」；pooled 口径另行标注时除外。

---

## 数据来源与许可

- 全部原始数据来自 **CAISO OASIS 公开接口**（`http://oasis.caiso.com`）与公开气象数据，
  版权归原机构所有；本仓库仅保留派生的分析表，供研究与复现使用。
- 代码以 MIT 许可证发布（见 `LICENSE`）。
- 仓库不含赛事官方手册、平台页面抓取脚本或任何非公开材料。

---

## 致谢

感谢队友在数据核对、每日提交与复盘上的协作；也感谢 CAISO 提供的公开数据接口，
使这套管线可以在完全公开的信息条件下复现。
