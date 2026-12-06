# 全量宽表字段可得性审计（D-1 10:00 PT 截止）

对象：`data_raw/combined/master_wide_hourly.csv.gz`，共 **94 列**（93 个数据列 + `is_feature_only` 行标记；`is_feature_only` 不是特征）。
判定基准：运行日 D 的预测在**加州 D-1 10:00** 截止。凡在 D-1 10:00 之后才发布、或发布时间未实测的字段，都不能直接作为 D 日特征。

## 0. 结论

| 类别 | 列数 | 说明 |
|---|---:|---|
| ❌ 明确 10:00 后发布，不能做 D 日特征 | **62** | DA LMP/分量、RT、实时/事后负荷与风光、AS 价格/采购、SLRS、Today's Outlook |
| ⚠️ 未实测 / 条件可用 | **18** | `load_dam`（实测 09:03，单日）、ATC、AS_REQ、outage 汇总 |
| ✅ 截止前可用 | **13** | 日历/键、`load_2da/7da`、SP15 风光 DAM |

---

## 1. ❌ 明确不能用（62 列）

### 1.1 DA LMP + 分量（6 列）——D-1 约 13:00 出清

`da_lmp`, `da_energy`, `da_congestion`, `da_loss`, `da_ghg`, `da_rt_spread`

- `da_lmp` 是预测**标签**，不是特征；D-1 13:00 才出清，晚于 10:00。
- 四个分量是标签的分解，同样不能做 D 日特征。
- `da_rt_spread` 还叠加了 RT 价，双重不可用。
- 如果要用“D-1 的 DA LMP 滞后特征”，应该用 D-1 那一行（D-2 13:00 已出清），不是宽表里 D 日的 `da_lmp`；宽表没有这个滞后列，需要自己 shift。

### 1.2 RT LMP（8 列）——D 日实时

`rt_lmp_mean`, `rt_lmp_min`, `rt_lmp_max`, `rt_lmp_std`, `rt_energy_mean`, `rt_congestion_mean`, `rt_loss_mean`, `rt_n`

- 5 分钟实时价，D 日才产生；不能做 D 日特征，只能做滞后/复盘。

### 1.3 负荷实时/实际（2 列）——D 日或之后

`load_rtm_mw`, `load_actual_mw`

- `load_rtm` 是实时滚动预测，D 日产生。
- `load_actual` 是实际值，D 日结束后才完整。

### 1.4 风光 HASP（3 列）——D 日小时前

`solar_hasp_mw`, `wind_hasp_mw`, `ren_hasp_mw`

- HASP 是小时前预测，D 日当天才发布；晚于 D-1 10:00。

### 1.5 风光 RTPD（3 列）——D 日 15 分钟滚动

`solar_rtpd_mw`, `wind_rtpd_mw`, `ren_rtpd_mw`

### 1.6 风光 RTD（3 列）——D 日 5 分钟滚动

`solar_rtd_mw`, `wind_rtd_mw`, `ren_rtd_mw`

### 1.7 风光实际（3 列）——D 日之后

`solar_actual_mw`, `wind_actual_mw`, `ren_actual_mw`

### 1.8 AS 价格（4 列）——D-1 约 13:00 后

`as_price_NR_usd`, `as_price_RD_usd`, `as_price_RU_usd`, `as_price_SR_usd`

### 1.9 AS 采购结果（4 列）——D-1 约 13:00 后

`as_procured_NR_mw`, `as_procured_RD_mw`, `as_procured_RU_mw`, `as_procured_SR_mw`

### 1.10 SLRS 日前调度（4 列）——D-1 约 13:00 后

`slrs_export_mw`, `slrs_generation_mw`, `slrs_import_mw`, `slrs_load_mw`

### 1.11 Today's Outlook（22 列）——5 分钟实时/当日报告

`outlook_demand_day_ahead_forecast`, `outlook_demand_hour_ahead_forecast`,
`outlook_demand_current_demand`, `outlook_demand_demand_response`,
`outlook_netdemand_hour_ahead_forecast`, `outlook_netdemand_current_demand`,
`outlook_netdemand_net_demand`, `outlook_netdemand_net_demand_forecast`,
`outlook_netdemand_demand_response`,
`outlook_fuelsource_solar`, `outlook_fuelsource_wind`, `outlook_fuelsource_geothermal`,
`outlook_fuelsource_biomass`, `outlook_fuelsource_biogas`, `outlook_fuelsource_small_hydro`,
`outlook_fuelsource_coal`, `outlook_fuelsource_nuclear`, `outlook_fuelsource_natural_gas`,
`outlook_fuelsource_large_hydro`, `outlook_fuelsource_batteries`,
`outlook_fuelsource_imports`, `outlook_fuelsource_other`

- Today's Outlook 是 5 分钟实时遥测；`Current demand`、`Hour ahead`、燃料结构都是当日量测。
- `day_ahead_forecast` 虽然名字里有 day ahead，但它属于当日报告快照，不是“D-1 10:00 的历史预报版本”；没有保存当时的快照，不能证明截止前可得。保守起见整组不用。

**❌ 合计：6+8+2+3+3+3+3+4+4+4+22 = 62 列。**

---

## 2. ⚠️ 未实测 / 条件可用（18 列）

### 2.1 `load_dam_mw`（1 列）

- 2026-11-19 PT 对 D=2026-11-20 实测：08:03/08:23/08:43 未发布，**09:03 首次 24/24**，09:30/10:00/13:00 均可得。
- 在 10:00 前约 57 分钟可得；但只有**单日证据**，且 09:03 版本与 09:22 后略有差异。
- 建议：正式使用取 **09:30 快照**并记录 `fetched_at`；继续复测 2–3 天。正式确认前模型仍用 2DA/7DA。

### 2.2 ATC（11 列）

`atc_mean_mw`, `atc_min_mw`, `atc_max_mw`, `atc_n`,
`atc_CISO_NET_EXPORT_ITC`, `atc_CISO_NET_IMPORT_ITC`, `atc_ELDORADO_ITC`,
`atc_IID_SCE_ITC`, `atc_IID_SDGE_ITC`, `atc_PALOVRDE_ITC`, `atc_SYLMAR_AC_ITC`

- 文档结论：`TRNS_ATC` DAM 的发布时间**需实测**；未实测前不能作为 D 日特征。

### 2.3 AS 需求（4 列）

`as_req_NR_mw`, `as_req_RD_mw`, `as_req_RU_mw`, `as_req_SR_mw`

- 文档结论：`AS_REQ` 的发布时间**需实测**；若在 D-1 10:00 前可得才可用，未实测前保守不用。

### 2.4 检修汇总（2 列）

`outage_n`, `outage_curtailed_mw`

- 计划检修/停运**提前发布**，原则上可用；但宽表这两列是把 `TRNS_OUTAGE` 的所有记录按小时计数/求和，**没有区分计划/实际/更新版本**，可能混入 D 日事后更新。
- 要作为 D 日特征，需要回到 combined 长表，只取 `AUDIT_TYPE`/`UPD_DATE` 在截止前的计划停运记录。

**⚠️ 合计：1+11+4+2 = 18 列。**

---

## 3. ✅ 截止前可用（13 列）

### 3.1 日历/键（8 列）

`operating_day`, `hour_ending`, `interval_start_local`, `month`, `dom`, `weekday`, `is_weekend`, `is_holiday`

### 3.2 负荷（2 列）

`load_2da_mw`（D-2 18:00 前）、`load_7da_mw`（D-7）

### 3.3 SP15 风光 DAM（3 列）

`solar_dam_mw`, `wind_dam_mw`, `ren_dam_mw`（约 D-1 07:00）

> 衍生：`residual_load_2da = load_2da_mw − ren_dam_mw`，由上面两组合成，截止前可得。生产面板已含该列。

**✅ 合计：8+2+3 = 13 列。**

---

## 4. 一句话总结

- **能用于 D 日预测的，只有**：日历 + `load_2da/7da` + SP15 风光 DAM +（衍生）残余负荷。
- **`load_dam`** 实测 09:03 可得，但只有单日证据，按“条件可用”处理。
- **其余全部**（DA LMP/分量、RT、HASP/RTPD/RTD/actual、AS 价格/采购、SLRS、Outlook）都是 10:00 之后或当日实时，不能做 D 日特征；只能做滞后、复盘或校准。
- **ATC / AS_REQ / outage 汇总** 属于“未实测/口径未拆”，未确认前不要放进 D 日特征。
