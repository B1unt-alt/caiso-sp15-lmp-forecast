# 全数据逐小时宽表 master_wide_hourly.csv.gz

- 行数 25704，日期 2024-01-01 ~ 2026-12-06
- 主键 `operating_day + hour_ending`；一行 = 运行日 × 小时
- 列分组与聚合口径：

## keys/calendar（9 列）

`operating_day`, `hour_ending`, `interval_start_local`, `month`, `dom`, `weekday`, `is_weekend`, `is_holiday`, `is_feature_only`

## DA LMP + components（6 列）

`da_lmp`, `da_energy`, `da_congestion`, `da_loss`, `da_ghg`, `da_rt_spread`

## load（7 列）

`load_dam_mw`, `load_2da_mw`, `load_7da_mw`, `load_rtm_mw`, `load_actual_mw`, `residual_load_dam_mw`, `residual_load_2da_mw`

## renewables（15 列）

`solar_dam_mw`, `wind_dam_mw`, `ren_dam_mw`, `solar_hasp_mw`, `wind_hasp_mw`, `ren_hasp_mw`, `solar_rtpd_mw`, `wind_rtpd_mw`, `ren_rtpd_mw`, `solar_rtd_mw`, `wind_rtd_mw`, `ren_rtd_mw`, `solar_actual_mw`, `wind_actual_mw`, `ren_actual_mw`

## RT LMP（8 列）

`rt_lmp_mean`, `rt_lmp_min`, `rt_lmp_max`, `rt_lmp_std`, `rt_energy_mean`, `rt_congestion_mean`, `rt_loss_mean`, `rt_n`

## ATC（11 列）

`atc_mean_mw`, `atc_min_mw`, `atc_max_mw`, `atc_n`, `atc_CISO_NET_EXPORT_ITC`, `atc_CISO_NET_IMPORT_ITC`, `atc_ELDORADO_ITC`, `atc_IID_SCE_ITC`, `atc_IID_SDGE_ITC`, `atc_PALOVRDE_ITC`, `atc_SYLMAR_AC_ITC`

## outage（2 列）

`outage_n`, `outage_curtailed_mw`

## AS（12 列）

`as_req_NR_mw`, `as_req_RD_mw`, `as_req_RU_mw`, `as_req_SR_mw`, `as_price_NR_usd`, `as_price_RD_usd`, `as_price_RU_usd`, `as_price_SR_usd`, `as_procured_NR_mw`, `as_procured_RD_mw`, `as_procured_RU_mw`, `as_procured_SR_mw`

## SLRS（4 列）

`slrs_export_mw`, `slrs_generation_mw`, `slrs_import_mw`, `slrs_load_mw`

## Outlook（22 列）

`outlook_demand_day_ahead_forecast`, `outlook_demand_hour_ahead_forecast`, `outlook_demand_current_demand`, `outlook_demand_demand_response`, `outlook_netdemand_hour_ahead_forecast`, `outlook_netdemand_current_demand`, `outlook_netdemand_net_demand`, `outlook_netdemand_net_demand_forecast`, `outlook_netdemand_demand_response`, `outlook_fuelsource_solar`, `outlook_fuelsource_wind`, `outlook_fuelsource_geothermal`, `outlook_fuelsource_biomass`, `outlook_fuelsource_biogas`, `outlook_fuelsource_small_hydro`, `outlook_fuelsource_coal`, `outlook_fuelsource_nuclear`, `outlook_fuelsource_natural_gas`, `outlook_fuelsource_large_hydro`, `outlook_fuelsource_batteries`, `outlook_fuelsource_imports`, `outlook_fuelsource_other`

## feature-only 行

- `is_feature_only=1`：加州 13:00 前，下一运行日 DA LMP 尚未出清；这些行只有 load_2da/7da、ren_dam 等已发布特征，`da_lmp`/RT/actual 为空。
- DA LMP 标签分析先筛 `is_feature_only == 0`；预测下一日时用 `is_feature_only == 1` 的行。

## 聚合口径

- `rt_*`：5 分钟 RT LMP 按小时取 mean/min/max/std；`da_rt_spread = da_lmp − rt_lmp_mean`。
- `load_*`：各 vintage 的 `CA ISO-TAC` 合计，按小时取均值；rtm/actual 为 5 分钟聚合。
- `residual_load_dam_mw = load_dam_mw − ren_dam_mw`；`residual_load_2da_mw = load_2da_mw − ren_dam_mw`。两种口径都可在截止前得到（load_dam 约 D-1 09:00 PT）；负值是真实现象，不要截断。
- `solar_*/wind_*/ren_*`：各 vintage 的 SP15 Solar/Wind，按小时取均值。
- `atc_*`：各 `TI_ID` 的 ATC；`atc_mean/min/max/n` 为全部路径汇总；关键路径单列。
- `outage_*`：`n` 为记录数、`curtailed_mw` 为原始 `CURTAILED_OTC_MW` 求和；记录可能重叠，仅作代理。
- `as_*`：`AS_CAISO`；需求取 `LABEL` 含 `Maximum`，价格取清算价，结果取 `RESULT_TYPE=AS_MW`。
- `slrs_*`：`TAC_ZONE_NAME=Caiso_Totals`、`SLRS_TYPE=ALL`，按 `SCHEDULE` 的 MW。
- `outlook_*`：Today's Outlook 5 分钟按小时取均值；`timestamp_local` 无时区，回拨日重复 01:00 会合并。
- `is_holiday` 来自最终面板；缺失填 0。

## 更新方式

- 整表重建：`python scripts/build_master_wide.py`（幂等，会连同历史修订一起刷新）。
- 按天修补：`python scripts/build_master_wide.py --patch-day YYYY-MM-DD`（只替换该日，feature-only 日自动跳过 RT/actual/outlook，结果与整表重建一致）。