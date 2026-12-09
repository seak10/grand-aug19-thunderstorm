# 03. 展示图逐一解读与脚本对应表

本页展示 **2026-08-19 雷暴演化与单闪结构** 的全部成品图（图 01–08），逐图列出生成脚本、依赖数据与核心物理读数。中文版与英文版成品图分别存放在 [figures/zh/](../figures/zh/) 与 [figures/en/](../figures/en/)；中文版主图已全部通过 [check_figs.py](../scripts/03_plotting_zh/check_figs.py) 自动版面检查（无文字溢出、无卡片遮挡、无空坐标轴）。

---

## 一、图表与脚本速查表

| 编号 | 图表主题 | 中文图 | 英文图 | 中文绘图脚本 | 英文绘图脚本 | 依赖的中间数据 |
|---|---|---|---|---|---|---|
| 图 01 | 四阶段真实地面 `(x, y)` 空间演化 | [图 01](../figures/zh/01_p1_p4_xy_evolution.png) | [EN 01](../figures/en/01_p1_p4_xy_evolution.png) | [make_figs_01_03.py](../scripts/03_plotting_zh/make_figs_01_03.py) | [make_en_01_03.py](../scripts/03_plotting_en/make_en_01_03.py) | 清洗后 155,061 事例 |
| 图 02 | 4 行生命史时间演化曲线 | [图 02](../figures/zh/02_storm_evolution_phases.png) | [EN 02](../figures/en/02_storm_evolution_phases.png) | [make_figs_02_04.py](../scripts/03_plotting_zh/make_figs_02_04.py) | [make_en_02_04.py](../scripts/03_plotting_en/make_en_02_04.py) | 10 分钟时间序列 + 四阶段汇总 |
| 图 03 | 多单体推进轨迹与分阶段高度分布 | [图 03](../figures/zh/03_phase_3d_comparison.png) | [EN 03](../figures/en/03_phase_3d_comparison.png) | [make_figs_01_03.py](../scripts/03_plotting_zh/make_figs_01_03.py) | [make_en_01_03.py](../scripts/03_plotting_en/make_en_01_03.py) | 清洗后事例 + 四阶段汇总 |
| 图 04 | 4 次代表近场闪电四联成像图 | [图 04](../figures/zh/04_representative_flashes_lofar_style.png) | [EN 04](../figures/en/04_representative_flashes_lofar_style.png) | [make_figs_02_04.py](../scripts/03_plotting_zh/make_figs_02_04.py) | [make_en_02_04.py](../scripts/03_plotting_en/make_en_02_04.py) | 清洗后事例 + 4 次代表闪提取 |
| 图 05 | 起爆对齐的单闪生长曲线 | [图 05](../figures/zh/05_flash_growth_curves.png) | [EN 05](../figures/en/05_flash_growth_curves.png) | [make_fig_05.py](../scripts/03_plotting_zh/make_fig_05.py) | [make_en_05.py](../scripts/03_plotting_en/make_en_05.py) | 近场 622 次清晰大闪目录 |
| 图 06 | 4 个地理云区时空散点与物理纵剖面 | [图 06](../figures/zh/06_storm_physical_sections_clusters.png) | [EN 06](../figures/en/06_storm_physical_sections_clusters.png) | [make_fig_06.py](../scripts/03_plotting_zh/make_fig_06.py) | [make_en_06.py](../scripts/03_plotting_en/make_en_06.py) | 清洗后事例（按 4 地理云区拆分） |
| 图 07 | 整场雷暴三维多视角时间演化 | [图 07](../figures/zh/07_storm_3d_multiview.png) | [EN 07](../figures/en/07_storm_3d_multi_angle.png) | [make_fig_07_08_3d.py](../scripts/03_plotting_zh/make_fig_07_08_3d.py) | [make_en_07_08.py](../scripts/03_plotting_en/make_en_07_08.py) | 清洗后事例（四阶段分层抽样约 2.6 万点） |
| 图 08 | 2 次典型近场大闪三维多视角结构 | —（同脚本可出中文版） | [EN 08](../figures/en/08_flash_3d_multi_angle.png) | [make_fig_07_08_3d.py](../scripts/03_plotting_zh/make_fig_07_08_3d.py) | [make_en_07_08.py](../scripts/03_plotting_en/make_en_07_08.py) | 2 次代表近场大闪（`19:52:23`、`21:00:10`） |

---

## 二、逐图展示与物理解读

### 图 01：四个演化阶段的真实地面 `(x, y)` 密度分布

- **对应代码**：[scripts/03_plotting_zh/make_figs_01_03.py](../scripts/03_plotting_zh/make_figs_01_03.py)
- **绘制方式**：采用真实线性地面坐标 `(x, y)`（天线坐标经顺时针旋转 90° 对齐），叠加 `35 / 80 / 120 km` 同心距离圈与阵列位置，角落标注各阶段事例数、距离中位数以及 `< 35 km` 和 `≥ 80 km` 占比。
- **物理看点**：一目了然展示系统从 **P1 西南前驱单体** → **P2 东侧近场主带增强** → **P3 东侧近场核与东南 80–150 km 远场带双核爆发** → **P4 向东南退散** 的空间演变。

![图 01：四阶段真实地面密度演化](../figures/zh/01_p1_p4_xy_evolution.png)

---

### 图 02：雷暴 4 行生命史时间演化

- **对应代码**：[scripts/03_plotting_zh/make_figs_02_04.py](../scripts/03_plotting_zh/make_figs_02_04.py)
- **绘制方式**：按 10 分钟时间桶依次绘制脉冲率与闪电频次、水平距离分布、高度分位与 90% 活跃面积；底部为 UTC、顶部同步标出北京时间，背景阴影区分 P1–P4。
- **物理看点**：标出全过程活动峰值（**907.4 次闪/分钟 @ 22:00 UTC**，**1,631 事例/分钟 @ 21:50 UTC**），并直观呈现 P3 爆发时距离中位数跳升与高度中位数小幅下降的同步关系。

![图 02：4 行生命史时间演化](../figures/zh/02_storm_evolution_phases.png)

---

### 图 03：多单体东南推进轨迹与分阶段高度分布 `P(z)`

- **对应代码**：[scripts/03_plotting_zh/make_figs_01_03.py](../scripts/03_plotting_zh/make_figs_01_03.py)
- **绘制方式**：并置展示主要对流单体的推进路径、四个阶段的归一化高度分布 `P(z)` 以及阶段关键统计柱状图。
- **物理看点**：四个阶段的高度分布均为单峰结构（峰值位于 `5.2–5.8 km`），P3 在 `3.5–4.5 km` 处尾部抬高（结合 [02_cleaning_and_physics.md](02_cleaning_and_physics.md) 的定量分解，主因是东南远场爆发带占比激增）。

![图 03：多单体推进轨迹与四阶段高度分布](../figures/zh/03_phase_3d_comparison.png)

---

### 图 04：4 次代表性近场闪电四联成像图（LOFAR 风格）

- **对应代码**：[scripts/03_plotting_zh/make_figs_02_04.py](../scripts/03_plotting_zh/make_figs_02_04.py)（代表闪电提取统一调用 [storm_data.py](../scripts/02_physics_analysis/storm_data.py) `pick_rep_flashes()`；新旧版本点数对比脚本见 [probe_rep_flash_points.py](../scripts/02_physics_analysis/probe_rep_flash_points.py)）
- **绘制方式**：采用射电闪电成像常用的四联布局，按起爆后相对时间 `Δt` 着色展示水平投影、高度-时间演变与纵剖面，并保留橙色阵列视线箭头，便于直接核查通道延伸方向是否与阵列视线重合。

#### 4 次代表闪电在初版与新版中的点数核对（严格清洗标准）

| 代表闪电 | 起始时刻 (UTC) | 初版点数（≥10 DU） | 新版点数（合并+≥8 DU） | 持续时间 | 起爆高度 `z₀` | 高度跨度 | 中位距离 `ρ` |
|---|---|---:|---:|---:|---:|---|---:|
| ① C 形大拐弯横切 | `20:21:13` | 222 | **267** (+20%) | 700 ms | 5.79 km | 4.93–6.88 km | 30.4 km |
| ② 11 km 三段阶跃横切 | `19:52:23` | 226 | **281** (+24%) | 751 ms | 5.02 km | 3.98–5.89 km | 26.5 km |
| ③ 8 km 细长主干 + 末端分裂 | `21:48:19` | 154 | **153** (−1%) | 339 ms | 6.24 km | 5.21–6.64 km | 23.8 km |
| ④ 12 km 长距离缓降 | `22:16:12` | 183 | **220** (+20%) | 834 ms | 5.85 km | 3.36–6.14 km | 18.9 km |

![图 04：4 次代表性近场闪电四联成像图](../figures/zh/04_representative_flashes_lofar_style.png)

---

### 图 05：起爆时间对齐的单闪生长曲线

- **对应代码**：[scripts/03_plotting_zh/make_fig_05.py](../scripts/03_plotting_zh/make_fig_05.py)
- **绘制方式**：把 622 次近场清晰大闪对齐到各自起爆时刻 `t = 0`，叠加 50 条真实单闪背景细线、P2/P3 全集与**同距离匹配区间（20–35 km）**的中位数曲线和四分位阴影，并绘制 `10 / 20 km/s` 水平等速参考线。
- **物理看点**：同距离匹配后，增强期（P2）与爆发期（P3）的单闪垂直发展 `z(t)` 和水平扩散 `r_horiz(t)` 几乎重合，直观支持“单闪内部生长规律跨阶段保持一致”的结论。

![图 05：起爆对齐的单闪生长曲线](../figures/zh/05_flash_growth_curves.png)

---

### 图 06：4 个真实地理云区时空散点与物理纵剖面

- **对应代码**：[scripts/03_plotting_zh/make_fig_06.py](../scripts/03_plotting_zh/make_fig_06.py)
- **云区划分规则**：
  - **西南独立前驱单体**：`x < 0` 且 `y < −15 km`
  - **东侧近场主核**：`x ≥ 0` 且 `ρ < 45 km`
  - **东侧中距过渡/退散带**：`x ≥ 0` 且 `45 ≤ ρ < 75 km`
  - **东南远场爆发带**：`x ≥ 0` 且 `ρ ≥ 75 km`
- **物理看点**：把混叠在距离-时间图里的四个独立地理云区拆开着色，结合东侧主走廊 `(ρ, z)` 纵剖面与分云团高度分布，直观揭示 P2 近场主核与 P3 东南远场爆发带的接力演化。

![图 06：4 个地理云区时空散点与物理纵剖面](../figures/zh/06_storm_physical_sections_clusters.png)

---

### 图 07：整场雷暴三维多视角时间演化

- **对应代码**：[scripts/03_plotting_zh/make_fig_07_08_3d.py](../scripts/03_plotting_zh/make_fig_07_08_3d.py)
- **绘制方式**：在三维核心范围 `x ∈ [−55, 105] km, y ∈ [−145, 65] km, z ∈ [0.2, 7.3] km` 内对 P1–P4 分层抽样约 26,000 个点（防止早期与消散期被高峰期淹没），按 11 小时演化时间连续着色，以 4 个互补立体视角展现整场雷暴的立体迁移。

![图 07：整场雷暴三维多视角演化](../figures/zh/07_storm_3d_multiview.png)

---

### 图 08：2 次典型近场大闪三维多视角结构（英文成品图）

- **对应代码**：[scripts/03_plotting_en/make_en_07_08.py](../scripts/03_plotting_en/make_en_07_08.py)（中文同逻辑脚本：[scripts/03_plotting_zh/make_fig_07_08_3d.py](../scripts/03_plotting_zh/make_fig_07_08_3d.py)）
- **绘制方式**：选取两次高点数近场大闪（`19:52:23` 281 点阶跃主通道；`21:00:10` 垂直双层结构），各绘 3 个互补立体视角 + 地面投影 + 滑动质心骨架，并用黑边大点标出高精度定位子集（`χ² < 2` 且 `n_du ≥ 12`）。

![图 08：2 次典型近场闪电三维多视角结构](../figures/en/08_flash_3d_multi_angle.png)
