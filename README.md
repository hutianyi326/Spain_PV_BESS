# 西班牙地面集中式光伏配储（Hibridación）MILP 优化模型 · v1.1

> **仓库地址**：[hutianyi326/Spain_PV_BESS](https://github.com/hutianyi326/Spain_PV_BESS) · **分支**：`spain-utility-pv-bess`  
> **版本状态**：v1.1.2（代码与 24 项回归测试审核通过；待接入真实全年 15 分钟数据完成正式项目验收）

针对西班牙地面集中式光储混合电站（表前 FTM）的 **OMIE 日前能量市场收益优化 MILP 模型**。仅聚焦电力市场物理调度与市场收益核算，不包含财务模型、合同分账或辅助服务（合同分账与 aFRR 规划在 v2.0）。

> 完整数学模型、口径定义与硬性验收标准见 [DEVELOPMENT_PLAN.md](DEVELOPMENT_PLAN.md)（v1.1 基线）。

---

## v1.1 核心能力

- **同源直流光伏输入与三类增量分解**：
  - 统一以组件端未削顶直流出力 `PV_DC_Avail_MW`（$D_t$）作为 AC 耦合、DC 耦合与改造前原站的共同输入。
  - 自动输出改造前原站纯光收益 $R_0$、拟改拓扑无储能收益 $R_1$、拟改拓扑配储联合收益 $R_2$，并拆解为：
    - 储能自身增量 $\Delta R_{\text{BESS}} = R_2 - R_1$（关闭储能严格为 0）
    - 拓扑改造增量 $\Delta R_{\text{Topology}} = R_1 - R_0$
    - 项目整体增量 $\Delta R_{\text{Total}} = R_2 - R_0 = \Delta R_{\text{BESS}} + \Delta R_{\text{Topology}}$
- **双耦合拓扑与双充电模式**：
  - `AC`（交流耦合）：光伏逆变器先限幅 $A_t = \min(\eta_{\text{pv,inv}} D_t, P_{\text{pv,inv}})$，与 PCS 在 POI 共享发电上限。
  - `DC`（直流耦合）：光伏直流与电池共直流母线及共享混合逆变器，电池支路效率按逆变/整流、DC/DC 与电池本体分段核算（每段仅计一次），支持直流超配削峰回收。
  - `pv_only`（纯光伏充电）与 `grid_allowed`（允许电网买电充电，支持许可硬上限与 CNMC 柔性接入时变授权取小）。
- **当地交易日两日滚动优化与整段对照**：
  - 默认 `solve_mode: rolling_2d`（`window_days=2, step_days=1`）：按 `Europe/Madrid` 当地交易日划分窗口（自动兼容 188 / 192 / 196 槽夏令时双日窗口），每步执行首日、过程 SOC 自由衔接；凡窗口覆盖真实终点即施加默认闭环约束 $e_T = e_0 = \text{SOC}_{\min} E_{\text{rated}}$（可用电量为 0），遇极端限电无解自动向前扩窗回溯或回退整段。
  - 可选 `solve_mode: full` 或 `--compare-full`，同步计算全站 $R_2$ 与储能增量 $\Delta R_{\text{BESS}}$ 的滚动偏差 $Gap_{\text{rolling}}$。
- **2026+ RDL 18/2026 税制与端口口径**：
  - 支持 `ivpee_mode`: `reference_year`（默认 2026）、`calendar`（拒绝 2026 年以前时间戳）与 `fixed`。内置 2026 Q1–Q4（6.3% / 0% / 4.9% / 4.2%）、2027（3.5%）、2028+（0%），同步输出税前与税后市场收益。
  - 显式支持 `energy_basis`（`rated_cell_dc` / `usable_cell_dc` / `deliverable_ac`）、`power_basis`（`pcs_ac` / `bus_dc` / `battery_dc`）及 `cycle_side`（`cell_dc` / `ac_export`）。
- **四类弃光回收归因与 §8 硬性验收审计**：
  - 逐时相对 $R_1$ 分离逆变器削顶（$U_1$）、POI 限发（$U_2$）、调度禁送（$U_3$）、经济弃光（$U_4$）与正常光伏移峰（$Y_{\text{shift}}$）。
  - 每次求解自动执行独立物理与求解审计：校验全列有限性（阻断 `NaN`/`Inf`）、由外部功率独立反推电池端口/SOC 递推/上下界/当地日循环、校验 `prob.status` / `prob.sol_status` / HiGHS 及 CBC 原生终止与实测 MIP gap（$\le 0.1\%$）、单次时段覆盖、互斥与 POI 越限 0 时段、闭环差 $\le 10^{-5}$ 及月度/全期收益一致性（$\le \text{€}0.01$）。任一硬指标失败仍导出诊断文件，并由 CLI 返回**非零退出码 `2`**；主解或参考解未通过验收、或滚动回退整段时，滚动偏差字段置空并标明原因。

---

## 快速开始

### 1. 安装依赖

```powershell
python -m pip install -r requirements.txt
```

### 2. 生成示例数据（15 分钟 UTC 时戳）

```powershell
python scripts/generate_sample_data.py
```

### 3. 输入数据校验

```powershell
python run_spain_pv_bess.py --input data/sample_input_15min.csv --check
```

### 4. 运行单情景、Catral 首期配置或 4 情景矩阵验收

```powershell
# 默认配置（AC + grid_allowed + rolling_2d）
python run_spain_pv_bess.py --input data/sample_input_15min.csv

# Catral 试点首期独立配置（4.17 MWp PV / 3.75 MW 原逆变器 / 3.5 MW POI / 3.5 MW & 7 MWh / pv_only）
python run_spain_pv_bess.py --input <catral_15min.csv> --config config/catral_phase1.yaml --compare-full

# 一键运行 4 情景矩阵（AC/DC × pv_only/grid_allowed）并同步做整段滚动偏差对照
python run_spain_pv_bess.py --input data/sample_input_15min.csv --matrix --compare-full
```

### 5. 运行回归测试

```powershell
python -m pytest -v
```

---

## 输入数据格式（CSV / Excel）

| 列名 | 必填 | 单位 | 说明 |
|---|---|---|---|
| `Timestamp` | 是 | ISO-8601 | 时段起点，推荐使用显式 UTC（如 `2026-04-01T00:00:00Z`）或带时区偏移；按 UTC 严格连续校验 |
| `PV_DC_Avail_MW` | 是 | MW DC | 组件端未削顶、未限发的可用直流功率（AC/DC 及原站共用）；若使用旧列 `PV_Avail_MW` 须显式传入 `--confirm-legacy-pv-dc`（或配置 `project.confirm_legacy_pv_dc: true`），否则默认阻断 |
| `DA_Price_EUR_MWh` | 是 | EUR/MWh | OMIE 日前现货电价（支持真实负电价） |
| `POI_Gen_Limit_MW` | 否 | MW AC | 时变外送上限（支持部分限发；超过许可上限自动截断并告警） |
| `POI_Dem_Limit_MW` | 否 | MW AC | 时变柔性购电授权上限（仅 `grid_allowed` 生效，超许可截断并告警） |
| `Curtail_Grid_Flag` | 否 | 0 / 1 | 强制禁送标记（1 表示外送强制为 0，仍允许站内光充） |

---

## 输出说明

结果默认保存至 `output/<项目名>_<时间戳>/`：
- `<情景>_results.xlsx`：包含 `Market_Summary`（三类增量、税前/税后收益、归因与循环）、`Monthly_Summary`、`Acceptance_Audit`（§8 硬性指标校验）、`Rolling_vs_Full` / `Full_Ref_Audit` / `Full_Ref_Window_Log`（启用 `--compare-full` 时）、`Dispatch_Timeseries`、`Solver_Window_Log`（逐窗口求解器日志，含 `active_in_final` 与回溯替代追踪）与 `Config_Parameters`。
- `<情景>_summary.json`：机器可读的完整汇总、审计结果与窗口日志。
- `scenario_matrix_comparison.xlsx`（使用 `--matrix` 时）：4 情景横向对比表。
