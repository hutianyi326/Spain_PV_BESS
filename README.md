# 西班牙地面集中式光伏配储（Hibridación）MILP 优化模型（v1.0）

针对西班牙地面集中式光储混合电站（表前 FTM）的电力市场收益优化 MILP 模型。第一版聚焦 **OMIE 现货套利 + 弃光/直流超配削峰回收**，不涉及财务模型，纯输出电力市场调度与收益拆解。

> 详细开发范围、数学公式基线与里程碑见 [DEVELOPMENT_PLAN.md](DEVELOPMENT_PLAN.md)。

---

## 核心能力

- **双耦合拓扑**：
  - `AC`（交流耦合）：PV 与 BESS 各自配独立逆变器，在并网点（POI）共享发电接入上限 $P^{\text{POI,gen}}$。
  - `DC`（直流耦合）：PV 直流侧与 BESS 共直流母线及混合逆变器，PV 经 DC/DC 路径直充电池不占逆变器交流上限，支持直流超配削峰回收（Clipping Recovery）。
- **双充电模式**：
  - `pv_only`（纯光伏充电）：强制 $P^{\text{POI,dem}}_t = 0$，严禁电网买电充电。
  - `grid_allowed`（允许电网买电充电）：支持常数买电上限或 CNMC 柔性接入时变上限 `POI_Dem_Limit_MW`。
- **西班牙市场机制**：
  - 原生支持 **15 分钟（0.25 h）** 与 **1 小时（1.0 h）** 时间步长；
  - 原生支持 **OMIE 真实负电价**（允许主动经济弃光，将电网限电标记与电价完全解耦）；
  - 精确计提 **7% 发电价值税（IVPEE）**（仅正电价上网计税、网充不抵扣），默认豁免表前储能充电过网费（可配置），支持市场交易费、发电侧接入费、1.5% 强制一次调频预留（FCR）及单日循环上限。
- **纯光伏基线对比**：同步计算无储能纯光伏基线收益，自动输出配储增量收益与弃光/超配削减量。
- **求解加速**：每时段精简为 2 个二元互斥变量，默认采用**按月滚动（含 24 小时前瞻重叠 + 跨月 SOC 衔接）**，并强校验 `Optimal` 状态。

---

## 快速开始

### 1. 安装依赖

```powershell
python -m pip install -r requirements.txt
```

### 2. 生成示例数据（或替换为真实数据）

```powershell
python scripts/generate_sample_data.py
```

### 3. 输入数据校验

```powershell
python run_spain_pv_bess.py --input data/sample_input_15min.csv --check
```

### 4. 运行单情景或 4 情景矩阵对比

```powershell
# 单情景：AC 耦合 + 纯光伏充电
python run_spain_pv_bess.py --input data/sample_input_15min.csv --topology AC --charge-mode pv_only

# 单情景：DC 耦合 + 允许电网买电充电
python run_spain_pv_bess.py --input data/sample_input_15min.csv --topology DC --charge-mode grid_allowed

# 一键运行全部 4 种组合（AC/DC × pv_only/grid_allowed）并生成对比表
python run_spain_pv_bess.py --input data/sample_input_15min.csv --matrix
```

---

## 输入数据格式（CSV / Excel）

| 列名 | 必填 | 单位 | 说明 |
|---|---|---|---|
| `Timestamp` | 是 | datetime | 时间戳（15 分钟或 1 小时连续序列） |
| `PV_Avail_MW` | 是 | MW | 光伏可用出力（`AC` 模式为逆变器交流可用出力；`DC` 模式为组件直流可用出力） |
| `DA_Price_EUR_MWh` | 是 | EUR/MWh | OMIE 日前/现货电价（支持真实负电价） |
| `POI_Dem_Limit_MW` | 否 | MW | 时变柔性买电上限（`grid_allowed` 模式下优先使用，缺省取配置文件常数） |
| `Curtail_Grid_Flag` | 否 | 0 / 1 | 电网强制限电/禁上网标记（1 表示该时段上网功率强制为 0，仍可 PV 充储能） |

---

## 输出说明

结果默认保存至 `output/<项目名>_<时间戳>/`：
- `<情景>_results.xlsx`：包含 `Market_Summary`（市场收益与增量汇总）、`Monthly_Summary`（月度对比）、`PV_Baseline_Summary`（纯光伏基线）、`Dispatch_Timeseries`（逐时段调度明细）与 `Config_Parameters`（完整参数）。
- `<情景>_summary.json`：机器可读的结果摘要。
- `scenario_matrix_comparison.xlsx`（使用 `--matrix` 时）：4 种组合的横向对比表。
