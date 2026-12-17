# 西班牙地面集中式光伏配储（Hibridación）MILP 优化模型 — 开发计划（v1.0 基线）

> **仓库与分支规划**：本地 Git 仓库位于 `SolBESS/西班牙地面光伏配储`，关联远程 `https://github.com/hutianyi326/Spain_BTM_MILP.git`，以独立分支 `spain-utility-pv-bess` 维护。  
> **参考来源**：架构与数据校验逻辑参照 `hutianyi326/PV_BESS_Reference`；西班牙政策与数学建模依据 `../西班牙光伏配储md.md`（审阅修订版）。

---

## 一、开发范围（v1.0 基线）

### 1.1 纳入范围（In-Scope）
1. **优化目标**：在给定光伏与储能装机参数下，以**光伏 + 储能联合市场净收益最大化**为目标（仅限电力市场能量收益，不涉及任何财务模型）。
2. **第一版市场范围（v1.0）**：**OMIE 现货套利 + 弃光 / 直流超配削峰回收**（aFRR 辅助服务预留扩展接口，纳入 v2.0）。
3. **双耦合拓扑**：
   - **AC 耦合（交流耦合）**：光伏与储能各自配独立逆变器，在并网点（POI）共享发电接入上限 $P^{\text{POI,gen}}$。
   - **DC 耦合（直流耦合）**：光伏直流侧与储能共直流母线并共用混合逆变器，光伏经 DC/DC 路径直充储能不占用逆变器 AC 出口上限，支持直流超配削峰回收（Clipping Recovery）。
4. **双充电模式**：
   - **纯光伏充电（`pv_only`）**：强制 $P^{\text{POI,dem}}_t \equiv 0$，禁止从电网买电充电。
   - **允许电网充电（`grid_allowed`）**：支持恒定或时变柔性接入买电上限 $P^{\text{POI,dem}}_t$（适配 CNMC 2025/2026 柔性接入新规）。
5. **西班牙市场关键规则**：
   - 支持 **15 分钟（$\Delta t = 0.25\text{ h}$）与 1 小时（$\Delta t = 1.0\text{ h}$）** 时间粒度；
   - 原生支持 **OMIE 真实负电价**（允许主动弃光 $p^{\text{curt}}_t \ge 0$，将限电/禁放标记与电价解耦）；
   - **7% 发电价值税（IVPEE）**：仅对正电价上网收入扣减 $(1 - \tau_{\text{IVPEE}})$，电网买电充电不抵扣 IVPEE，且按表前储能新规豁免过网费（Peajes y Cargos）；
   - 支持可配置的市场交易费 $c_{\text{fee}}$、发电侧接入费 $c_{\text{gen\_toll}}$、1.5% 强制一次调频预留 $\delta_{\text{FCR}}$、边际循环衰减成本 $c_{\text{deg}}$ 与单日等效循环次数上限 $N^{\max}_{\text{cycle}}$。
6. **纯光伏基线与增量收益拆解**：自动计算无储能纯光伏基线收益，输出配储前后对比及收益拆解（直发上网、储能放电、网充支出、税费与衰减成本、弃光/超配回收量）。
7. **求解性能与工程化**：
   - 每时段二元变量由 4 个精简为 2 个（充放互斥 $u^{\text{ch}}_t$ 与 POI 双向互斥 $u^{\text{exp}}_t$）；
   - 默认支持**按月分段滚动求解 + 跨月 SOC 连续衔接**，并支持整段一次性求解模式；
   - 求解后强校验 `LpStatus == Optimal`，支持 HiGHS（默认）与 CBC 自动回退。

### 1.2 明确排除（Out-of-Scope）
- **不包含任何财务模型**：不计算 CAPEX/OPEX、贷款融资、折旧摊销、企业所得税（IS）、NPV、IRR、回收期。
- **不做内层储能定容优化**：储能功率/容量作为给定参数（外层支持批量配置对比）。
- **第一版不含 aFRR 辅助服务**（v2.0 扩展）。
- **不依赖 Excel VBA/宏模板（`.xlsm`）与 Word 报告生成**。

---

## 二、数学模型基线（v1.0：OMIE 现货 + 弃光/超配回收）

### 2.1 目标函数（AC / DC 统一表达）
记正电价税后等效上网电价：
$$\tilde{\lambda}^{\text{DA}}_t = \begin{cases} (1 - \tau_{\text{IVPEE}})\,\lambda^{\text{DA}}_t, & \lambda^{\text{DA}}_t > 0 \\ \lambda^{\text{DA}}_t, & \lambda^{\text{DA}}_t \le 0 \end{cases}$$

最大化优化周期内的市场净收益（€）：
$$\max \sum_{t \in \mathcal{T}} \left[ \left(\tilde{\lambda}^{\text{DA}}_t - c_{\text{fee}} - c_{\text{gen\_toll}}\right) p^{\text{exp}}_t \Delta t - \left(\lambda^{\text{DA}}_t + c_{\text{fee}}\right) p^{\text{grid}\to\text{ch}}_t \Delta t - c_{\text{deg}}\, p^{\text{dis,ac}}_t \Delta t \right]$$

### 2.2 拓扑差异约束
- **AC 耦合**：
  - 光伏平衡（输入 $P^{\text{PV,avail}}_t$ 为逆变器交流可用出力）：$p^{\text{PV}\to\text{grid}}_t + p^{\text{PV}\to\text{ch}}_t + p^{\text{curt}}_t = P^{\text{PV,avail}}_t$
  - 上网总功率：$p^{\text{exp}}_t = p^{\text{PV}\to\text{grid}}_t + p^{\text{dis,ac}}_t \le u^{\text{exp}}_t P^{\text{POI,gen}}$
  - 储能充放功率：$p^{\text{ch,ac}}_t = p^{\text{PV}\to\text{ch}}_t + p^{\text{grid}\to\text{ch}}_t \le u^{\text{ch}}_t P^{\text{BESS,eff}}$，$p^{\text{dis,ac}}_t \le (1 - u^{\text{ch}}_t) P^{\text{BESS,eff}}$
  - SOC 动态：$e_t = e_{t-1} + \left(\eta_{\text{ch}} p^{\text{ch,ac}}_t - \frac{1}{\eta_{\text{dis}}} p^{\text{dis,ac}}_t\right)\Delta t$
- **DC 耦合**：
  - 光伏直流平衡（输入 $P^{\text{PV,dc,avail}}_t$ 为光伏直流可用出力）：$p^{\text{PV}\to\text{inv}}_t + p^{\text{PV}\to\text{ch,dc}}_t + p^{\text{curt,dc}}_t = P^{\text{PV,dc,avail}}_t$
  - 共用混合逆变器 AC 上网功率：$p^{\text{exp}}_t = \eta_{\text{inv}}\, p^{\text{PV}\to\text{inv}}_t + p^{\text{dis,ac}}_t \le u^{\text{exp}}_t \min\left(P^{\text{INV,max}}, P^{\text{POI,gen}}\right)$
  - 储能 DC 侧总充入功率：$p^{\text{ch,dc}}_t = \eta_{\text{dc,pv}}\, p^{\text{PV}\to\text{ch,dc}}_t + \eta_{\text{inv,rect}}\, p^{\text{grid}\to\text{ch}}_t \le u^{\text{ch}}_t P^{\text{BESS,dc,eff}}$
  - 储能交流侧放电功率：$p^{\text{dis,ac}}_t \le (1 - u^{\text{ch}}_t) P^{\text{BESS,ac,eff}}$
  - SOC 动态：$e_t = e_{t-1} + \left(\eta_{\text{batt,ch}}\, p^{\text{ch,dc}}_t - \frac{1}{\eta_{\text{inv}} \eta_{\text{batt,dis}}} p^{\text{dis,ac}}_t\right)\Delta t$
- **通用约束**：
  - POI 买电柔性接入与双向互斥：$p^{\text{grid}\to\text{ch}}_t \le (1 - u^{\text{exp}}_t)\, P^{\text{POI,dem}}_t$（DC 耦合下额外满足 $p^{\text{grid}\to\text{ch}}_t \le P^{\text{INV,max}}$）
  - SOC 安全边界与闭环：$\text{SOC}_{\min} E^{\max} \le e_t \le \text{SOC}_{\max} E^{\max}$，$e_0 = \text{SOC}_{\text{init}} E^{\max}$，$e_T \ge \text{SOC}_{\text{end}} E^{\max}$
  - 单日等效循环上限（可选）：$\sum_{t \in \mathcal{T}_{\text{day}}} p^{\text{dis,ac}}_t \Delta t \le N^{\max}_{\text{cycle}} E^{\max}$

---

## 三、目录结构与模块职责

```text
西班牙地面光伏配储/
├── DEVELOPMENT_PLAN.md          # 本文档：开发范围、基线方案与里程碑
├── README.md                    # 使用指南、输入格式说明与参数字典
├── requirements.txt             # Python 依赖清单
├── run_spain_pv_bess.py         # CLI 入口（--check / 单方案 / 批量方案对比）
├── config/
│   └── default_config.yaml      # 默认参数配置
├── src/
│   ├── data_loader.py           # CSV/Excel 时序加载与 15min/1h 自动解析
│   ├── input_check.py           # 输入完整性、负电价、越界与时间连续性诊断
│   ├── milp_core.py             # AC/DC 双拓扑 MILP 构建、分段滚动求解与状态校验
│   ├── baseline.py              # 无储能纯光伏基线收益计算
│   ├── metrics.py               # 市场收益拆解、循环与弃光/超配回收指标统计
│   └── exporter.py              # 导出 Excel 多工作表底稿与 JSON 汇总
├── tests/
│   └── test_milp_core.py        # 物理守恒、互斥、负电价、AC/DC 与充电模式单元测试
└── data/
    └── sample_input_15min.csv   # 合成 15 分钟测试数据（待用户提供真实数据替换）
```

---

## 四、里程碑计划

| 阶段 | 目标 | 交付物 | 状态 |
|---|---|---|---|
| **M1** | 本地 Git 仓库初始化（`spain-utility-pv-bess`）、开发计划与基础骨架 | `.gitignore`、`requirements.txt`、`DEVELOPMENT_PLAN.md`、`default_config.yaml`、`data_loader.py`、`input_check.py` | 已完成 |
| **M2** | AC/DC 双拓扑 MILP 核心、纯光伏基线与市场收益拆解 | `milp_core.py`、`baseline.py`、`metrics.py` | 已完成 |
| **M3** | CLI 入口、Excel/JSON 导出器与 15 分钟合成示例数据 | `run_spain_pv_bess.py`、`exporter.py`、`data/sample_input_15min.csv` | 已完成 |
| **M4** | 单元测试、4 情景端到端验证、README 文档与 Git 提交 | `tests/test_milp_core.py`、`README.md`、本地独立分支提交 | 已完成 |

> **后续演进（v2.0 预留）**：在 v1.0 经真实西班牙 PV 与 OMIE 数据验收后，可在 `milp_core.py` 中以开关形式扩展 aFRR 双轨辅助服务模块与 PPA 结算结构。
