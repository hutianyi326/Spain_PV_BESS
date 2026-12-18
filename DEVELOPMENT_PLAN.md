# 西班牙地面光伏配储（Hibridación）MILP 开发计划 · v1.1

**定稿日期：2026-12-17　｜　状态：v1.1.3 已实现（待接入真实全年 15 分钟数据完成正式项目验收）**

依据 [SolBESS 开发基线与公式审核报告](../SolBESS_开发基线与公式审核.md) 第六至八章。第八章为最终决议，第七章补充计算口径和硬性验收指标。本文描述目标行为，新增选项、配置文件和报表已随 v1.1.x 交付。

仓库 [Spain_PV_BESS](https://github.com/hutianyi326/Spain_PV_BESS.git) · 分支 `spain-utility-pv-bess` · 架构参考 `hutianyi326/PV_BESS_Reference`。项目背景见 [Catral 试点整理](../solBESS_Catral试点项目_内容整理.md) 和[政策与建模指南](../西班牙光伏配储md.md)。

## 一、范围与默认配置

给定光伏和储能装机，最大化全站 OMIE 日前能量市场净收益。覆盖 AC/DC 耦合、仅光充/允许网充、负电价、经济弃光、部分限发、禁送与削顶回收。支持单方案和四情景矩阵。分别量化电池调度、拓扑变化和整体改造的贡献。滚动模式使用已知窗口价格和出力，结果属于模拟收益。

| 项目 | v1.1 基线 |
|---|---|
| 时间 | 15 分钟为正式验收粒度，1 小时用于近似分析。UTC 校验，`Europe/Madrid` 分日、分月和确定税期 |
| 求解 | `solve_mode: rolling_2d`，`window_days: 2`，`step_days: 1`，`window_terminal_policy: free` |
| 对照 | 可单独使用 `solve_mode: full`。`--compare-full` 默认关闭，正式验收开启，比较全站和储能两种收益偏差 |
| 库存 | 默认期初与真实期末均为最低运行 SOC。开放期末为可选情景，单列库存变化 |
| 税制 | `ivpee_mode: reference_year`，`reference_year: 2026`。只测算 2026 年及以后税制，可输入更早的历史气象和价格 |
| 求解器 | HiGHS 优先，CBC 可回退。两者执行同一验收标准，记录实际后端与回退原因 |

**Catral 首期**拟新增 `config/catral_phase1.yaml`。原站 4.17 MWp、光伏逆变器 3.75 MW AC、发电许可 3.5 MW。储能 `power_basis: pcs_ac`、3.5 MW，`energy_basis: rated_cell_dc`、7 MWh，`pv_only`，购电上限为零。7 MWh 暂按电芯额定值处理，若技术协议确认交流保证交付量，切换为 `deliverable_ac`。接线与效率按设备资料核定。14 MWh 扩容和网充须另建获批情景。

**范围边界。** v1.1 不做内层定容、合同分账、aFRR、PPA、资本开支、融资、NPV/IRR 或宏模板。v2.0 再做独立合同后处理（电池可分配边际收益为 solBESS 80%、SPV 20%）及 aFRR 跨零与连续调用场景。全站调度目标不扣内部光充转移款。

## 二、输入、测点与时间轴

### 2.1 数据契约

| 输入 | 单位与约束 |
|---|---|
| `Timestamp` | 时段起点。明确 UTC 或可唯一转换到 UTC 的时区与偏移；当地回拨重复时刻须能区分 |
| $D_t$（建议列 `PV_DC_Avail_MW`） | 组件端未削顶、未限发的可用直流功率，MW DC，非负。AC/DC 及原站共用 |
| `DA_Price_EUR_MWh` | $\lambda_t$，€/MWh，保留负价 |
| `POI_Gen_Limit_MW`、`POI_Dem_Limit_MW` | 可选时变外送、购电授权上限，MW AC，非负。缺列回退规则见第 3.2 节 |
| `Curtail_Grid_Flag` | 可选 $F_t\in\{0,1\}$，缺省 0。1 表示禁止外送，仍允许站内光充；购电另按授权控制 |

旧列 `PV_Avail_MW` 仅在已明确为未削顶直流数据时可映射为 $D_t$。禁止将同一列在不同情景中分别解释为 AC 和 DC。只有逆变器后或 POI 实发数据时，不得推断已损失的削顶量用于拓扑比选。

按 UTC 严格递增且连续校验，拒绝重复、缺行、非数值、无穷值和无法消歧的时间戳。$\Delta t$ 取 0.25 或 1 h，按 UTC 实际间隔核验。当地交易日集合记为 $\mathcal T_d$，作为日循环、滚动执行和日期归属的共同依据。

### 2.2 额定能量与效率

功率用 MW，电量用 MWh，SOC 用标幺值。$e_t$ 为时段结束时电芯储能，$E$ 表示电芯额定能量 $E_{\rm rated}$。设 $w=SOC_{\max}-SOC_{\min}>0$，$\eta_{out}$ 为从电芯储能至约定 AC 交付点的总放电效率。

$$
E=\begin{cases}
E_{input} & \text{rated\_cell\_dc}\\
E_{input}/w & \text{usable\_cell\_dc}\\
E_{input}/(w\eta_{out}) & \text{deliverable\_ac}
\end{cases}
\qquad E_{usable}=wE.
$$

`energy_basis` 指定上式分支。校验 $0\le SOC_{\min}<SOC_{\max}\le1$，各单向效率在 $(0,1]$。例：若 $E=7$、$w=0.8$、$\eta_{out}=0.92$，则可交付 5.152 MWh AC。若输入本身为 7 MWh AC，反算后应能交付 7 MWh AC。

`power_basis` 必须说明功率所在端口。`pcs_ac` 在交流端约束。DC 方案分别记录电池 DC/DC 的测点与双向额定值、共享逆变器交流限额。不同端口的额定值先按功率方向折算，不能直接套用同一数值。若配置功率裕度 $\delta$，对应设备有效限额为 $(1-\delta)P_{rated}$，每台设备只扣一次。费率、FCR 裕度及适用依据随情景输出；1.5% 仅作有依据的项目参数或敏感性假设。

## 三、物理模型与互斥约束

以下各式按时段 $t$ 施加，局部省略下标。连续功率均非负。$x$ 为光伏直送 AC，$y$ 为光伏充电分流（AC 拓扑在交流母线，DC 拓扑在直流母线），$c$ 为该母线未利用光伏，$m$ 为 POI 购电，$d$ 为储能 AC 放电，$s=x+d$ 为 POI 外送。$C$ 为电芯储能增加速率，$B$ 为电芯储能减少速率。每时段最多两个二元变量，$u$ 控制充放方向，$v$ 控制 POI 方向。

### 3.1 AC 与 DC 能量路径

**AC 耦合。** 光伏逆变器和 PCS 独立。$A$ 为逆变器后、POI 限制前的交流可用功率，$\bar P_{ch}^{ac},\bar P_{dis}^{ac}$ 为 PCS 有效交流限额。

$$
\begin{aligned}
A&=\min(\eta_{pv,inv}D,P_{pv,inv}), &x+y+c&=A,\\
y+m&\le u\bar P_{ch}^{ac}, & d&\le(1-u)\bar P_{dis}^{ac},\\
C&=\eta_{ch}^{ac}(y+m), &B&=d/\eta_{dis}^{ac}.
\end{aligned}
$$

$\eta_{ch}^{ac},\eta_{dis}^{ac}$ 已含 PCS 与电池单向损耗，$\eta_{out}=\eta_{dis}^{ac}$。逆变器前削顶无法进入 AC 电池；POI 限发余量可光充。

**DC 耦合。** 采用共直流母线、双向电池 DC/DC、共享逆变器。$z$ 为光伏送逆变器的直流功率，$a,b$ 为电池支路在公共直流母线吸收、送出的功率。$\eta_r,\eta_i$ 为整流、逆变效率，$\eta_{dc}^{+/-}$ 为 DC/DC 充放效率，$\eta_b^{+/-}$ 为电池本体充放效率。各段仅计一次。

$$
\begin{aligned}
z+y+c&=D, &x&=\eta_i z,\\
a&=y+\eta_r m, &b&=d/\eta_i,\\
a&\le u\bar P_{ch}^{bus}, &b&\le(1-u)\bar P_{dis}^{bus},\\
C&=\eta_b^+\eta_{dc}^+a, & B&=b/(\eta_{dc}^-\eta_b^-).
\end{aligned}
$$

$\eta_{out}=\eta_b^-\eta_{dc}^-\eta_i$。若额定值位于 DC/DC 电池端，充电约束作用于 $\eta_{dc}^+a$，放电约束作用于 $b/\eta_{dc}^-$。若电池支路以 AC 等值额定，按同一交付点折算（如放电 $d\le(1-u)\bar P_{dis}^{ac}$，充电按整流路径 $a\le u\eta_r\bar P_{ch}^{ac}$）。光充 $y$ 不经过共享逆变器；设备有独立光伏变换级时，按实际接线单列其效率，避免与电池 DC/DC 重复。

### 3.2 许可、时变授权与设备上限

$$
G_t=(1-F_t)\min(P^{POI,gen},L_t^{gen}),\qquad
M_t=\begin{cases}
0 & \text{pv\_only}\\
\min(P^{POI,dem},L_t^{dem}) & \text{grid\_allowed}.
\end{cases}
$$

$L_t^{gen}$ 缺列取发电许可；$L_t^{dem}$ 缺列取配置的默认购电限额。购电许可硬上限与缺列默认值分开保存，无许可不得网充。超过许可的时变值截断并告警。设 $I^+,I^-$ 为共享逆变器外送、整流 AC 限额，对称设备均取 $P^{INV,shared}$。

$$
(\bar G_t,\bar M_t)=
\begin{cases}
(G_t,M_t)&\text{AC}\\
(\min(G_t,I^+),\min(M_t,I^-))&\text{DC}
\end{cases}
\qquad
s_t=x_t+d_t\le v_t\bar G_t,\quad m_t\le(1-v_t)\bar M_t.
$$

设备约束与上述 POI 约束同时生效。允许光伏和购电共同充电；禁止同段充放及同段购售。禁送时 $x=d=0$。

### 3.3 SOC 与日循环

$$
e_t=e_{t-1}+(C_t-B_t)\Delta t,\qquad
SOC_{\min}E\le e_t\le SOC_{\max}E.
$$

默认 $e_0=e_T=SOC_{\min}E$，可用库存为零，电芯仍有最低运行电量。开放期末模式取消真实终值等式，保留安全边界，披露 $e_0,e_T,\Delta E=e_T-e_0$ 及库存估值假设。

$$
Q_d=\sum_{t\in\mathcal T_d}
\begin{cases}
B_t\Delta t & \text{cell\_dc}\\
d_t\Delta t & \text{ac\_export}
\end{cases}
\qquad N_d=Q_d/E_{ref},\qquad Q_d\le N_{\max}E_{ref}.
$$

日上限可关闭。电芯口径 $B_t=d_t/\eta_{out}$，分母按合同选额定 $E$ 或可用 $wE$。交流口径明确约定 AC 参考电量，按完整可用窗口计时取 $wE\eta_{out}$。限制与报表使用相同测点和分母。关闭储能时固定所有充放功率为零，跳过零容量除法。

## 四、市场目标与税制

### 4.1 税期映射

以当地交付时刻确定季度 $q_t$。`calendar` 采用实际交付年份，遇 2026 年以前时间戳须阻断并提示切换模式。`reference_year` 保留原序列的当地季度，统一映射至指定参考年（默认 2026，最早 2026），不改变时间轴。`fixed` 使用显式指定的固定系数。缺失或未覆盖的配置不得静默回退。

| 内置税表 | 2026 Q1 | 2026 Q2 | 2026 Q3 | 2026 Q4 | 2027 | 2028 起 |
|---|---:|---:|---:|---:|---:|---:|
| 应税收入边际系数 $k_t$ | 6.3% | 0% | 4.9% | 4.2% | 3.5% | 0% |

按审核报告采用 [RDL 18/2026 第 14–15 条](https://www.boe.es/buscar/act.php?id=BOE-A-2026-14112#a14) 与 [Ley 15/2012 第 8 条](https://www.boe.es/buscar/act.php?id=BOE-A-2012-15649#a8)。2026 年系数已包含季度税基减计，不能再乘一次 7%。不内置更早年份税表。报表列明输入日期、税制模式、参考年或固定值和各时段实际系数。

### 4.2 统一目标函数

$f_t^s,f_t^b$ 为卖、买交易费，$g_t$ 为发电接入费，$h_t$ 为网充附加费，$c_{deg}$ 按 AC 放电吞吐计，均为 €/MWh。按审核报告的正价简化情景，计税收入速率 $b_t^{tax}=\max(\lambda_t,0)s_t$。负价及网充再放电的最终税务归属需由项目确认。

$$
\begin{aligned}
r_t^{pre}&=\big[(\lambda_t-f_t^s-g_t)s_t-(\lambda_t+f_t^b+h_t)m_t-c_{deg}d_t\big]\Delta t,\\
Tax_t&=k_t b_t^{tax}\Delta t,\qquad r_t=r_t^{pre}-Tax_t,\\
\max\quad &\sum_{t\in W}r_t .
\end{aligned}
$$

$W$ 为当前窗口或全期。价格与税率已知，目标线性。基线、优化、报表共用定价函数。税前和税后按同一调度分别汇总，另列毛收入、购电成本、各项税费与衰减成本。负价购电可产生负成本。光充的机会成本已体现在直售减少中。

## 五、滚动求解与整段对照

1. `rolling_2d` 每次选择当地交易日 $d$ 与 $d+1$ 的可用时段，先求解整个窗口，只提交首日结果，将执行末态传至下窗。最后一窗按输入终点截断。不得重复结算次日前瞻时段。
2. 普通双日窗口为 192 段，跨春季、秋季切换分别为 188、196 段（47、49 小时）。首个交易日分别可能有 92、96、100 段。按日期切片，禁止固定取 192 行或前进 96 行。
3. 中间窗口默认 `free`，不设日末目标。预留 `salvage_value`（目标加 $v_k^{terminal}e_{end,k}$）与 `target_soc` 接口，虚拟残值不入账。任何覆盖真实终点的窗口（`win_end == T`）均优先执行第 3.3 节真实终值规则，包含倒数第二天开始的窗口。
4. 若先前决策使末段不可行，向前扩窗重算并替换受影响的执行记录，必要时回退 `full`。记录原窗口、原因、替换范围和最终模式。整段仍不可行则报告失败。整段回退的结果须标识，不能据此宣称滚动策略无偏差。
5. `full` 在相同输入、设备、税制和首尾条件下一次求解全期。`--compare-full` 额外运行整段对照，分别以 $X=R_2$ 和 $X=\Delta R_{BESS}$ 计算

$$
\Delta X_{gap}=X_{full}-X_{rolling},\qquad
Gap_{rolling}(X)=\frac{\Delta X_{gap}}{|X_{full}|}\times100\%.
$$

分母接近零时百分比记为空，仅报欧元差额。整段参考解若未达验收标准，标明状态并停止最优性比较。滚动收益差与求解器 MIP gap 分列；各窗达标不代表全年全局最优。

## 六、基线、归因与报表

### 6.1 统一反事实与三类增量

各方案共用 $D_t$、价格、时变授权与结算规则。原站保留自身设备参数。对任一无储能拓扑，先求可外送功率 $H_t$，再按净售电单价 $\pi_t$ 判断是否经济弃光。

$$
H_t=\begin{cases}
\min(A_t,G_t)&\text{AC}\\
\min(\eta_iD_t,I^+,G_t)&\text{DC}
\end{cases}
\quad
\pi_t=\lambda_t-f_t^s-g_t-k_t\max(\lambda_t,0),\qquad
s_t^0=H_t\mathbf 1_{\{\pi_t\ge0\}}.
$$

允许经济弃光时，零净价统一优先直送作为无储能对照；关闭经济弃光时取 $s_t^0=H_t$，联合模型须满足 $x_t+Y_t\ge H_t$（$Y_t$ 定义见第 6.2 节），允许将可直售光伏转入电池。纯光伏收益为 $\sum_t\pi_t s_t^0\Delta t$。

| 输出 | 定义 |
|---|---|
| $R_0$ | 改造前原站纯光伏收益，所有拟改方案共用 |
| $R_1$ | 拟改拓扑及设备保持不变、关闭储能的收益 |
| $R_2$ | 拟改拓扑开启储能后的全站收益，仅累计执行时段 |

$$
\Delta R_{BESS}=R_2-R_1,\qquad
\Delta R_{Topology}=R_1-R_0,\qquad
\Delta R_{Total}=R_2-R_0=\Delta R_{BESS}+\Delta R_{Topology}.
$$

按月及全期输出税前、税后两套结果。关闭储能要求 $\Delta R_{BESS}=0$；若改造改变逆变器，$\Delta R_{Total}$ 仍可非零。跨拓扑比选使用共同原站基线。

### 6.2 四类弃光回收与净注入

逐时相对 $R_1$ 的物理调度归因。保留原始测点，统一交流等值后比较。令 $\eta_p$ 为当前拓扑的光伏直送逆变效率，$P_i$ 为其出口额定值。定义逐级可用功率

$$
V_0=\eta_pD,\quad V_1=\min(V_0,P_i),\quad
V_2=\min(V_1,P^{POI,gen},L^{gen}),\quad
V_3=(1-F)V_2,\quad V_4=s^0.
$$

$K_j=V_{j-1}-V_j$ 依次为逆变器削顶、POI 限发、调度禁送和经济弃光的无储能潜在量。光充分流的交流等值 $Y$ 在 AC 取 $y$，在 DC 取 $\eta_i y$。采用固定顺序分配，AC 的逆变器前削顶不可回收，故取 $K'_1=0$；其余可达项取 $K'_j=K_j$。

$$
U_j=\min\left(K'_j,\max\left(0,Y-\sum_{\ell<j}U_\ell\right)\right),\qquad
Y_{shift}=Y-\sum_{j=1}^{4}U_j.
$$

上述分配仅用于求解后统计，不作为优化目标。各 $U_j$ 为按基线归因的回收功率，$Y_{shift}$ 为正常光伏移峰。乘 $\Delta t$ 后按类汇总。另列实际弃光净减少功率 $(V_0-s^0)-(V_0-x-Y)$，如储能放电挤占光伏外送，须披露新增弃光，避免把分流量等同于净减弃量。

$$
\Delta E_{export}=\sum_t(s_t-s_t^0)\Delta t,\qquad
\Delta E_{net}=\Delta E_{export}-\sum_t m_t\Delta t.
$$

单列网充电量、库存变化、充放电及各变换环节损耗。按实际测点计算电池路径损耗 $\sum_t[(y_t+m_t-C_t)+(B_t-d_t)]\Delta t$，DC 的 $y_t$ 使用实际直流输入。光伏直送逆变损耗另列，不能用交流等值分流量替代物理输入核算损耗。

## 七、模块交付与版本计划

v1.0 已完成项目骨架、双拓扑模型、CLI、合成示例和初始测试。以下 **v1.1 全部交付项已完成实现（当前版本 v1.1.3）**，`README.md` 与默认配置已同步更新（全年真实数据核验待实测序列到位后执行）。

| 阶段 | 涉及文件 | 交付内容 |
|---|---|---|
| M1 数据和配置 | `config/default_config.yaml`、`config/catral_phase1.yaml`、`src/data_loader.py`、`src/input_check.py` | 统一直流源、设备参数、税制、许可、时区及 Catral 首期 |
| M2 数学模型 | `src/baseline.py`、`src/milp_core.py` | 统一定价、两套纯光基线、物理约束、两日滚动与回溯 |
| M3 报表与命令行 | `src/metrics.py`、`src/exporter.py`、`run_spain_pv_bess.py` | 保留 `--check`、单情景与 `--matrix`，新增 `--compare-full`；Excel/JSON 输出逐时调度、月度及全期汇总、归因、参数与求解日志 |
| M4 验收 | `tests/`、`scripts/generate_sample_data.py`、`README.md` | 合成回归、四情景端到端、全年真实数据核验及使用文档 |

## 八、自动化验收与发布条件

逐窗口校验 `prob.status`、`prob.sol_status`、原生终止原因和实际 MIP gap。记录后端、窗口起止、执行范围、状态、耗时、回溯和回退日志。仅有超时可行解不得标为最优；无法获取所需证明时标记未验证。除窗口级检查外，对拼接后的执行序列独立复算。

| 硬性指标 | 通过条件 |
|---|---:|
| 求解器实际 MIP 相对间隙 | ≤ 0.1% |
| 最大 SOC 递推绝对残差 | ≤ 0.00001 MWh |
| 最大功率平衡绝对残差 | ≤ 0.00001 MW |
| 同时充放电、同时购售电、POI 越限 | 各 0 个时段 |
| 默认闭环首尾电量绝对差 | ≤ 0.00001 MWh |
| 执行时段重算收益与报表差额绝对值 | ≤ €0.01 |

互斥和越限统一使用功率数值容差。采用未舍入数据对账，禁止简单累加重叠窗口目标。任何硬性指标不满足均不通过验收。

**必测场景**

- AC/DC × 两种充电模式，零储能、相同及不同逆变器、削顶与部分限发叠加、禁送、超许可截断告警、仅光充下传入正购电额度。检查三类增量恒等式与四类归因不重复。
- 负价期末、跨月无光、末段连续禁放、倒数第二日覆盖真实终点、开放库存和回溯替换。检查 SOC 连续、无重复结算。
- 三种能量口径和双向功率测点、完整运行窗口充放、两种循环口径、AC/DC 分段效率与损耗守恒。
- 2026 季度和跨年切换、历史序列映射参考年、固定覆盖、早于 2026 年的日历模式拒绝。检查基线、优化与报表同价。
- 当地首日 92/96/100 段、双日 188/192/196 段，UTC 缺行、重复和回拨消歧。每个输入时段恰好执行一次。
- 模拟超时可行、求解器回退及整段对照分母近零。正式验收使用同源全年 15 分钟数据，先核对原站实绩，再开启 `--compare-full` 报告两类偏差。真实数据未齐前仅标记开发验证状态。
