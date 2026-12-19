# 基于 GenerativeQC 的反应特化编译型泛函与极速复合 DFT 技术方案（Design RFC）

> **Historical Archive Notice**: This Design RFC preserves the original **Stage-I** scoping document (2026-12-04). For the final frozen **GQC-Rxn-3c (v1.3)** 16-parameter specification and benchmark archive, see [`README.md`](../README.md) and [`manifests/v13/`](../manifests/v13/).

> **来源文档**：Feishu Doc `EUuvdixYzokXaZxvrDtc73InnlQ`（v1.0 · 2026-12-04）  
> **实验仓库**：`njzjz/gqc-rxn`（本地路径 `~/codes/gqc-rxn`）  
> **主仓底座**：`GenerativeQC`（`arXiv:2611.24744`，`~/codes/qc`）与 `xTBloom`（`~/codes/xtbloom`）

> **核心立项决策（Design RFC · 2026-12-04）**  
> 终止从零手写简化紧束缚（TB）模型的探索（前序仓库 `njzjz/VARTB` 已只读归档），全面转向依托本组 **GenerativeQC**（`~/codes/qc`）与 **xTBloom**（`~/codes/xtbloom`）构建**面向化学反应的编译型新泛函与极速复合 DFT**。采用**两阶段门禁递进路线**：第一阶段推出 **GQC-Rxn-3c**（范围分离精确交换 + 紧凑极化基组 + 已审计 mGGA/B97 展开 + D4/gCP）；第二阶段仅在开壳层/拉伸断键残差超标时，通过 `integral.expr.Graph` 编译生成抗自相互作用误差（SIE）的物理约束有理泛函 **GQC-Rxn-XC**。

| 属性 | 内容 |
| --- | --- |
| **文档类型** | 技术架构与执行设计（Design RFC） |
| **版本与状态** | v1.0 · 2026-12-04 |
| **核心软件底座** | `GenerativeQC`（`~/codes/qc`，CUDA Direct/DF/COSX + MethodIR + TensorIR） |
| **对比与速度基线** | `xTBloom` v0.2+（GFN1/2）、`g-xTB`、`r2SCAN-3c`、`ωB97M-V/def2-TZVPD` |
| **目标硬件环境** | Slurm 调度 NVIDIA RTX 5090（`sm_120`）/ H100（`sm_90`），CUDA 12.9+ |
| **前序证据窗口** | `GenerativeQC` 2026-11 基准；`njzjz/VARTB` 归档复盘（2026-12-04） |

---

## 1. 背景、实证差距与前序复盘

### 1.1 化学反应电子结构计算的精度—速度断层

在有机合成机理、自由基反应、质子/氢转移及催化反应网络搜索中，现有方法在**反应能垒精度**、**过渡态（TS）势能面光滑性**与**计算吞吐量**之间存在明显断层：

- **通用半经验方法已被头部工作逼近物理上限，但难反应精度仍不足**：`g-xTB`（自适应 `q-vSZP` 基组、范围分离近似交换与四阶电荷涨落）在 GMTKN55 上 WTMAD-2 约 $9.3\ \text{kcal/mol}$，`aTB` 亦已覆盖全周期表与 BH9；半经验在协同重排、电荷转移过渡态与自由基开壳层反应上仍有 $4\text{--}8\ \text{kcal/mol}$ 的系统偏差。
- **现有低成本复合纯泛函（如 `r2SCAN-3c`）受困于自相互作用误差（SIE）**：`r2SCAN-3c`（`def2-mTZVPP` + D4 + gCP）不含精确交换（$c_x = 0$），在拉伸共价键与离域过渡态（SN2、HAT、质子转移）中系统性低估能垒 $3\text{--}7\ \text{kcal/mol}$。
- **高精范围分离杂化泛函（如 `ωB97M-V/def2-TZVPD`）代价高昂**：主族能垒 MAE 约 $1.5\ \text{kcal/mol}$，但三 zeta 弥散基组下的精确交换与非局域关联使单点能量+力（E+F）耗时高出 1–2 个数量级。
- **黑盒机器学习泛函（如 DM21、Skala 类）工程落地受限**：SCF 内调用大型神经网络引入高推理开销与网格噪声，二阶导数（核 Hessian / CPKS）易出现非物理振荡。

### 1.2 前序探索 VARTB 的归档证据与反面教训

前序归档仓库 `njzjz/VARTB`（Commit `172e645`，195 次提交，约 5 万行代码）提供三条架构硬约束：

1. **简化哈密顿量无法表征化学断键**：37 参数单高斯价层 TB 在 Transition1x `rxn2394` 过渡态误差达 $-151.18\ \text{kcal/mol}$（将 $+134.96\ \text{kcal/mol}$ 正能垒算成 $-16.23\ \text{kcal/mol}$ 势阱），重拟合后恶化至 $-180.08\ \text{kcal/mol}$。
2. **稠密轨道 Hessian 锁死分子规模**：构造 $d \times d$ 占据—虚轨道稠密矩阵（`VARIATIONAL_DIMENSION_CAP = 256`），12 原子苯（$d = 450$）即拒算，10 构型 12 步 BFGS 耗时 $664\ \text{s}$。
3. **脱离误差量级的数值门禁导致管线自锁**：对 DFT 参考设定 $2 \times 10^{-6}\ \text{Eh/bohr}$ 网格力差上限，导致整条反应轨迹被拒。

### 1.3 GenerativeQC 提供的独特护城河

- **编译器自动生成导数与原生 CUDA 内核**：`python/generativeqc_compiler` 具备 `integral.expr.Graph`、`TensorIR` 自动微分、驻点梯度与 `implicit_response`（CPKS / HVP）。
- **生产级高速混合/范围分离与复合方法底座**：原生 CUDA Direct/DF 积分、`cuda_cosx` 链式球面交换（含解析导数）、`wb97m-v`（含力与 Hessian）、`VV10/rVV10`、`D3/D4`、`gCP` 与 `r2scan-3c`。
- **自产耦合簇金标准能量与解析力**：GPU `DF-CCSD(T)/CBS` 能量与全笛卡尔解析力（C1–C7 体系）。

---

## 2. 目标、非目标与核心不变量

### 2.1 量化交付目标（Goals）

- **反应能垒与热化学精度**：独立盲测 BH9（449 反应）能垒 MAE $\le 1.8\ \text{kcal/mol}$；GMTKN55 能垒子集（BH76、BHPERI、PX13、WCPT18、INV24、BHDIV10）与三 zeta RSH 差距 $\le 0.4\ \text{kcal/mol}$。
- **反应路径力与过渡态几何保真度**：留出路径与自产 `DF-CCSD(T)/CBS` 锚点路径核力 RMSE $\le 0.0025\ \text{Eh/bohr}$；过渡态鞍点优化收敛且经解析 Hessian / HVP 验证具备唯一虚频的比例 $\ge 95\%$。
- **GPU 端到端吞吐量**：单张 RTX 5090 上，30–100 原子单点 E+F 较 `ωB97M-V/def2-TZVPD` 提速 $15\times\text{--}50\times$，全程零 Python 运行时回调。
- **SCF 鲁棒性**：覆盖闭壳层（RKS）与开壳层/破缺对称（UKS）反应测试集，默认 SCF 策略收敛率 $\ge 99.5\%$。

### 2.2 明确非目标（Non-Goals）

- 不在 `gqc-rxn` 中另起炉灶编写独立积分、网格或 SCF 运行时。
- 不在 SCF 循环内引入黑盒神经网络推理。
- 一期不覆盖强关联多参考过渡金属催化与周期性晶胞；一期元素聚焦 11 个主族核心元素：`H, B, C, N, O, F, Si, P, S, Cl, Br`。

### 2.3 架构与物理不变量（Invariants）

1. **编译同一性不变量**：扩展构建候选与内置 AOT 方法共享完全一致的规范化 `MethodIR.identity`（使用精确有理数 `Fraction` / 十进制字面量）。
2. **变分与导数自洽不变量**：解析核力严格等于自洽能量泛函（含网格权重、COSX/DF 辅助基、gCP/色散项）对核坐标的全导数，有限差分按理论阶收敛。
3. **精确物理边界不变量**：半局域增强因子满足非负性、均匀电子气极限（UEG）、Lieb–Oxford 有界性、零密度光滑可微（无硬阈值 `clip` 折角）及单电子同自旋零关联。
4. **反应族隔离防泄漏不变量**：按原子映射后的反应中心键变化拓扑（Reaction Family）与底物骨架分组切分；逆反应、同系物取代、IRC 相邻帧与不同自旋态严禁跨集拆分。

---

## 3. 备选路线对比与架构取舍

| 候选路线 | 核心机制 | 预期精度与吞吐 | 风险 | 结论 |
| --- | --- | --- | --- | --- |
| 备选 1：自研纯物理紧束缚 TB | 最小/极化基近似积分 + 经验排斥 | 毫秒级，难反应误差 $>4\ \text{kcal/mol}$ | 极高 | 淘汰（`VARTB` 已证伪） |
| 备选 2：xTBloom 可微神经 TB | GFN2 + 等变 GNN 环境参数 | 亚毫秒—毫秒，跨电荷/基组受限 | 中高 | 暂缓为二期互补 |
| 备选 3：黑盒神经网络 XC | 网格点 MLP 预测 $\epsilon_{xc}$ | 三 zeta 更慢，TS Hessian 易振荡 | 高 | 淘汰 |
| **本方案（路线 A）** | Stage 1 `GQC-Rxn-3c` + 条件门禁 Stage 2 `GQC-Rxn-XC` | MAE $\le 1.8\ \text{kcal/mol}$，较 TZ RSH 提速 $15\text{--}50\times$，100% 原生 CUDA | 可控 | **采纳** |

---

## 4. 总体架构与两阶段方法设计

```mermaid
flowchart LR
    subgraph DataTrain["1. 数据与两步训练层 (gqc-rxn)"]
        DS["反应族零泄漏数据集<br/>BH9 / GMTKN55 / W4-17 / S66x8 / RSE43 / SIE4x4"]
        CC["自产 GPU DF-CCSD(T)/CBS<br/>GQC-Rxn-CC300 (E + F)"]
        StepA["Step A: 固定密度<br/>有界岭回归秒级预筛"]
        StepB["Step B: GPU 批量 SCF<br/>+ 伴随 CPKS 力微调"]
        DS --> StepA
        CC --> StepA
        StepA --> StepB
    end

    subgraph MethodDef["2. 两阶段门禁方法定义层"]
        S1["Stage 1: GQC-Rxn-3c<br/>def2-mSVP/mTZVPP + RSH (COSX/DF)<br/>+ 已审计 mGGA + D4/rVV10 + gCP/SRB"]
        Gate{"残差门禁<br/>RSE43/SIE4x4/BH76<br/>MAE > 2.0 kcal/mol?"}
        S2["Stage 2: GQC-Rxn-XC<br/>integral.expr.Graph<br/>物理约束 Padé 抗 SIE 泛函"]
        S1 --> Gate
        Gate -- "否：直接冻结" --> IR["规范化 MethodIR / AOT 注册"]
        Gate -- "是：启动 Stage 2" --> S2
        S2 --> IR
    end

    subgraph Exec["3. 编译与执行层 (GenerativeQC)"]
        CUDA["原生 CUDA RKS/UKS/CPKS 内核<br/>零 Python 运行时回调"]
        TS["过渡态鞍点优化<br/>+ 解析 Hessian 唯一虚频验证"]
        CUDA --> TS
    end

    StepB --> S1
    StepB -. "Stage 2 微调" .-> S2
    IR --> CUDA
```

### 4.1 第一阶段：GQC-Rxn-3c

$$
E_{\text{Rxn-3c}}[D_\alpha, D_\beta] = E_{\text{nuc}} + \text{Tr}(D h) + \frac{1}{2}\text{Tr}(D J[D]) + E_x^{\text{RSH}}(\omega, c_{x,\text{SR}}, c_{x,\text{LR}}) + E_{x,\text{SR}}^{\text{mGGA}}(\{a_k\};\omega) + E_c^{\text{mGGA}}(\{b_k, d_k\}) + E_{\text{disp}}^{\text{D4/VV10}} + E_{\text{SRB+gCP}}
$$

- **范围分离精确交换**：$c_{x,\text{LR}} = 1$（正确 $-1/r$ 渐近势），$c_{x,\text{SR}} \in [0.10, 0.30]$，$\omega \in \{0.20, 0.25, 0.30, 0.35\}\ \text{bohr}^{-1}$；通过 `cuda_cosx`（含 `cuda_cosx_derivative.cu`）与 `DF-JK` 执行。
- **紧凑极化基组与修正**：高速档 `def2-mSVP` vs 高精档 `def2-mTZVPP`，耦合 `gCP` + `SRB`。
- **已审计半局域展开**：低阶（$k \le 2$）Libxc / 原生 B97 与 r²SCAN 基底，精确 `Fraction` 组合。
- **色散**：默认电荷依赖 `D4`（`d4-eeq-response` 含解析核力），对标原生 CUDA `rVV10/VV10`。
- **主仓集成说明**：当前 `~/codes/qc/python/generativeqc/extensions/method.py` 尚拒绝含 `range_omega`/`long_range_exchange` 的 `MethodIR` 组合，M1 需同步在 `~/codes/qc` 打通范围分离 `MethodIR` 或按 `r2scan-3c` 规范在 `_model_resolution.py` 注册复合标识 `gqc-rxn-3c-rks` / `gqc-rxn-3c-uks`。

### 4.2 第二阶段（条件门禁）：GQC-Rxn-XC

仅当 Stage 1 在自由基/拉伸断键/SIE 子集（`RSE43 + SIE4x4 + BH76`）留有 $> 2.0\ \text{kcal/mol}$ 不可约残差时启动。采用 $\le 12$ 自由参数的全局光滑有理 Padé 增强因子：

$$
F_x^{\text{Rxn}}(s_\sigma, \alpha_\sigma) = 1 + \kappa_0 \frac{c_1 x_\sigma + c_2 x_\sigma^2}{1 + d_1 x_\sigma + c_2 x_\sigma^2} \cdot g_{\text{iso}}(\alpha_\sigma), \quad x_\sigma = s_\sigma^2
$$

内嵌约束：UEG 极限 $F_x(0, 1) = 1$、二阶梯度展开 $c_1 g_{\text{iso}}(1) = \mu_{\text{GE}}$、$c_1, c_2, d_1 > 0$ 且 $1 + \kappa_0 \le 1.804$（Lieb–Oxford 界）、等轨道开关 $g_{\text{iso}}(\alpha_\sigma) = (1 + \beta_1 \tilde{\alpha}_\sigma)/(1 + \beta_2 \tilde{\alpha}_\sigma + \tilde{\alpha}_\sigma^2)$、同自旋关联因子 $\alpha_\sigma^2 / (1 + \alpha_\sigma^2)$。

---

## 5. 数据体系与两步可微训练管线

### 5.1 基准与防退化数据集矩阵

| 数据角色 | 数据集与规模 | 参考金标准 | 监督物理量 | 切分与门禁用途 |
| --- | --- | --- | --- | --- |
| 核心能垒与反应热 | BH9（449 反应，9 大机理） | DLPNO-CCSD(T)/CBS | 正/逆 $\Delta E^\ddagger$、$\Delta E_{\text{rxn}}$ | 分层抽取 40% 反应族 Train/Val；**60% 反应族封存盲测** |
| 路径核力与曲率 | GQC-Rxn-CC300（300 条 C1–C7 路径 × 5 帧） | **本组 GPU `DF-CCSD(T)/CBS`** | 相对路径能量 + **全笛卡尔核力** | 70% 族 Train/Val，30% 族盲测 |
| 泛化能垒盲测 | GMTKN55 能垒全子集（BH76, BHPERI, BHDIV10, INV24, PX13, WCPT18） | W1/W2 / CCSD(T)/CBS | 各类反应能垒 | **100% 零接触盲测** |
| 防退化与 SIE 锚点 | W4-17, S66x8, RSE43, SIE4x4 | CCSD(T)/CBS | 雾化能、解离曲线、自由基稳定化、离域误差 | 正则化锚点与退化红线（$>0.5\ \text{kcal/mol}$ 拒收） |

### 5.2 两步可微参数拟合

1. **Step A（固定密度秒级预筛）**：在离散网格 $(\text{basis}, \omega, c_{x,\text{SR}})$ 缓存基线收敛密度 $\{D_n^{(0)}\}$ 与各基底能量/固定密度力矩阵，通过有界加权岭回归（Bounded Ridge QP）在秒级筛出 Top-3。
2. **Step B（GPU 批量自洽 + 伴随 CPKS 微调）**：能量梯度由包络定理直接得 $\mathrm{d}E^*/\mathrm{d}\boldsymbol{\theta} = \partial E/\partial\boldsymbol{\theta}|_{D^*}$；核力损失梯度 $(\partial \mathbf{F}/\partial \boldsymbol{\theta})^\top \mathbf{v}$ 通过 `GenerativeQC` 无矩阵迭代伴随 CPKS（`implicit_response`）单次求解，彻底避免稠密轨道 Hessian。

---

## 6. 工程纪律与数值防护

- **四条工程纪律**：(a) Day-1 `pyproject.toml` + `pytest`；(b) 务实数值门禁（匹配生产标准 $\sim 5\times 10^{-5}\ \text{Eh/bohr}$）；(c) 单文件版本化 Parquet/HDF5 + JSON 摘要；(d) 化学指标优先。
- **RKS vs UKS 分开统计**：闭壳层极性/协同反应走 `rks`，自由基与均裂路径显式走 `uks`（破缺对称初猜），分开报告指标与收敛率。
- **COSX 噪声防护**：粗网格力噪声 $> 10^{-4}\ \text{Eh/bohr}$ 或 SCF 极限环振荡时回退至原生 `DF-JK` 或提升力评估步网格档位。

---

## 7. 八周实施里程碑与晋升门禁

| 阶段 | 时间窗口 | 核心交付物 | 量化通过门禁（Exit Gate） |
| --- | --- | --- | --- |
| **M0：基线与数据冻结** | 第 1 周 | 建立 `gqc-rxn` 与 `pytest`；冻结零泄漏切分；RTX 5090 跑完 4 大基线；启动 `GQC-Rxn-CC300` GPU `DF-CCSD(T)/CBS` 生成 | 1. 零泄漏单测 100% 通过；2. 产出 BH9/GMTKN55 MAE、SCF 收敛率与 5090 E+F 耗时曲线；3. 完成 $\ge 150$ 条路径 `DF-CCSD(T)/CBS` E+F 标签 |
| **M1：Rxn-3c 线性预筛** | 第 2–3 周 | 打通 `def2-mSVP`/`def2-mTZVPP` + COSX/DF RSH + `gCP` + `D4`；固定密度岭回归与 Top-3 自洽重放 | 1. 验证集能垒 MAE 较 `r2SCAN-3c` 降 $\ge 35\%$；2. S66x8 与 W4-17 退化 $\le 0.5\ \text{kcal/mol}$；3. 解析力 vs 中心差分 $\le 5\times 10^{-6}\ \text{Eh/bohr}$ |
| **M2：自洽伴随力微调与 TS 验证** | 第 4–5 周 | 接通 CPKS 伴随参数梯度完成端到端微调；50 个代表性有机与自由基 TS 鞍点优化与唯一虚频验证 | 验证集 BH9 MAE $\le 1.8\ \text{kcal/mol}$；路径力 RMSE $\le 0.0025\ \text{Eh/bohr}$；TS 收敛且唯一虚频 $\ge 95\%$；5090 较 `ωB97M-V/TZ` 提速 $\ge 15\times$ |
| **M3：残差诊断与 Rxn-XC 符号演进** | 第 6–7 周 | 剖析 SIE4x4/RSE43/拉伸断键残差；若触发门禁，在 `integral.expr.Graph` 实现 `GQC-Rxn-XC` 原生 CUDA 内核并训练 | 1. 全部物理极限单测 100% 通过；2. 相比 M2 在未见难反应/开壳层验证集额外降错 $\ge 15\%$，否则保留 M2 |
| **M4：AOT 固化与全盲测归档** | 第 8 周 | 合入 `GenerativeQC` 主仓 AOT 注册表与 `Calculator.capabilities`；一次性解封 60% BH9 与 100% GMTKN55 盲测并出图 | 盲测一次性跑通（禁止事后调参），满足 `GenerativeQC` 六项 Promotion Gates |

---

## 8. 待拍板事项（Open Decisions）

1. **实验仓库归属**：已按负责人指示先建立于 `njzjz/gqc-rxn`（私有），底层内核统一合入 `~/codes/qc`。
2. **一期元素覆盖边界**：锁定 11 个主族核心元素（`H, B, C, N, O, F, Si, P, S, Cl, Br`）。
3. **自产 GPU `DF-CCSD(T)/CBS` 算力预算**：拟在 Slurm `n1–n5`（RTX 5090）划拨 40–80 GPU 小时生成 `GQC-Rxn-CC300`（~1500 个 C1–C7 过渡态与 IRC 构型能量 + 解析力）。
