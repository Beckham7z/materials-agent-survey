<div align="center">

# Materials Agents

**面向材料研究者的 AI Agent 选型指南** —— 从研究问题出发，而不是从框架出发。

<img src="https://img.shields.io/badge/Systems-35-7C3AED?style=flat-square" alt="35 systems"/>
<img src="https://img.shields.io/badge/Problem_classes-5-0EA5E9?style=flat-square" alt="5 classes"/>
<img src="https://img.shields.io/badge/Updated-2026.12-22C55E?style=flat-square" alt="Updated"/>

<p>
<a href="#why">为什么这样分类</a> ·
<a href="#how">怎么用</a> ·
<a href="#lit">文献</a> ·
<a href="#comp">计算</a> ·
<a href="#exp">实验</a> ·
<a href="#char">表征</a> ·
<a href="#prop">性质</a> ·
<a href="#long">长程</a> ·
<a href="#general">通用技术</a> ·
<a href="#bench">评测</a>
</p>

<sub>持续更新 · 欢迎 PR 补充系统</sub>

</div>

---

<a id="why"></a>
## 为什么按问题分类，而不是按技术栈

材料 agent 的选择几乎不取决于模型有多强，而取决于**这个任务的结果怎么验**。

一个 DOI 能不能解析、一条衍射谱能不能匹配到相、一个带隙能不能收敛——这些外部信号决定了一个 agent 的输出可不可信。所以本指南按材料研究的五类问题组织：

| 问题类 | 结果怎么验 | 可信度上限由什么决定 |
|:---|:---|:---|
| 文献与知识获取 | 引用能否解析、数值能否回原文 | 引用校验器 |
| 计算与模拟 | 是否收敛、参数是否合理 | 参数校验 + 收敛判据 |
| 实验闭环 | 实验能否测出 | 不确定性校准 + 复现 |
| 表征与结构解析 | 峰位能否匹配 | 确定性算法 |
| 性质预测 | 是否有参考值 | 适用域 |

> [!IMPORTANT]
> **验证便宜的两类（文献、表征），单 agent 就够，架构越复杂越浪费；验证昂贵的两类，再花哨的多智能体也换不来可信度。**

<a id="how"></a>
## 怎么用这张表

1. **归类**——你的问题属于哪一类？如果说不清"答案怎么验"，先别交给 agent。
2. **看验证方式**——表格右列就是你的工程重点，不是选型之后才考虑的事。
3. **选系统**——读对应章节，重点看每条后面的**边界**，而不是它做成了什么。

---

## 目录

- [一、文献与知识获取](#lit)
- [二、计算与模拟](#comp)
- [三、实验闭环](#exp)
- [四、表征与结构解析](#char)
- [五、性质预测与逆设计](#prop)
- [六、长程与端到端](#long)
- [七、通用 agent 技术（自建时看）](#general)
- [八、评测与基准](#bench)
- [本仓库代码](#code)

---

<a id="lit"></a>

## 一、文献与知识获取

> 验证最便宜的一类：引用能解析、数值能回原文。所以 agent 在这里已经可用，工程重点应放在校验器而不是编排器。

- **`2016 · Chemical Information…`** **ChemDataExtractor** — 把论文全文转成结构化的材料—性质记录。适合表述规整、数值形态固定的性质；跨子领域需重写规则。 [paper](https://doi.org/10.1021/acs.jcim.6b00207)
- **`Cheminformatics 2011`** **ChemicalTagger** — 把实验段落解析成有序操作序列（加料、加热、搅拌）。适合挖合成路线；不适合概述型方法段。 [paper](https://doi.org/10.1186/1758-2946-3-17)
- **`Scientific Data 2024`** **MatKG** — 自动构建材料知识图谱。适合“谁和谁有关”的查询；不适合机制问题。 [paper](https://doi.org/10.1038/s41597-024-03039-z)
- **`2023`** **KGQA4MAT** — 在 MatKG 上用自然语言提问。适合实体集合类问题；答案受图覆盖限制。 [find](https://search.crossref.org/?q=Knowledge%20graph%20question%20answering%20for%20materials%20science%20%28KGQA4MAT%29)
- **`2025 · Empirical Methods in…`** **LLaMP** — 结构数据库与文献联合检索，出处一并返回。适合已有数据库记录的数值查询。 [paper](https://doi.org/10.18653/v1/2025.emnlp-main.1280)
- **`2024`** **Graph RAG + Multi-agent** — 在知识图谱上做多智能体解释性综合。适合探索性连接；不宜作为事实来源。 [paper](https://doi.org/10.1021/acsengineeringau.3c00058)
- **`2026`** **InsightPro** — 把整个领域压缩成 insight / problem 条目，让 agent 选题前先“读完”一个领域。目前覆盖 AI 文献而非材料。 [find](https://search.crossref.org/?q=InsightPro%3A%20Condensed%20Domain%20Knowledge%20as%20a%20First%20Step%20toward%20Autonomous%20Research) · [code](https://github.com/Einsia/InsightPro)

<a id="comp"></a>

## 二、计算与模拟

> 失败最隐蔽的一类：程序不报错、收敛了、日志正常，但参数是错的。校验必须发生在执行之前。

- **`2026`** **AutoDFT** — DFT 闭环：生成输入、提交、解析、诊断、重试。适合已有可信参数模板的高通量筛选。 [find](https://search.crossref.org/?q=AutoDFT%3A%20A%20Closed-Loop%20Multi-Agent%20Framework%20for%20Autonomous%20DFT%20Calculations)
- **`2026`** **Modular LLM Agents** — 把多个计算子任务拆成独立模块共用接口。适合给已有脚本加语言层。 [paper](https://doi.org/10.26434/chemrxiv-2025-zkn81-v2)
- **`2024 · Extreme Mechanics Le…`** **MechAgents** — 多智能体求解固体力学问题并顺带生成数据。本构需已知。 [paper](https://doi.org/10.1016/j.eml.2024.102131)
- **`2026`** **Multi-agent FEM** — 端到端有限元分析。可靠性取决于本构与网格是否被校验。 [find](https://search.crossref.org/?q=A%20Multi-AI-agent%20Framework%20Enabling%20End-to-end%20Finite%20Element%20Analysis%20for%20Solid%20Mechanics%20Problems)
- **`2026`** **MatOS** — 材料研究的 agent 操作系统：把 data / tools / skills / workflows 做成可复用资产，长任务跑成可暂停可追溯的执行图。 [paper](https://arxiv.org/abs/2610.34203) · [code](https://github.com/DingyangLyu/MatOS)

<a id="exp"></a>

## 三、实验闭环

> 反馈来自真实世界，代价是材料与机时。模型的比较优势在上下文旅程式化，不在数值预测。

- **`Nature 2023`** **A-Lab** — 文献挖掘 → 势函数筛选 → 机器人合成 → 衍射闭环，17 天合成 41 个新化合物。可行域预先划定。 [paper](https://doi.org/10.1038/s41586-023-06734-w)
- **`2023`** **Coscientist** — 检索、写代码、驱动液体处理机器人。安全依赖沙箱与人工确认。 [find](https://search.crossref.org/?q=Autonomous%20chemical%20research%20with%20large%20language%20models)
- **`2024 · Nature Machine Intel…`** **ChemCrow** — 一组专家化学工具被模型调度，做路线规划与安全初筛。只规划，不执行。 [paper](https://doi.org/10.1038/s42256-024-00832-8)
- **`2024`** **LLMatDesign** — 修改—评估—决策的自主发现循环。需要一个性质 oracle。 [find](https://search.crossref.org/?q=Llmatdesign%3A%20Autonomous%20materials%20discovery%20with%20large%20language%20models)
- **`2026 · 32nd ACM SIGKDD Know…`** **PeroMAS** — 钙钛矿专用多智能体发现系统。迁移需重新验证。 [paper](https://doi.org/10.1145/3770855.3818858)
- **`Digital Discovery 2026`** **ChatMat** — 多智能体“化学家”，做性质预测与探索。 [paper](https://doi.org/10.1039/d5dd00582e)
- **`2026`** **BGOLEARN** — 统一的贝叶斯优化框架，目标函数接仿真或实验都行。这一组里最容易直接用的。 [paper](https://doi.org/10.21203/rs.3.rs-8665853/v1)
- **`2026`** **SynAgent** — 让实验循环产出“可检验的理解”：verify–falsify 主动去做预测会失败的实验，定位出 650–690 °C 的窄窗口。 [paper](https://arxiv.org/abs/2609.18598)

<a id="char"></a>

## 四、表征与结构解析

> 结论必须来自确定性算法，模型只负责编排与解释。让模型看图猜相是最常见的错误用法。

- **`2025 · National Science Rev…`** **XQueryer** — 从粉末衍射谱识别晶体结构，返回带分数的候选。未知相与强择优取向不行。 [paper](https://doi.org/10.1093/nsr/nwaf421)
- **`2026`** **XDecomposer** — 多相图样分解，不预设相数。相过多时解不唯一。 [find](https://search.crossref.org/?q=Xdecomposer%3A%20Learning%20prior-free%20set%20decomposition%20for%20multiphase%20x-ray%20diffraction)
- **`2026`** **Self-learning diffraction agent** — 把衍射分析流程自动化并随使用改进。物理约束仍需留在数值环内。 [find](https://search.crossref.org/?q=A%20self-learning%20scientific%20agent%20for%20X-ray%20diffraction)
- **`2026`** **AI-driven refinement** — 把精修的准备工作与中间结果解释交给模型。是否物理合理仍由人判断。 [find](https://search.crossref.org/?q=Ai-driven%20structure%20refinement%20of%20x-ray%20diffraction)
- **`2026`** **Physics-constrained learning** — 从粉末衍射联合学习结构与性质。适用域需明确划定。 [find](https://search.crossref.org/?q=Physics-Constrained%20Learning%20of%20Crystal%20Structures%20and%20Properties%20from%20Powder%20Diffraction)
- **`2026`** **Spectral analysis agent** — LLM 监督确定性拟合：接受原值 / 有界调参 / 证据不足时返回 NaN。203 条谱中拒绝了 4 例。 [paper](https://arxiv.org/abs/2610.25619)

<a id="prop"></a>

## 五、性质预测与逆设计

> 最容易被误用的一类：分布外的预测不是弱预测，而是无效预测。

- **`2025 · npj Computational Ma…`** **LLM-Prop** — 从结构表示直接预测性质。分布外不是弱预测，而是无效预测。 [paper](https://doi.org/10.1038/s41524-025-01536-2)
- **`Patterns 2023`** **Transformer property models** — 可解释的 Transformer 性质预测，同样受适用域约束。 [paper](https://doi.org/10.1016/j.patter.2023.100803)
- **`Nature 2023`** **Learned surrogates** — 学习模型替代部分第一性原理计算，支撑数据库级筛选。不能超过训练数据保真度。 [paper](https://doi.org/10.1038/s41586-023-06735-9)

<a id="long"></a>

## 六、长程与端到端

> 跨越多个阶段。读这一节最该看它如何验证中间产物，而不是终点评分。

- **`2026`** **DREAMS** — 40 万篇 MOF 文献 → 关联 CSD/COD 结构 → 6.4 万个可算结构 → 多保真筛选。最佳候选全部来自与 CO₂ 捕获无关的研究。 [paper](https://arxiv.org/abs/2608.20434)
- **`2026`** **MatHarness** — 覆盖选题到成稿的长程 harness。一次千 GPU 小时运行中，独立审计员推翻了它自己一条过度归因的结论。 [paper](https://arxiv.org/abs/2611.28324) · [code](https://github.com/PrentisAI/pippin)
- **`2026`** **Co-Scientist** — 生成—评审—演化的多智能体科研循环，加速假设形成。 [find](https://search.crossref.org/?q=Accelerating%20scientific%20discovery%20with%20Co-Scientist)
- **`2024 · Theory and Practice…`** **AI Scientist** — 以“一篇论文”为自动化单位。价值在于暴露自动化研究在哪里变弱。 [paper](https://doi.org/10.6914/tpss.060405)
- **`2024`** **AtomAgents** — 物理感知的多模态多智能体合金设计。 [find](https://search.crossref.org/?q=AtomAgents%3A%20Alloy%20design%20and%20discovery%20through%20physics-aware%20multi-modal%20multi-agent%20artificial%20intelligence)

<a id="general"></a>
## 七、通用 agent 技术（自建时看）

如果要自己搭，这些是骨架。按需取用，不必全上。

| 技术 | 作用 | 链接 |
|:---|:---|:---|
| ReAct | 推理与行动交替，所有材料 agent 的共同骨架 | [paper](https://arxiv.org/abs/2210.03629) |
| Plan-and-Solve | 先出计划再执行，流程可审 | [paper](https://arxiv.org/abs/2305.04091) |
| ReWOO | 计划固定后可并行发工具调用，显著降本 | [paper](https://arxiv.org/abs/2305.18323) |
| Tree of Thoughts | 在多个候选路径上搜索并剪枝 | [paper](https://arxiv.org/abs/2305.10601) |
| Language Agent Tree Search | 推理、行动、规划统一到树搜索 | [paper](https://arxiv.org/abs/2310.04406) |
| Reflexion | 失败后写成文字经验带入下一轮 | [paper](https://arxiv.org/abs/2303.11366) |
| Self-Refine | 生成—批评—修订的迭代 | [paper](https://arxiv.org/abs/2303.17651) |
| CRITIC | 用工具结果做批评，而非自我反省 | [paper](https://arxiv.org/abs/2305.11738) |
| MetaGPT | 角色分工的多智能体协作 | [paper](https://arxiv.org/abs/2308.00352) |
| ChatDev | 以对话组织开发流程 | [paper](https://arxiv.org/abs/2307.07924) |
| Magentic-One | 通用编排器 + 专用执行者 | [paper](https://arxiv.org/abs/2411.04468) |
| AgentVerse | 多智能体协作中的涌现行为 | [paper](https://arxiv.org/abs/2308.10848) |
| ToolLLM | 1.6 万真实 API 上的工具调用 | [paper](https://arxiv.org/abs/2307.16789) |
| MemGPT | 把上下文当操作系统管理 | [paper](https://arxiv.org/abs/2310.08560) |
| Mem0 | 可扩展的长期记忆层 | [paper](https://arxiv.org/abs/2504.19413) |
| Darwin Gödel Machine | 自我改写并以基准选择后代 | [paper](https://arxiv.org/abs/2505.22954) |

基础设施：<a href="https://modelcontextprotocol.io/">Model Context Protocol</a> 把工具与资源抽象成 server，多个 agent 共用一套定义，一次投入长期复用。

> 搭最小可用循环时，务必在**执行前**加校验器，并把每一步写进 provenance 日志。本仓库 `code/` 中的 `agent.py` 与 `verifier.py` 是可运行的参考实现。

<a id="bench"></a>
## 八、评测与基准

| 基准 | 测什么 | 链接 |
|:---|:---|:---|
| ScienceAgentBench | 数据驱动科学发现任务的严格评测 | [link](https://arxiv.org/abs/2410.05080) |
| GAIA | 需要多步工具使用的通用助手基准 | [link](https://arxiv.org/abs/2311.12983) |
| SWE-bench | 真实仓库 issue 的解决能力 | [link](https://arxiv.org/abs/2310.06770) |
| τ-bench | 工具—agent—用户三方交互 | [link](https://arxiv.org/abs/2406.12045) |
| BFCL | 函数调用能力排行榜 | [link](https://gorilla.cs.berkeley.edu/leaderboard.html) |

评测材料 agent 时，完成率不等于正确率。建议自建 20–50 道有答案的本地题集，并审 provenance 而不是只审答案。

<a id="code"></a>
## 本仓库代码

`code/` 是可离线跑通的 agent 教学包，与上面的分类一一对应：

```bash
cd code
export OMP_NUM_THREADS=8
PYTHONPATH=src python3 -m pytest tests/ -q
PYTHONPATH=src python3 examples/01_literature_review.py
PYTHONPATH=src python3 examples/02_computation_agent.py
PYTHONPATH=src python3 examples/03_closed_loop_optimization.py
```

`app/` 是 Streamlit 前端，可视化一次完整运行。

## 贡献

1. 一个系统一个条目，格式与现有一致；
2. **必须写清边界** —— 只说优点的条目不予合并；
3. 提供可解析的 DOI 或 arXiv 链接；
4. 尚未在真实材料问题上验证的系统，请在描述中注明。

## 许可

本清单仅汇总公开论文的题录信息，不含原文。代码见各文件头部说明。
