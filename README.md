# Materials Agents

面向材料研究者的 AI Agent 综述。按材料问题的五类组织，每个条目给发表处、一句说明和论文 / 代码链接。更新于 2026.12。



| 问题类     | 结果怎么验          |
| ------- | -------------- |
| 文献与知识获取 | 引用能否解析、数值能否回原文 |
| 计算与模拟   | 是否收敛、参数是否合理    |
| 实验闭环    | 实验能否复现         |
| 表征与结构解析 | 峰位能否匹配         |
| 性质预测    | 是否有参考值         |

文献和表征两类的验证成本低，单 agent 加校验器就够；计算、实验、性质三类验证成本高，多智能体架构本身换不来可信度，要靠参数校验、收敛判据和适用域。

## 目录



* [一、文献与知识获取](#一文献与知识获取)

* [二、计算与模拟](#二计算与模拟)

* [三、实验闭环](#三实验闭环)

* [四、表征与结构解析](#四表征与结构解析)

* [五、性质预测与逆设计](#五性质预测与逆设计)

* [六、长程与端到端](#六长程与端到端)

* [七、通用 agent 技术](#七通用-agent-技术)

* [八、评测与基准](#八评测与基准)

* [本仓库代码](#本仓库代码)

## 一、文献与知识获取

引用能解析、数值能回原文，所以 agent 在这一类已经能用，工程重点放在校验器。



* **ChemDataExtractor** — J. Chem. Inf. Model. 2016。把论文全文转成结构化的材料 — 性质记录，适合表述规整、数值形态固定的性质；跨子领域需重写规则。[paper](https://doi.org/10.1021/acs.jcim.6b00207)

* **ChemicalTagger** — J. Cheminform. 2011。把实验段落解析成有序操作序列（加料、加热、搅拌），适合挖合成路线，不适合概述型方法段。[paper](https://doi.org/10.1186/1758-2946-3-17)

* **MatKG** — Scientific Data 2024。自动构建材料知识图谱，适合 "谁和谁有关" 的查询，不适合机制问题。[paper](https://doi.org/10.1038/s41597-024-03039-z)

* **KGQA4MAT** — arXiv 2023。在 MatKG 上用自然语言提问，答案受图谱覆盖范围限制。[paper](https://arxiv.org/abs/2309.11361)

* **LLaMP** — EMNLP 2025。结构数据库与文献联合检索，出处一并返回，适合已有数据库记录的数值查询。[paper](https://doi.org/10.18653/v1/2025.emnlp-main.1280)

* **Graph RAG + Multi-agent** — ACS Engineering Au 2024。在知识图谱上做多智能体解释性综合，适合探索性连接，不宜作为事实来源。[paper](https://doi.org/10.1021/acsengineeringau.3c00058)

* **InsightPro** — arXiv 2026。把整个领域压缩成 insight /problem 条目，让 agent 选题前先读完一个领域；目前覆盖 AI 文献而非材料。[paper](https://arxiv.org/abs/2611.40962) · [code](https://github.com/Einsia/InsightPro)

## 二、计算与模拟

失败最隐蔽的一类：程序不报错、收敛了、日志正常，但参数是错的。校验要放在执行之前。



* **AutoDFT** — arXiv 2026。DFT 闭环：生成输入、提交、解析、诊断、重试；适合已有可信参数模板的高通量筛选。[paper](https://arxiv.org/abs/2605.26179)

* **Modular LLM Agents** — ChemRxiv 2025，期刊版 Communications Materials 2026。把多个计算子任务拆成共用接口的独立模块，适合给已有脚本加语言层。[paper](https://doi.org/10.26434/chemrxiv-2025-zkn81-v2) · [期刊版](https://doi.org/10.1038/s43246-025-00994-x)

* **MechAgents** — Extreme Mechanics Letters 2024。多智能体求解固体力学问题并顺带生成数据；本构需已知。[paper](https://doi.org/10.1016/j.eml.2024.102131)

* **AbaqusAgent (Multi-agent FEM)** — arXiv 2026。端到端有限元分析；可靠性取决于本构与网格是否被校验。[paper](https://arxiv.org/abs/2606.00138) · [code](https://github.com/LIRAM-LIN/AbaqusAgent)

* **MatOS** — arXiv 2026。材料研究的 agent 操作系统：data /tools/skills /workflows 做成可复用资产，长任务跑成可暂停、可追溯的执行图。[paper](https://arxiv.org/abs/2610.34203) · [code](https://github.com/DingyangLyu/MatOS)

## 三、实验闭环

反馈来自真实世界，代价是材料与机时。模型的比较优势在上下文旅程式化，不在数值预测。



* **A-Lab** — Nature 2023。文献挖掘 → 势函数筛选 → 机器人合成 → 衍射闭环，17 天合成 41 个新化合物；可行域预先划定。[paper](https://doi.org/10.1038/s41586-023-06734-w)

* **Coscientist** — Nature 2023。检索、写代码、驱动液体处理机器人；安全依赖沙箱与人工确认。[paper](https://doi.org/10.1038/s41586-023-06792-0)

* **ChemCrow** — Nature Machine Intelligence 2024。一组专家化学工具被模型调度，做路线规划与安全初筛；只规划，不执行。[paper](https://doi.org/10.1038/s42256-024-00832-8) · [code](https://github.com/ur-whitelab/chemcrow-public)

* **LLMatDesign** — arXiv 2024。修改 — 评估 — 决策的自主发现循环；需要一个性质 oracle。[paper](https://arxiv.org/abs/2406.13163)

* **PeroMAS** — KDD 2026。钙钛矿专用多智能体发现系统；迁移到别的体系需重新验证。[paper](https://doi.org/10.1145/3770855.3818858)

* **ChatMat** — Digital Discovery 2026。多智能体 "化学家"，做性质预测与探索。[paper](https://doi.org/10.1039/d5dd00582e)

* **BGOLEARN** — Research Square 预印本 2026。统一的贝叶斯优化框架，目标函数接仿真或实验都行。[paper](https://doi.org/10.21203/rs.3.rs-8665853/v1)

* **SynAgent** — arXiv 2026。让实验循环产出可检验的理解：verify–falsify 主动做预测会失败的实验，在 LiCoO₂ 薄膜外延中定位出 650–690 °C 的窄窗口。[paper](https://arxiv.org/abs/2609.18598)

## 四、表征与结构解析

结论必须来自确定性算法，模型只负责编排与解释。让模型看图猜相是最常见的错误用法。



* **XQueryer** — National Science Review 2025。从粉末衍射谱识别晶体结构，返回带分数的候选；未知相与强择优取向不行。[paper](https://doi.org/10.1093/nsr/nwaf421)

* **XDecomposer** — arXiv 2026（NeurIPS 2026）。多相衍射图样分解，不预设相数；相过多时解不唯一。[paper](https://arxiv.org/abs/2605.05866) · [code](https://github.com/Licht0812/XDecomposer)

* **Self-learning diffraction agent** — arXiv 2026。把衍射分析流程自动化并随使用改进；物理约束仍需留在数值环内。[paper](https://arxiv.org/abs/2610.07862)

* **AI-driven refinement** — arXiv 2026。把精修的准备工作与中间结果解释交给模型；是否物理合理仍由人判断。[paper](https://arxiv.org/abs/2602.16372)

* **Physics-constrained learning** — HKUST 学位论文 2026。从粉末衍射联合学习结构与性质；适用域需明确划定。[paper](https://doi.org/10.13140/RG.2.2.36041.30568)

* **Spectral analysis agent** — arXiv 2026。LLM 监督确定性拟合：接受原值 / 有界调参 / 证据不足时返回 NaN；203 条谱中拒绝了 4 例。[paper](https://arxiv.org/abs/2610.25619)

## 五、性质预测与逆设计

最容易被误用的一类：分布外的预测不是弱预测，而是无效预测。



* **LLM-Prop** — npj Computational Materials 2025。从结构表示直接预测性质；分布外不是弱预测，而是无效预测。[paper](https://doi.org/10.1038/s41524-025-01536-2)

* **Transformer property models** — Patterns 2023。可解释的 Transformer 性质预测，同样受适用域约束。[paper](https://doi.org/10.1016/j.patter.2023.100803)

* **GNoME** — Nature 2023。学习模型替代部分第一性原理计算，支撑数据库级筛选；不能超过训练数据保真度。[paper](https://doi.org/10.1038/s41586-023-06735-9)

## 六、长程与端到端

跨越多个阶段。读这一节最该看它如何验证中间产物，而不是终点评分。



* **DREAMS** — arXiv 2026。MOF 文献 → 关联 CSD/COD 结构 → 可计算数据库 → 多保真筛选；湿烟气分离的最佳候选全部来自互不相关的研究。[paper](https://arxiv.org/abs/2608.20434)

* **MatHarness** — arXiv 2026。覆盖选题到成稿的长程 harness；一次千 GPU 小时运行中，独立审计员推翻了它自己一条过度归因的结论。[paper](https://arxiv.org/abs/2611.28324) · [code](https://github.com/PrentisAI/pippin)

* **Co-Scientist** — arXiv 2025。生成 — 评审 — 演化的多智能体科研循环，加速假设形成。[paper](https://arxiv.org/abs/2502.18864)

* **AI Scientist** — arXiv 2024。以 "一篇论文" 为自动化单位；价值在于暴露自动化研究在哪里变弱。[paper](https://arxiv.org/abs/2408.06292)

* **AtomAgents** — arXiv 2024。物理感知的多模态多智能体合金设计。[paper](https://arxiv.org/abs/2407.10022)

## 七、通用 agent 技术

自建时看。



| 技术                         | 作用                       | 链接                                        |
| -------------------------- | ------------------------ | ----------------------------------------- |
| ReAct                      | 推理与行动交替，所有材料 agent 的共同骨架 | [paper](https://arxiv.org/abs/2210.03629) |
| Plan-and-Solve             | 先出计划再执行，流程可审             | [paper](https://arxiv.org/abs/2305.04091) |
| ReWOO                      | 计划固定后可并行发工具调用，显著降本       | [paper](https://arxiv.org/abs/2305.18323) |
| Tree of Thoughts           | 在多个候选路径上搜索并剪枝            | [paper](https://arxiv.org/abs/2305.10601) |
| Language Agent Tree Search | 推理、行动、规划统一到树搜索           | [paper](https://arxiv.org/abs/2310.04406) |
| Reflexion                  | 失败后写成文字经验带入下一轮           | [paper](https://arxiv.org/abs/2303.11366) |
| Self-Refine                | 生成 — 批评 — 修订的迭代          | [paper](https://arxiv.org/abs/2303.17651) |
| CRITIC                     | 用工具结果做批评，而非自我反省          | [paper](https://arxiv.org/abs/2305.11738) |
| MetaGPT                    | 角色分工的多智能体协作              | [paper](https://arxiv.org/abs/2308.00352) |
| ChatDev                    | 以对话组织开发流程                | [paper](https://arxiv.org/abs/2307.07924) |
| Magentic-One               | 通用编排器 + 专用执行者            | [paper](https://arxiv.org/abs/2411.04468) |
| AgentVerse                 | 多智能体协作中的涌现行为             | [paper](https://arxiv.org/abs/2308.10848) |
| ToolLLM                    | 1.6 万真实 API 上的工具调用       | [paper](https://arxiv.org/abs/2307.16789) |
| MemGPT                     | 把上下文当操作系统管理              | [paper](https://arxiv.org/abs/2310.08560) |
| Mem0                       | 可扩展的长期记忆层                | [paper](https://arxiv.org/abs/2504.19413) |
| Darwin Gödel Machine       | 自我改写并以基准选择后代             | [paper](https://arxiv.org/abs/2505.22954) |

基础设施：[Model Context Protocol](https://modelcontextprotocol.io/) 把工具与资源抽象成 server，多个 agent 共用一套定义。

搭最小可用循环时，在执行前加校验器，并把每一步写进 provenance 日志。`code/` 中的 `agent.py` 与 `verifier.py` 是可运行的参考实现。

## 八、评测与基准



| 基准                | 测什么               | 链接                                                       |
| ----------------- | ----------------- | -------------------------------------------------------- |
| ScienceAgentBench | 数据驱动科学发现任务的严格评测   | [paper](https://arxiv.org/abs/2410.05080)                |
| GAIA              | 需要多步工具使用的通用助手基准   | [paper](https://arxiv.org/abs/2311.12983)                |
| SWE-bench         | 真实仓库 issue 的解决能力  | [paper](https://arxiv.org/abs/2310.06770)                |
| τ-bench           | 工具 —agent— 用户三方交互 | [paper](https://arxiv.org/abs/2406.12045)                |
| BFCL              | 函数调用能力排行榜         | [link](https://gorilla.cs.berkeley.edu/leaderboard.html) |

评测材料 agent 时，完成率不等于正确率。建议自建 20–50 道有答案的本地题集，审 provenance 而不是只审答案。

## 本仓库代码

`code/` 是可离线跑通的 agent 教学包，与上面的分类一一对应：



```
cd code
export OMP_NUM_THREADS=8
PYTHONPATH=src python3 -m pytest tests/ -q
PYTHONPATH=src python3 examples/01_literature_review.py
PYTHONPATH=src python3 examples/02_computation_agent.py
PYTHONPATH=src python3 examples/03_closed_loop_optimization.py
```

`app/` 是 Streamlit 前端，可视化一次完整运行。