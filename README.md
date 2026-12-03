# Materials Agent Survey — 代码与系统清单

本仓库是《Artificial Intelligence Agents for Materials Research: Taxonomy, Evaluation, and Tool Selection》一文的配套材料，包含两部分：

1. **可运行的 agent 教学包**（`code/`）——文中的 agent 循环、验证器、材料工具和多智能体结构，可在离线状态下完整跑通。
2. **agent 系统清单**（`docs/systems.md`）——综述讨论的 35 个材料领域系统，按研究问题分类，附出处与链接。

> 综述正文（LaTeX / PDF）不在本仓库中。

## 目录

```
code/                 教学包 matagentbook
  src/matagentbook/   核心库：agent 循环、验证器、材料工具、多智能体、沙箱
  examples/           三个端到端示例
  tests/              单元测试
  scripts/            无需 pytest 的快速自检
  pyproject.toml
app/                  Streamlit 前端（可视化一次完整运行）
docs/systems.md       agent 系统清单
```

## 快速开始

无需任何模型 API：未配置时会自动使用剧本模型（`ScriptedLLM`）与确定性 mock 数据，全流程可跑通。

```bash
cd code
export OMP_NUM_THREADS=8          # 按机器核数的一半以内设置

PYTHONPATH=src python3 -m pytest tests/ -q
PYTHONPATH=src python3 examples/01_literature_review.py
PYTHONPATH=src python3 examples/02_computation_agent.py
PYTHONPATH=src python3 examples/03_closed_loop_optimization.py
```

三个示例分别演示：

1. **文献综述**：检索 → 抽取 → 生成带 DOI 的报告；验证器当场抓出伪造 DOI 并要求重写。
2. **计算闭环**：数据库查询 → DFT/MD 封装 → 规则校验 → provenance 台账。
3. **闭环优化**：贝叶斯优化在 10 次实验预算内找到更优配比。

## 接入真实模型

设置环境变量即可切换，代码不需要修改：

```bash
export QWEN_API_KEY=...        # 或 ARK_API_KEY / OPENAI_API_KEY
export QWEN_API_BASE=...       # 自建或内网 OpenAI 兼容网关
export QWEN_MODEL=...
```

优先级：`MATAGENT_LLM=scripted`（强制离线）> `QWEN_*` > `ARK_*` > `OPENAI_*`。

## 前端

```bash
cd app
streamlit run app.py --server.port 8502
```

前端依赖 `../code/src`，请在 `app/` 目录下启动。

## 数据说明

示例中的材料数据（带隙、形成能等）是**确定性 mock 数据**，用于演示流程，不可用于发表。真实数据需设置 `mock=False` 并配置 Materials Project 访问。

## 引用

若本仓库的代码或系统清单对你有帮助，请引用配套综述（见论文正式发表版本）。

## 许可

代码部分见各文件头部说明。`docs/systems.md` 仅汇总公开论文的题录信息，不含原文。
