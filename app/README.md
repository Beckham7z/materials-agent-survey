# AI4M · 材料科研智能体前端

Streamlit 前端，包在 `ai4m/code` 的 `matagentbook` 之上。不重写 agent 逻辑，只做界面与编排。

## 启动

```bash
cd app

export OMP_NUM_THREADS=8          # 按机器核数一半以内（本机 96 核 -> 8 线程）
export QWEN_API_BASE="http://localhost:8000/v1"
export QWEN_API_KEY="<你的 key>"
export QWEN_MODEL="qwen3.8-flash-next-pgx4"

streamlit run app.py --server.port 8502
```

默认 8501 若被占用，用 `--server.port <端口>` 指定其他端口。

不设任何环境变量也能启动，此时走**离线剧本模型**，所有演示可复现，但不会真实检索文献。

如需强制离线：

```bash
export MATAGENT_LLM=scripted
```

## 三个页面

| 页面 | 内容 |
|---|---|
| **主页** | 顶部主视觉、四项指标、五类材料研发问题地图（问题→工具→风险→最低验证要求）、四步闭环说明、五组外部资源链接、当前模型状态 |
| **工作台** | 输入研究问题 → 运行 agent → 看状态/步数/token/用时、验证结论、最终输出、逐步动作轨迹、导出报告与轨迹 |
| **关于** | 验证手段的六级可靠性排序、三条不建议的做法、使用边界、代码结构 |

## 外部资源链接（主页）

| 组 | 链接 |
|---|---|
| 材料数据库 | Materials Project、NOMAD、AFLOW、OQMD |
| 文献与知识 | OpenAlex、Crossref、Semantic Scholar、arXiv cond-mat |
| 智能体范式与综述 | ReAct、Reflexion、Tree of Thoughts、ToolLLM、GAIA |
| 材料领域系统 | A-Lab、Coscientist、ChemCrow、LLaMP、MatKG、XQueryer |
| 评测与安全 | ScienceAgentBench、SWE-bench、MCP 规范、OWASP LLM Top 10 |

## 设计要点

**验证器是独立于模型的**。`CitationVerifier` 需要「已知 DOI 集合」，本应用的做法是：
agent 运行结束后，从轨迹里**收集检索工具真实返回的 DOI**，再用这些 DOI 对最终输出做一次核对。
证据来自工具，不来自模型的生成。

**预算耗尽会明确提示**。若 agent 在产出结论前达到步数/工具调用上限，界面会显示
`运行提前结束：<原因>` 和「无最终输出」，而不是一片空白。轨迹仍然完整保留。

**默认预算**：最大步数 12、最大工具调用 15。实测「检索+多次精读+总结」类任务需要 7 步左右，
早期的 6 次调用上限会让 agent 检索完就被截断，无法产出结论。

## 实测记录（真实 Qwen 网关）

| 项目 | 结果 |
|---|---|
| 三页面渲染 | 无异常 |
| 文献综述任务 | PASS，7 步，26042 token，24.56s |
| 引用核对 | 「8 个 DOI 全部可追溯」 |
| 预算过小时的旧配置 | FAIL，`达到最大工具调用次数 6`，无输出（已修正默认值） |

## 使用边界

示例材料数据（带隙、形成能等）为**确定性模拟数据**，仅用于演示流程，**不可用于发表**。
涉及真实结论时请以 Materials Project / NOMAD / 实验数据为准，并逐条核对引用。
