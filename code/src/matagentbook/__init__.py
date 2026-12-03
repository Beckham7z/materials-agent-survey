"""MatAgentBook：一个**最小但完整**的 AI Agent 教学框架。

设计目标（详见 docs/）：

1. **可离线运行**：默认不需要任何 API Key、不联网，用 ``ScriptedLLM`` 做确定性演示；
   想接真实模型时换一个 ``LLMProvider`` 即可，agent 主体代码一行不改。
2. **每一层都可见**：LLM 调用、工具调用、上下文组装、轨迹记录、验证器全部是
   普通 Python 对象，方便教学时逐层打断点观察。
3. **材料友好**：``tools`` 子包里带文献检索、数据库检索、DFT/MD 封装、表格分析、
   贝叶斯优化闭环等工具，全部在离线 mock 模式下可跑。

快速上手::

    from matagentbook import ScriptedLLM, ToolRegistry, Agent, tool

    @tool
    def add(a: float, b: float) -> float:
        '''两数相加。'''
        return a + b

    llm = ScriptedLLM([
        {"thought": "需要计算", "tool": "add", "args": {"a": 1, "b": 2}},
        {"final": "结果是 3"},
    ])
    agent = Agent(llm=llm, tools=ToolRegistry([add]))
    print(agent.run("1+2 等于多少？").output)
"""

from .llm import (
    ChatMessage,
    LLMResponse,
    LLMProvider,
    ScriptedLLM,
    HeuristicLLM,
    OpenAIChatLLM,
    build_llm_from_env,
    extract_json,
    DEFAULT_SYSTEM_PROMPT,
)
from .tools import (
    Tool, ToolRegistry, ToolResult, tool,
    materials_toolkit, all_tools, ledger,
    search_literature, read_paper, mp_query, run_dft, run_md,
    analyze_table, run_python, propose_composition, log_experiment,
)
from .agent import Agent, AgentResult, Step, ReActAgent, PlanExecuteAgent, Budget
from .memory import (
    ShortTermMemory,
    LongTermMemory,
    EmbeddingIndex,
    FileStore,
    ContextBuilder,
)
from .verifier import (
    Verifier, Verdict, CompositeVerifier, RuleVerifier, LLMJudgeVerifier,
    CallableVerifier, SchemaVerifier, UnitVerifier, CitationVerifier, Tier,
)
from .trace import Trace, TraceEvent
from .multi_agent import (
    SubTask,
    Supervisor,
    DebateAgent,
    PipelineTeam,
    run_crew,
)
from .safety import Guardrail, GuardrailResult, ActionRisk, approve, default_material_guardrail
from .sandbox import PythonSandbox

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # llm
    "ChatMessage",
    "LLMResponse",
    "LLMProvider",
    "ScriptedLLM",
    "HeuristicLLM",
    "OpenAIChatLLM",
    "build_llm_from_env",
    "extract_json",
    "DEFAULT_SYSTEM_PROMPT",
    # tools
    "Tool",
    "ToolRegistry",
    "ToolResult",
    "tool",
    "materials_toolkit",
    "all_tools",
    "ledger",
    "search_literature",
    "read_paper",
    "mp_query",
    "run_dft",
    "run_md",
    "analyze_table",
    "run_python",
    "propose_composition",
    "log_experiment",
    # agents
    "Agent",
    "AgentResult",
    "Step",
    "ReActAgent",
    "PlanExecuteAgent",
    "Budget",
    # memory
    "ShortTermMemory",
    "LongTermMemory",
    "EmbeddingIndex",
    "FileStore",
    "ContextBuilder",
    # verification
    "Verifier",
    "Verdict",
    "CompositeVerifier",
    "RuleVerifier",
    "LLMJudgeVerifier",
    "CallableVerifier",
    "SchemaVerifier",
    "UnitVerifier",
    "CitationVerifier",
    "Tier",
    # trace
    "Trace",
    "TraceEvent",
    # multi-agent
    "SubTask",
    "Supervisor",
    "DebateAgent",
    "PipelineTeam",
    "run_crew",
    # safety
    "Guardrail",
    "GuardrailResult",
    "ActionRisk",
    "approve",
    "default_material_guardrail",
    # sandbox
    "PythonSandbox",
]
