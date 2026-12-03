"""Agent 主循环：ReAct、Plan-Execute 与通用 Agent 类。

教学要点
--------
一个 agent = **一次循环**：模型输出 -> 解析出动作 -> 执行 -> 把结果写回上下文 -> 再来。

真正把 agent 做出工程价值的，是循环外面那几圈：

* **预算**：最多几步、最多几次工具调用、最多多少 token、最多多少美元。
  没有预算的 agent 会无限循环（这是 AutoGPT 时代最常见的失败）。
* **轨迹**：每一步都进 ``Trace``，出问题时能复盘。
* **验证器**：最终答案/中间结论必须过验证器才算完成（这是本库相对一般教程
  最大的差别）。
* **护栏**：高风险工具必须先批准。
* **停止条件**：拿到 final、达到预算、或者卡住（连续 k 步没有新信息）就停。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .llm import (
    ChatMessage,
    DEFAULT_SYSTEM_PROMPT,
    LLMProvider,
    LLMResponse,
)
from .memory import LongTermMemory, ShortTermMemory
from .safety import ActionRisk, Guardrail
from .tools import ToolRegistry, ToolResult
from .trace import Trace
from .verifier import CompositeVerifier, Verdict, Verifier

__all__ = [
    "Step",
    "AgentResult",
    "Agent",
    "ReActAgent",
    "PlanExecuteAgent",
    "Budget",
    "StopCondition",
]


# --------------------------------------------------------------------------------------
# 预算
# --------------------------------------------------------------------------------------
@dataclass
class Budget:
    """一次运行的资源上限。默认值刻意保守，够跑教学 demo。"""

    max_steps: int = 12
    max_tool_calls: int = 15
    max_tokens: int = 60000
    max_seconds: float = 600.0
    max_consecutive_no_progress: int = 2

    def exhausted(self, steps: int, tool_calls: int, tokens: int, seconds: float) -> Optional[str]:
        if steps >= self.max_steps:
            return f"达到最大步数 {self.max_steps}"
        if tool_calls >= self.max_tool_calls:
            return f"达到最大工具调用次数 {self.max_tool_calls}"
        if tokens >= self.max_tokens:
            return f"达到 token 预算 {self.max_tokens}"
        if seconds >= self.max_seconds:
            return f"达到时间预算 {self.max_seconds:.0f}s"
        return None

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


# --------------------------------------------------------------------------------------
# 步与结果
# --------------------------------------------------------------------------------------
@dataclass
class Step:
    index: int
    thought: str = ""
    tool: Optional[str] = None
    args: Dict[str, Any] = field(default_factory=dict)
    observation: str = ""
    ok: bool = True
    latency_s: float = 0.0


@dataclass
class AgentResult:
    output: str
    steps: List[Step] = field(default_factory=list)
    trace: Optional[Trace] = None
    verdict: Optional[Verdict] = None
    stopped_reason: str = "final"
    tokens: int = 0
    seconds: float = 0.0
    memory: Optional[LongTermMemory] = None

    @property
    def ok(self) -> bool:
        return self.stopped_reason == "final" and (self.verdict is None or self.verdict.ok)

    def report(self) -> str:
        lines = [
            "# Agent 运行报告",
            f"- 结果状态: {'PASS' if self.ok else 'FAIL'}  (停止原因: {self.stopped_reason})",
            f"- token 消耗: {self.tokens}",
            f"- 用时: {self.seconds:.2f}s",
            f"- 步数: {len(self.steps)}",
        ]
        if self.verdict is not None:
            lines.append(f"- 验证结论: {self.verdict.to_markdown()}")
        lines.append("\n## 最终输出\n" + self.output)
        lines.append("\n## 轨迹")
        for s in self.steps:
            if s.tool:
                lines.append(f"{s.index:02d}. 思考: {s.thought}\n    调用 {s.tool}({json.dumps(s.args, ensure_ascii=False)})"
                             f" -> {'OK' if s.ok else 'ERR'} {s.observation[:200]}")
            else:
                lines.append(f"{s.index:02d}. 思考: {s.thought}\n    输出: {s.observation[:200]}")
        return "\n".join(lines)


# --------------------------------------------------------------------------------------
# 通用 Agent
# --------------------------------------------------------------------------------------
class Agent:
    """通用 ReAct 风格 agent。

    参数
    ----
    llm
        任何 ``LLMProvider``。
    tools
        ``ToolRegistry``。
    system_prompt
        系统提示词，默认可直接用于科研任务。
    verifier
        可选。最终答案会过这个验证器；不通过则把失败原因写回上下文再试一次。
    guardrail
        可选。工具调用前的安全检查。
    memory
        可选。``LongTermMemory``，会把验证通过的结论写回去。
    budget
        资源上限。
    max_verify_rounds
        验证失败后允许"带着反馈重试"的轮数（默认 1 轮，避免 agent 无限自我修补）。
    verbose
        把每一步打到 stdout，教学时很有用。
    """

    def __init__(
        self,
        llm: LLMProvider,
        tools: Optional[ToolRegistry] = None,
        system_prompt: Optional[str] = None,
        verifier: Optional[Verifier] = None,
        guardrail: Optional[Guardrail] = None,
        memory: Optional[LongTermMemory] = None,
        short_term: Optional[ShortTermMemory] = None,
        budget: Optional[Budget] = None,
        name: str = "agent",
        max_verify_rounds: int = 1,
        verbose: bool = False,
    ) -> None:
        self.llm = llm
        self.tools = tools or ToolRegistry([])
        self.system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
        self.verifier = verifier
        self.guardrail = guardrail
        self.memory = memory
        self.short_term = short_term or ShortTermMemory(max_messages=14)
        self.budget = budget or Budget()
        self.name = name
        self.max_verify_rounds = max_verify_rounds
        self.verbose = verbose

    # ------------------------------------------------------------------ 工具描述
    def _tools_block(self) -> str:
        schemas = self.tools.schemas()
        if not schemas:
            return "【可用工具】当前没有任何工具，只能直接给出最终答案。"
        return "【可用工具】\n" + json.dumps(schemas, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------ 单轮
    def _act(self, messages: Sequence[ChatMessage]) -> LLMResponse:
        return self.llm.chat(
            messages,
            tools=self.tools.schemas(),
            temperature=0.0,
            stop=None,
        )

    def _parse_action(self, resp: LLMResponse) -> Dict[str, Any]:
        if resp.parsed:
            return resp.parsed
        from .llm import extract_json
        parsed = extract_json(resp.text)
        if parsed:
            return parsed
        # 解析失败：把模型输出当成"没有结构化动作"，直接当最终答案处理
        return {"thought": "", "final": resp.text}

    # ------------------------------------------------------------------ 主循环
    def run(self, task: str, context: Optional[str] = None, trace: Optional[Trace] = None) -> AgentResult:
        t0 = time.time()
        tr = trace or Trace(task=task)
        tr.add("user", task)
        self.short_term.append(ChatMessage("user", task))

        budget = self.budget
        steps = 0
        tool_calls = 0
        tokens = 0
        no_progress = 0
        last_obs: Optional[str] = None
        step_log: List[Step] = []
        stop = "final"
        output = ""
        verdict: Optional[Verdict] = None
        verify_rounds = 0

        while True:
            reason = budget.exhausted(steps, tool_calls, tokens, time.time() - t0)
            if reason:
                stop = reason
                tr.add("error", reason, step=steps)
                break
            if no_progress >= budget.max_consecutive_no_progress:
                stop = "卡住：连续多步没有新信息"
                tr.add("error", stop, step=steps)
                break

            messages: List[ChatMessage] = [ChatMessage("system", self.system_prompt)]
            if self.tools.schemas():
                messages.append(ChatMessage("system", self._tools_block()))
            messages.append(ChatMessage("system", f"【当前任务】{task}"))
            if context:
                messages.append(ChatMessage("system", f"【背景资料】{context[:6000]}"))
            if self.memory is not None:
                mem = self.memory.as_context(task + " " + (last_obs or ""), top_k=3)
                if mem:
                    messages.append(ChatMessage("system", mem))
            messages.extend(self.short_term.messages())
            tr.add("llm_messages", {"n_messages": len(messages),
                                    "chars": sum(len(m.content) for m in messages)}, step=steps)

            resp = self._act(messages)
            tokens += resp.cost_tokens
            action = self._parse_action(resp)
            thought = str(action.get("thought", ""))
            tr.add("thought", thought or resp.text[:300], step=steps)

            # ---- 工具调用分支
            if "tool" in action and action.get("tool"):
                name = str(action["tool"])
                args = action.get("args") or {}
                if not isinstance(args, dict):
                    args = {}
                tool_def = self.tools.get(name)
                risk = tool_def.risk if tool_def else ActionRisk.LOW

                if self.guardrail is not None:
                    g = self.guardrail.check(name, args, risk)
                    if not g.allow:
                        obs = f"BLOCKED: {g.reason}"
                        tr.add("human" if g.requires_human else "error", obs, step=steps)
                        self.short_term.append(ChatMessage(
                            "system", f"工具 {name} 被安全护栏阻止：{g.reason}。请改用其它方式或说明无法完成。"))
                        steps += 1
                        no_progress += 1
                        continue

                res = self.tools.call(name, args)
                tool_calls += 1
                tr.record_tool(res, step=steps)
                obs = res.to_observation()
                step_log.append(Step(index=steps, thought=thought, tool=name, args=args,
                                     observation=obs, ok=res.ok, latency_s=res.latency_s))
                self.short_term.append(ChatMessage("assistant", json.dumps(
                    {"thought": thought, "tool": name, "args": args}, ensure_ascii=False)))
                self.short_term.append(ChatMessage("tool", obs, name=name))
                steps += 1
                if last_obs == obs:
                    no_progress += 1
                else:
                    no_progress = 0
                last_obs = obs
                if self.verbose:
                    print(f"[{steps:02d}] {name}({args}) -> {'OK' if res.ok else 'ERR'}")
                continue

            # ---- 最终答案分支
            candidate = str(action.get("final", resp.text))
            output = candidate

            if self.verifier is not None:
                v = self.verifier(candidate, context={"task": task, "trace": tr})
                tr.add("verifier", v.to_markdown(), step=steps, tier=v.tier)
                if not v.ok:
                    verdict = v  # 记下来：最终答案没过验证
                    if verify_rounds < self.max_verify_rounds:
                        verify_rounds += 1
                        steps += 1
                        self.short_term.append(ChatMessage("assistant", candidate))
                        self.short_term.append(ChatMessage(
                            "system", f"【验证未通过】{v.reason}。请修正后重新给出最终答案，"
                                      f"或补充能通过的证据（工具调用）。"))
                        if self.memory is not None:
                            self.memory.add(f"验证失败：{v.reason}", kind="failure",
                                            step=steps, tier=v.tier)
                        if self.verbose:
                            print(f"[{steps:02d}] 验证失败（Tier {v.tier}）：{v.reason}")
                        last_obs = None
                        no_progress = 0
                        continue
                    # 重试用完还不通过：接受这个答案，但**状态记为未验证通过**
                    if self.verbose:
                        print(f"[{steps:02d}] 验证重试已用完，答案仍未通过验证：{v.reason}")
                else:
                    verdict = v

            tr.add("final", output, step=steps)
            step_log.append(Step(index=steps, thought=thought, tool=None,
                                 observation=output))
            steps += 1
            break

        if self.memory is not None and stop == "final":
            self.memory.add(output, kind="finding", task=task[:80],
                            tier=(verdict.tier if verdict else None))
        res = AgentResult(
            output=output,
            steps=step_log, trace=tr, verdict=verdict, stopped_reason=stop,
            tokens=tokens, seconds=time.time() - t0, memory=self.memory,
        )
        tr.metrics.update({"tokens": tokens, "tool_calls": tool_calls,
                           "seconds": round(res.seconds, 2), "stopped": stop})
        if self.verbose:
            print(res.report())
        return res


# --------------------------------------------------------------------------------------
# ReAct：显式 Thought / Action / Observation 三段式提示
# --------------------------------------------------------------------------------------
REACT_PROMPT = """你是一个科研 agent，遵循 ReAct 模式工作。

每轮严格输出一个 JSON，二选一：
A) 调用工具：{"thought": "<为什么调用它>", "tool": "<工具名>", "args": {...}}
B) 结束：    {"thought": "<为什么可以结束了>", "final": "<答案>"}

要求：
1. thought 必须说明"我在验证什么/我还缺什么信息"，不要写无信息量的套话。
2. 每次只用 1 个工具，参数必须给出具体值（不要写"待定"）。
3. 数值结论必须来自工具返回；没查到就说没查到，不要用记忆里的数字凑。
4. 最终答案里每个关键结论后面用 [来源: 工具名(参数)] 标注出处。
5. 不要重复调用相同参数；如果某个工具返回相同结果，换思路或结束。"""


class ReActAgent(Agent):
    """ReAct 变体：提示词强调"思考-行动-观察"，并要求结论标注来源。"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("system_prompt", REACT_PROMPT)
        kwargs.setdefault("name", "react")
        super().__init__(*args, **kwargs)


# --------------------------------------------------------------------------------------
# Plan-Execute：先出计划，再逐步执行，最后汇总
# --------------------------------------------------------------------------------------
PLANNER_PROMPT = """你是一个科研任务规划器。先只输出计划，不要执行。

输出 JSON：{"steps": ["步骤1", "步骤2", ...], "success_criteria": "<怎样算成功>"}
每个步骤必须是"调用哪个工具做什么"或"基于已有信息做什么判断"。
步骤数控制在 3-8 个。"""

EXECUTOR_PROMPT = """你是执行器。你会拿到一份计划，以及到目前为止的执行记录。
每次只执行**计划的下一步**，输出 JSON：
{"thought": "...", "tool": "<工具名>", "args": {...}}  或  {"thought": "...", "final": "<最终答案>"}
完成全部步骤后给出 final，并在 final 中说明哪些步骤成功、哪些失败。"""


@dataclass
class Plan:
    steps: List[str] = field(default_factory=list)
    success_criteria: str = ""


class PlanExecuteAgent(Agent):
    """Plan-and-Execute 变体：**先规划再执行**。

    与 ReAct 的区别（也是优劣点）：

    * 优点：计划可被人审阅（可审计）、步骤少时更省 token、适合多工具长流程。
    * 缺点：计划一旦错误会一路错下去；真实科研任务常常需要"边做边改计划"，
      所以本实现允许在执行中偏离计划（执行器可以自由选工具），并且会记录
      偏离情况。
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("system_prompt", EXECUTOR_PROMPT)
        kwargs.setdefault("name", "plan-execute")
        super().__init__(*args, **kwargs)
        self.plan: Optional[Plan] = None

    def make_plan(self, task: str, trace: Optional[Trace] = None) -> Plan:
        tools_block = self._tools_block()
        resp = self.llm.chat([
            ChatMessage("system", PLANNER_PROMPT),
            ChatMessage("system", tools_block),
            ChatMessage("user", task),
        ])
        data = resp.parsed or {}
        steps = data.get("steps") or []
        if not isinstance(steps, list):
            steps = [str(steps)]
        plan = Plan(steps=[str(s) for s in steps], success_criteria=str(data.get("success_criteria", "")))
        self.plan = plan
        if trace is not None:
            trace.add("thought", {"plan": plan.steps, "success_criteria": plan.success_criteria})
        return plan

    def run(self, task: str, context: Optional[str] = None, trace: Optional[Trace] = None) -> AgentResult:
        tr = trace or Trace(task=task)
        plan = self.make_plan(task, tr)
        plan_ctx = "【已批准的计划】\n" + "\n".join(f"{i+1}. {s}" for i, s in enumerate(plan.steps))
        plan_ctx += f"\n【成功标准】{plan.success_criteria}"
        merged = ((context + "\n\n") if context else "") + plan_ctx
        res = super().run(task, context=merged, trace=tr)
        res.trace.metrics["plan_steps"] = len(plan.steps)
        return res
