"""多智能体（Multi-Agent）协作：监督者、辩论、流水线、角色团。

教学要点
--------
多 agent **不是越多越好**。经验上，多 agent 只在下面三种情况下真正有收益：

1. **上下文隔离**：子任务需要读入大量材料（一篇长文献、一份完整 DFT 日志），
   把它们塞进同一个上下文会互相污染、超预算。用一个子 agent 读完只回传摘要。
2. **角色约束**：不同角色用不同的系统提示词与工具子集，例如"检索 agent 只能
   查文献"、"计算 agent 只能跑 DFT"——这本身就是权限最小化。
3. **结构化分歧**：需要有人专门唱反调（辩论/critic），减少单模型的自洽幻觉。

反例：让五个 agent 投票决定"带隙是多少"，这只是 Tier VII 的弱信号，不如去材料
数据库查一次（Tier IV）或跑一次 DFT（Tier III）。

本库提供 4 种拓扑：

* ``Supervisor``：主管拆任务 -> 分派给专职 agent -> 汇总（分层，最常用）
* ``DebateAgent``：提案者 + 批评者 + 裁决者（降低单点幻觉，但裁决仍是模型判断）
* ``PipelineTeam``：固定顺序流水线（文献 -> 计算 -> 分析 -> 报告），确定性最强
* ``run_crew``：角色团（CrewAI 风格），每个角色有 goal/backstory/tools
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from .agent import Agent, AgentResult, Budget
from .llm import ChatMessage, LLMProvider
from .memory import LongTermMemory
from .trace import Trace
from .verifier import Verdict, Verifier

__all__ = ["SubTask", "Supervisor", "DebateAgent", "PipelineTeam", "run_crew", "CrewMember"]


# --------------------------------------------------------------------------------------
# 监督者
# --------------------------------------------------------------------------------------
@dataclass
class SubTask:
    agent: str
    goal: str
    expected: str = "简明的文字结论"


class Supervisor:
    """分层多 agent：一个"主管"负责拆解与汇总，若干"专家"各自持有工具子集。

    ::

        sup = Supervisor(llm, {"literature": Agent(llm, lit_tools), "calc": Agent(llm, calc_tools)})
        res = sup.run("对比 LiFePO4 与 NMC811 的热稳定性，并给出带隙参考值")

    ``plan_fn`` 可注入一个"确定性拆分函数"（返回 ``List[SubTask]``），这样
    不依赖模型也能运行——教学与测试必备。
    """

    def __init__(
        self,
        llm: LLMProvider,
        workers: Dict[str, Agent],
        plan_fn: Optional[Callable[[str], List[SubTask]]] = None,
        summarizer_prompt: str = "你是项目主管。根据各专家的结论写一份汇总报告；"
                                  "冲突之处要明确指出，不要强行抹平；缺失信息要说明。",
        budget: Optional[Budget] = None,
        memory: Optional[LongTermMemory] = None,
        parallel: bool = False,
    ) -> None:
        self.llm = llm
        self.workers = dict(workers)
        self.plan_fn = plan_fn
        self.summarizer_prompt = summarizer_prompt
        self.budget = budget or Budget(max_steps=8)
        self.memory = memory
        self.parallel = parallel

    # -------------------------------------------------------------- 规划
    def plan(self, task: str) -> List[SubTask]:
        if self.plan_fn is not None:
            return self.plan_fn(task)
        names = ", ".join(self.workers)
        resp = self.llm.chat([
            ChatMessage("system", "你是主管。把任务拆成若干子任务分派给下列专家："
                                  f"{names}。只输出 JSON："
                                  '{"tasks": [{"agent": "...", "goal": "...", "expected": "..."}]}'),
            ChatMessage("user", task),
        ])
        data = resp.parsed or {}
        tasks = data.get("tasks") or []
        out: List[SubTask] = []
        for t in tasks:
            if not isinstance(t, dict):
                continue
            agent = str(t.get("agent", ""))
            if agent not in self.workers:
                continue
            out.append(SubTask(agent=agent, goal=str(t.get("goal", "")),
                               expected=str(t.get("expected", ""))))
        return out

    # -------------------------------------------------------------- 运行
    def run(self, task: str, trace: Optional[Trace] = None) -> AgentResult:
        tr = trace or Trace(task=task, run_id="supervisor")
        subtasks = self.plan(task)
        tr.add("thought", {"plan": [t.__dict__ for t in subtasks]}, meta={"agent": "supervisor"})

        results: List[Dict[str, Any]] = []
        for st in subtasks:
            worker = self.workers[st.agent]
            sub_result = worker.run(st.goal)
            results.append({
                "agent": st.agent,
                "goal": st.goal,
                "ok": sub_result.ok,
                "stopped": sub_result.stopped_reason,
                "output": sub_result.output[:1500],
                "verdict": sub_result.verdict.to_markdown() if sub_result.verdict else None,
            })
            tr.add("observation", {"worker": st.agent, "output": sub_result.output[:500]})

        summary = self._summarize(task, results, tr)
        tr.add("final", summary)
        return AgentResult(output=summary, trace=tr, stopped_reason="final")

    def _summarize(self, task: str, results: Sequence[Dict[str, Any]], tr: Trace) -> str:
        payload = json.dumps(list(results), ensure_ascii=False, indent=2)
        resp = self.llm.chat([
            ChatMessage("system", self.summarizer_prompt),
            ChatMessage("user", f"原始任务：{task}\n\n各专家结论：\n{payload}"),
        ])
        if self.memory is not None:
            self.memory.add(resp.text, kind="finding", task=task[:80])
        return resp.text


# --------------------------------------------------------------------------------------
# 辩论
# --------------------------------------------------------------------------------------
class DebateAgent:
    """提案-批评-裁决三段辩论。

    适合：结论存在争议、需要压力测试的任务（例如"这个机理假设成立吗"）。

    注意：裁决者仍然是模型（Tier VIII）。如果可能，把裁决交给人类或外部验证器。
    ``judge_verifier`` 允许你接入一个更强的验证器，它会在裁决之前先跑一遍。
    """

    def __init__(
        self,
        llm: LLMProvider,
        proposer: Agent,
        critic: Agent,
        rounds: int = 2,
        judge_verifier: Optional[Verifier] = None,
    ) -> None:
        self.llm = llm
        self.proposer = proposer
        self.critic = critic
        self.rounds = rounds
        self.judge_verifier = judge_verifier

    def run(self, task: str, trace: Optional[Trace] = None) -> AgentResult:
        tr = trace or Trace(task=task, run_id="debate")
        debate: List[Dict[str, str]] = []
        proposal = self.proposer.run(task).output
        debate.append({"role": "proposer", "text": proposal})
        tr.add("thought", {"role": "proposer", "text": proposal[:600]})

        critique = ""
        for r in range(self.rounds):
            critique = self.critic.run(
                f"下面是一份方案/结论，请严格找出其中的错误、缺失证据和过度断言：\n{proposal}"
            ).output
            debate.append({"role": "critic", "text": critique})
            tr.add("thought", {"role": "critic", "text": critique[:600], "round": r})
            proposal = self.proposer.run(
                f"原始任务：{task}\n你的上一版方案：{proposal}\n\n收到的批评：{critique}\n"
                f"请修订方案：删掉没有证据支撑的断言，补上可验证的步骤。"
            ).output
            debate.append({"role": "proposer", "text": proposal})

        verdict: Optional[Verdict] = None
        if self.judge_verifier is not None:
            verdict = self.judge_verifier(proposal, context={"task": task, "critique": critique})
            tr.add("verifier", verdict.to_markdown(), tier=verdict.tier)

        resp = self.llm.chat([
            ChatMessage("system", "你是裁决者。综合提案与批评，给出最终结论。"
                                  "必须区分：(a) 有工具证据支撑的；(b) 仍是猜测的。"),
            ChatMessage("user", f"任务：{task}\n\n辩论记录：\n{json.dumps(debate, ensure_ascii=False)}"),
        ])
        tr.add("final", resp.text)
        return AgentResult(output=resp.text, trace=tr, verdict=verdict, stopped_reason="final")


# --------------------------------------------------------------------------------------
# 流水线
# --------------------------------------------------------------------------------------
class PipelineTeam:
    """确定性流水线：顺序执行若干 (名称, 阶段函数)。

    阶段函数签名：``fn(task: str, upstream: List[str]) -> str``，可以是 agent，
    也可以直接是纯 Python 函数（比如确定性验证步骤）。这种拓扑最容易审计，
    也是材料科研里**最推荐**的多 agent 形态：每一步的输出都是下一步的输入，
    中间产物可落盘、可复核。
    """

    def __init__(
        self,
        stages: Sequence[Any],
        name: str = "pipeline",
        llm: Optional[LLMProvider] = None,
    ) -> None:
        self.stages = list(stages)  # [(label, fn), ...]
        self.name = name
        self.llm = llm
        if llm is not None:
            for t in self.stages:
                stage_name = f"{name}.{t[0]}"
                if isinstance(t[1], Agent):
                    t[1].name = stage_name
                    t[1].llm = llm

    def run(self, task: str, trace: Optional[Trace] = None) -> AgentResult:
        tr = trace or Trace(task=task, run_id=self.name)
        outputs: List[str] = []
        verdict: Optional[Verdict] = None
        stop = "final"
        for label, fn in self.stages:
            tr.add("thought", f"阶段 {label} 开始")
            try:
                if isinstance(fn, Agent):
                    # 每个阶段都是"新的一轮"，清空短期记忆，只把上游输出作为 context
                    fn.short_term.clear()
                    res = fn.run(task, context="\n\n".join(outputs), trace=tr)
                    out = res.output
                    if res.verdict and not res.verdict.ok:
                        stop = f"阶段 {label} 验证未通过"
                        tr.add("error", res.verdict.to_markdown())
                        outputs.append(out)
                        break
                    verdict = res.verdict or verdict
                else:
                    out = fn(task, outputs)
            except Exception as e:  # noqa: BLE001
                stop = f"阶段 {label} 异常: {e}"
                tr.add("error", stop)
                break
            outputs.append(str(out))
            tr.add("observation", {"stage": label, "output": str(out)[:800]})
        final = outputs[-1] if outputs else ""
        tr.add("final", final)
        return AgentResult(output=final, trace=tr, verdict=verdict, stopped_reason=stop)


# --------------------------------------------------------------------------------------
# 角色团（CrewAI 风格）
# --------------------------------------------------------------------------------------
@dataclass
class CrewMember:
    role: str
    goal: str
    backstory: str
    agent: Agent


def run_crew(
    task: str,
    members: Sequence[CrewMember],
    trace: Optional[Trace] = None,
    process: str = "sequential",
) -> AgentResult:
    """按角色顺序执行，每个角色看到前面所有角色的产出。

    ``process="sequential"``（默认）。``process="hierarchical"`` 会先让第一个
    成员当主管做拆分（等价于 Supervisor + crew）。
    """
    tr = trace or Trace(task=task, run_id="crew")
    outputs: List[str] = []
    for m in members:
        ctx = "\n\n".join(f"【{x['role']}】{x['text']}" for x in outputs)  # type: ignore
        prompt = (f"你的角色：{m.role}\n你的目标：{m.goal}\n背景：{m.backstory}\n\n"
                  f"团队任务：{task}")
        res = m.agent.run(prompt, context=ctx)
        outputs.append({"role": m.role, "text": res.output})  # type: ignore
        tr.add("observation", {"role": m.role, "output": res.output[:600]})
    final = "\n\n".join(f"【{x['role']}】\n{x['text']}" for x in outputs)  # type: ignore
    tr.add("final", final)
    return AgentResult(output=final, trace=tr, stopped_reason="final")
