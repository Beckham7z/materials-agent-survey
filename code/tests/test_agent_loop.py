"""Agent 循环测试：预算、停止条件、护栏、验证器回炉重试。"""

from __future__ import annotations

import json

import pytest

from matagentbook import (
    Agent,
    Budget,
    CompositeVerifier,
    Guardrail,
    RuleVerifier,
    ScriptedLLM,
    ToolRegistry,
    tool,
)
from matagentbook.safety import ActionRisk


@tool(risk="low")
def echo(text: str) -> str:
    """原样返回输入。

    Args:
        text: 任意文本
    """
    return f"ECHO:{text}"


@tool(risk="high")
def delete_everything(path: str) -> str:
    """危险操作（用于测试护栏）。

    Args:
        path: 路径
    """
    return f"deleted {path}"


# --------------------------------------------------------------------------------------
# 基本循环
# --------------------------------------------------------------------------------------
def test_agent_runs_tool_then_answers():
    llm = ScriptedLLM([
        {"thought": "先 echo 一下", "tool": "echo", "args": {"text": "hi"}},
        {"thought": "拿到结果", "final": "结果是 ECHO:hi"},
    ])
    res = Agent(llm=llm, tools=ToolRegistry([echo])).run("测试")
    assert res.ok
    assert res.stopped_reason == "final"
    assert "ECHO:hi" in res.output
    assert [s.tool for s in res.steps] == ["echo", None]
    assert res.trace.tool_calls()[0]["args"] == {"text": "hi"}


def test_agent_stops_at_step_budget():
    """模型永远在调工具、不给最终答案 -> 必须在预算处停下，而不是死循环。"""
    llm = ScriptedLLM([{"thought": "再调一次", "tool": "echo", "args": {"text": "x"}}])
    res = Agent(llm=llm, tools=ToolRegistry([echo]),
                budget=Budget(max_steps=3, max_consecutive_no_progress=99)).run("测试")
    assert res.stopped_reason.startswith("达到最大步数")
    assert not res.ok


def test_agent_stops_when_stuck_on_same_observation():
    """连续返回同样的观测 = 没有新信息，应触发'卡住'停止。"""
    llm = ScriptedLLM([{"thought": "再调", "tool": "echo", "args": {"text": "same"}}])
    res = Agent(llm=llm, tools=ToolRegistry([echo]),
                budget=Budget(max_steps=20, max_consecutive_no_progress=2)).run("测试")
    assert "卡住" in res.stopped_reason


def test_budget_exhausted_helper():
    b = Budget(max_steps=2, max_tool_calls=2, max_tokens=100, max_seconds=1.0)
    assert b.exhausted(2, 0, 0, 0.0).startswith("达到最大步数")
    assert b.exhausted(0, 2, 0, 0.0).startswith("达到最大工具调用")
    assert b.exhausted(0, 0, 100, 0.0).startswith("达到 token")
    assert b.exhausted(0, 0, 0, 1.0).startswith("达到时间")
    assert b.exhausted(0, 0, 0, 0.0) is None


# --------------------------------------------------------------------------------------
# 护栏：高风险工具默认不自动执行
# --------------------------------------------------------------------------------------
def test_guardrail_blocks_high_risk_without_approval(monkeypatch):
    # 在非交互测试环境里 approve() 会读 stdin；这里直接让 input 抛 EOFError
    # 来模拟"没人批准"的场景。
    monkeypatch.setattr("builtins.input", lambda *a, **k: (_ for _ in ()).throw(EOFError()))

    llm = ScriptedLLM([
        {"thought": "删掉它", "tool": "delete_everything", "args": {"path": "/data"}},
        {"thought": "换个思路", "final": "被拦住了，没有执行"},
    ])
    res = Agent(
        llm=llm,
        tools=ToolRegistry([delete_everything]),
        guardrail=Guardrail(max_risk=ActionRisk.MEDIUM),
    ).run("删掉 /data")
    assert res.ok
    assert res.trace.tool_calls() == []  # 危险工具一次都没被调用
    assert any(e.kind == "human" for e in res.trace.events)


def test_guardrail_static_check_blocks_bad_args():
    calls = Guardrail(max_risk=ActionRisk.HIGH,
                      checks=[("温度上限", lambda name, args: args.get("T", 0) <= 2000)])
    assert calls.check("run_dft", {"T": 300}).allow
    blocked = calls.check("run_dft", {"T": 9000})
    assert not blocked.allow
    assert "温度上限" in blocked.reason


# --------------------------------------------------------------------------------------
# 验证器回炉：第一次答案不通过 -> 带着反馈重来
# --------------------------------------------------------------------------------------
def test_verifier_failure_triggers_one_retry():
    checker = RuleVerifier([("必须包含答案 42", lambda c: "42" in str(c))], name="must_42")
    llm = ScriptedLLM([
        {"thought": "我先随便答", "final": "不知道"},
        {"thought": "按反馈改成 42", "final": "答案是 42"},
    ])
    res = Agent(llm=llm, tools=ToolRegistry([]), verifier=checker,
                max_verify_rounds=1).run("答案是多少")
    assert res.ok
    assert res.verdict is not None and res.verdict.ok
    kinds = [e.kind for e in res.trace.events]
    assert "verifier" in kinds
    # 验证器每轮都会跑：第一次 FAIL、重试后 PASS，共 2 次
    fails = res.trace.of_kind("verifier")
    assert len(fails) == 2
    assert fails[0].payload.startswith("FAIL")
    assert fails[1].payload.startswith("PASS")


def test_verifier_gives_up_after_max_rounds():
    checker = RuleVerifier([("永远不通过", lambda c: False)], name="never")
    llm = ScriptedLLM([{"thought": "答", "final": "随便写"}])
    res = Agent(llm=llm, tools=ToolRegistry([]), verifier=checker,
                max_verify_rounds=1, budget=Budget(max_steps=20)).run("x")
    assert not res.ok
    assert res.stopped_reason == "final"
    assert res.verdict is None or not res.verdict.ok
