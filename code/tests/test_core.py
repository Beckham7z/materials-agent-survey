"""核心层测试：LLM 抽象、工具系统、轨迹。

这些测试**全部离线**，不需要任何 API Key——这正是本库的设计目标之一：
单元测试里 agent 的行为必须完全可复现。
"""

from __future__ import annotations

import json

import pytest

from matagentbook import (
    ChatMessage,
    ScriptedLLM,
    ToolRegistry,
    Trace,
    extract_json,
    tool,
)


# --------------------------------------------------------------------------------------
# JSON 解析的鲁棒性（模型输出经常不干净，这是 agent 工程里最常见的坑）
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "text,expect_tool",
    [
        ('{"thought": "x", "tool": "f", "args": {}}', "f"),
        ('```json\n{"thought": "x", "tool": "f", "args": {}}\n```', "f"),
        ('好的，我来调用工具：\n{"thought": "x", "tool": "f", "args": {}}\n', "f"),
        ("{'thought': 'x', 'tool': 'f', 'args': {}}", "f"),
        ('{"thought": "x", "tool": "f", "args": {},}', "f"),
    ],
)
def test_extract_json_tolerates_model_noise(text, expect_tool):
    parsed = extract_json(text)
    assert parsed is not None
    assert parsed["tool"] == expect_tool


def test_extract_json_returns_none_on_garbage():
    assert extract_json("我无法回答这个问题") is None
    assert extract_json("") is None


# --------------------------------------------------------------------------------------
# @tool 装饰器：从签名和 docstring 生成 schema
# --------------------------------------------------------------------------------------
def test_tool_schema_from_signature():
    @tool
    def add(a: float, b: float, scale: int = 1) -> float:
        """两数相加。

        Args:
            a: 第一个数
            b: 第二个数
            scale: 缩放因子
        """
        return (a + b) * scale

    schema = add.schema()
    assert schema["name"] == "add"
    assert schema["description"] == "两数相加。"
    props = schema["parameters"]["properties"]
    assert props["a"]["type"] == "number"
    assert props["b"]["description"] == "第二个数"
    assert props["scale"]["default"] == 1
    assert schema["parameters"]["required"] == ["a", "b"]


# --------------------------------------------------------------------------------------
# 工具的失败必须是"给模型看的"，不能炸掉整个循环
# --------------------------------------------------------------------------------------
def test_tool_error_is_reported_not_raised():
    @tool
    def boom(x: int) -> int:
        """总会抛异常。"""
        raise ValueError("内部炸了")

    reg = ToolRegistry([boom])
    res = reg.call("boom", {"x": 1})
    assert not res.ok
    assert "ValueError" in res.error
    assert res.details and "Traceback" in res.details


def test_tool_wrong_args_gives_actionable_message():
    @tool
    def needs_two(a: int, b: int) -> int:
        """需要两个参数。"""
        return a + b

    res = ToolRegistry([needs_two]).call("needs_two", {"a": 1})
    assert not res.ok
    assert "参数不匹配" in res.error
    assert "b" in res.error  # 错误信息里必须告诉模型缺什么


def test_unknown_tool_lists_available():
    @tool
    def hello() -> str:
        """打招呼。"""
        return "hi"

    res = ToolRegistry([hello]).call("nope")
    assert not res.ok
    assert "hello" in res.error


def test_registry_cache_prevents_duplicate_work():
    calls = {"n": 0}

    @tool
    def counter(x: int) -> str:
        """数调用次数。"""
        calls["n"] += 1
        return f"call#{calls['n']}"

    reg = ToolRegistry([counter])
    r1 = reg.call("counter", {"x": 1})
    r2 = reg.call("counter", {"x": 1})
    assert r1.output == r2.output == "call#1"
    assert calls["n"] == 1
    assert r2.details == "cache hit"


def test_registry_allowed_subset_blocks_tools():
    @tool
    def read_only() -> str:
        """只读。"""
        return "ok"

    @tool
    def dangerous() -> str:
        """危险。"""
        return "bad"

    reg = ToolRegistry([read_only, dangerous], allowed=["read_only"])
    assert not reg.call("dangerous").ok
    assert reg.call("read_only").ok
    assert [s["name"] for s in reg.schemas()] == ["read_only"]


# --------------------------------------------------------------------------------------
# ScriptedLLM 与轨迹
# --------------------------------------------------------------------------------------
def test_scripted_llm_replays_and_records_calls():
    llm = ScriptedLLM([{"thought": "t", "final": "done"}])
    msgs = [ChatMessage("user", "hello")]
    r1 = llm.chat(msgs)
    assert r1.parsed == {"thought": "t", "final": "done"}
    r2 = llm.chat(msgs)  # repeat_last=True -> 重复最后一条
    assert r2.parsed == r1.parsed
    assert len(llm.calls) == 2
    assert r1.cost_tokens > 0


def test_trace_serialization_roundtrip(tmp_path):
    tr = Trace(task="t", run_id="r1")
    tr.add("thought", "想一想")
    tr.add("observation", "看到了")
    tr.metrics["tokens"] = 10

    out = tmp_path / "trace.json"
    tr.to_json(str(out))
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["run_id"] == "r1"
    assert len(data["events"]) == 2
    assert data["metrics"]["tokens"] == 10
    assert "tool sequence" in tr.summary()
