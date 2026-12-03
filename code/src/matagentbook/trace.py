"""轨迹（Trace）与可观测性。

教学要点
--------
agent 出问题的时候，**唯一能救你的就是完整的轨迹**。所以本库把每个事件都记下来：
模型输出、工具调用、验证结论、预算消耗、人类介入。轨迹可以导出 JSON/Markdown，
直接作为论文附录或实验记录（provenance）。

这就是所谓"可审计性"的最小实现：任何一条结论都能追溯到某次工具调用的某个参数。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

__all__ = ["TraceEvent", "Trace"]


@dataclass
class TraceEvent:
    kind: str  # user / thought / tool_call / observation / verifier / final / error / human
    payload: Any = None
    step: int = 0
    t: float = field(default_factory=time.time)
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_markdown(self) -> str:
        body = self.payload
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False, indent=2)
        return f"[{self.step:02d}] **{self.kind}**: {body}"


class Trace:
    """一次 agent 运行的完整记录。

    典型用法::

        trace = Trace(run_id="r001")
        trace.add("tool_call", {"name": "mp_query", "args": {...}})
        trace.summary()          # 人类可读摘要
        trace.to_json("run.json")  # 机器可读，用于复现
    """

    def __init__(self, run_id: Optional[str] = None, task: str = "") -> None:
        self.run_id = run_id or f"run-{int(time.time() * 1000)}"
        self.task = task
        self.events: List[TraceEvent] = []
        self.metrics: Dict[str, Any] = {}
        self.start = time.time()

    # ------------------------------------------------------------------ 写
    def add(self, kind: str, payload: Any = None, step: int = 0, **meta: Any) -> TraceEvent:
        ev = TraceEvent(kind=kind, payload=payload, step=step, meta=meta)
        self.events.append(ev)
        return ev

    def record_tool(self, result, step: int = 0) -> None:
        self.add(
            "tool_call",
            {"name": result.name, "args": result.args, "ok": result.ok},
            step=step,
            latency_s=round(result.latency_s, 4),
        )
        self.add("observation", result.to_observation(), step=step, name=result.name)

    # ------------------------------------------------------------------ 读
    def of_kind(self, kind: str) -> List[TraceEvent]:
        return [e for e in self.events if e.kind == kind]

    def tool_calls(self) -> List[Dict[str, Any]]:
        return [e.payload for e in self.events if e.kind == "tool_call"]

    def summary(self) -> str:
        counts: Dict[str, int] = {}
        for e in self.events:
            counts[e.kind] = counts.get(e.kind, 0) + 1
        dur = time.time() - self.start
        lines = [
            f"# Trace {self.run_id}",
            f"- task: {self.task}",
            f"- duration: {dur:.2f}s",
            f"- events: {len(self.events)}  ({', '.join(f'{k}={v}' for k, v in counts.items())})",
            f"- tool sequence: {' -> '.join(c['name'] for c in self.tool_calls()) or '(none)'}",
        ]
        for k, v in self.metrics.items():
            lines.append(f"- {k}: {v}")
        return "\n".join(lines)

    def to_markdown(self) -> str:
        head = self.summary() + "\n\n---\n"
        return head + "\n\n".join(e.to_markdown() for e in self.events)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "task": self.task,
            "metrics": self.metrics,
            "events": [asdict(e) for e in self.events],
        }

    def to_json(self, path: Optional[str] = None) -> str:
        s = json.dumps(self.to_dict(), ensure_ascii=False, indent=2, default=str)
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(s)
        return s
