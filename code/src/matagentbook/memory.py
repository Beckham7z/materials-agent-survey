"""记忆与上下文管理。

教学要点
--------
上下文窗口是 agent 最稀缺的资源。常见做法与取舍：

======================  ==========================  =============================
机制                    解决什么问题                主要缺点
======================  ==========================  =============================
ShortTermMemory        对话/观测越积越长            只保留最近 N 条（滑动窗口），早期
                                                    信息会丢
滚动摘要               既要长又要省                 摘要本身会丢细节、会引入幻觉，
                                                    且需要一次额外的模型调用
LongTermMemory+检索    跨会话记住实验结论/偏好     检索召回不准时会污染推理
文件系统（FileStore）  长任务的中间产物（日志、结构 需要好的命名规范，否则变成垃圾场
                        文件、diff）
======================  ==========================  =============================

一个实用的默认策略（本库 ``ContextBuilder`` 的默认值）：

1. system prompt（固定）
2. 任务说明（固定）
3. 长期记忆检索结果（top-k，按相似度排序，带来源标注）
4. 最近若干条短期消息（滑动窗口）
5. 当前观察
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from .llm import ChatMessage

__all__ = [
    "ShortTermMemory",
    "LongTermMemory",
    "EmbeddingIndex",
    "FileStore",
    "ContextBuilder",
]


# --------------------------------------------------------------------------------------
# 短期记忆：滑动窗口 + 可选摘要
# --------------------------------------------------------------------------------------
class ShortTermMemory:
    """滑动窗口式短期记忆。

    ``max_messages`` 限制消息条数；``summarizer`` 可选，给一个
    ``Callable[[List[ChatMessage]], str]``，被挤出的消息会被压缩成一条摘要
    并放到窗口最前面（``keep_summary=True``）。
    """

    def __init__(
        self,
        max_messages: int = 12,
        summarizer: Optional[Callable[[Sequence[ChatMessage]], str]] = None,
    ) -> None:
        self.max_messages = max_messages
        self.summarizer = summarizer
        self._msgs: List[ChatMessage] = []
        self._summary: str = ""

    def append(self, msg: ChatMessage) -> None:
        self._msgs.append(msg)
        self._compact()

    def extend(self, msgs: Iterable[ChatMessage]) -> None:
        for m in msgs:
            self._msgs.append(m)
        self._compact()

    def _compact(self) -> None:
        overflow = len(self._msgs) - self.max_messages
        if overflow <= 0:
            return
        evicted = self._msgs[:overflow]
        self._msgs = self._msgs[overflow:]
        if self.summarizer is not None:
            try:
                new = self.summarizer(evicted)
                self._summary = (self._summary + "\n" + new).strip()
            except Exception:  # 摘要失败不能影响主流程
                pass

    def messages(self) -> List[ChatMessage]:
        out: List[ChatMessage] = []
        if self._summary:
            out.append(ChatMessage("system", f"【早前对话摘要】{self._summary}"))
        out.extend(self._msgs)
        return out

    def clear(self) -> None:
        self._msgs.clear()
        self._summary = ""

    def __len__(self) -> int:
        return len(self._msgs)

    @property
    def summary(self) -> str:
        return self._summary

    def __repr__(self) -> str:
        return f"ShortTermMemory(n={len(self._msgs)}, max={self.max_messages}, summary={bool(self._summary)})"


# --------------------------------------------------------------------------------------
# 向量索引：零依赖的"哈希 + 词袋"相似度
# --------------------------------------------------------------------------------------
_TOKEN = re.compile(r"[A-Za-z]+|\d+\.?\d*|[\u4e00-\u9fff]")


def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN.findall(text or "")]


def _hash_vec(tokens: Sequence[str], dim: int = 256) -> List[float]:
    """把词袋哈希到固定维度（hashing trick），零依赖、确定性、可复现。

    这不是语义嵌入，召回质量远不如真正的 embedding 模型；但在教学和小规模
    材料术语（"LiFePO4"、"带隙"、"VASP"）上够用，且**没有网络依赖**。
    生产环境请换成 ``sentence-transformers`` 或厂商 embedding API。
    """
    vec = [0.0] * dim
    for t in tokens:
        h = hash(t) % dim
        vec[h] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class EmbeddingIndex:
    """极简向量索引，支持 add / search。可注入自定义 embedder。"""

    def __init__(self, embedder: Optional[Callable[[str], Sequence[float]]] = None,
                 dim: int = 256) -> None:
        self.embedder = embedder or (lambda s: _hash_vec(_tokenize(s), dim))
        self._items: List[Dict[str, Any]] = []

    def add(self, text: str, meta: Optional[Dict[str, Any]] = None) -> int:
        vec = list(self.embedder(text))
        self._items.append({"text": text, "meta": dict(meta or {}), "vec": vec})
        return len(self._items) - 1

    def search(self, query: str, top_k: int = 5, min_score: float = 0.0) -> List[Dict[str, Any]]:
        qv = list(self.embedder(query))
        scored = [
            {"text": it["text"], "meta": it["meta"], "score": _cosine(qv, it["vec"])}
            for it in self._items
        ]
        scored.sort(key=lambda d: d["score"], reverse=True)
        return [d for d in scored[:top_k] if d["score"] >= min_score]

    def __len__(self) -> int:
        return len(self._items)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self._items, f, ensure_ascii=False)

    def load(self, path: str) -> "EmbeddingIndex":
        with open(path, encoding="utf-8") as f:
            self._items = json.load(f)
        return self


# --------------------------------------------------------------------------------------
# 长期记忆
# --------------------------------------------------------------------------------------
@dataclass
class MemoryRecord:
    text: str
    kind: str = "note"  # note / experiment / finding / preference / failure
    meta: Dict[str, Any] = field(default_factory=dict)
    ts: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


class LongTermMemory:
    """长期记忆：向量检索 + 结构化记录 + 可选落盘。

    与短期记忆的区别：短期记忆是"这次对话里说了什么"，长期记忆是"我作为
    这个 agent 学到了什么"——包括失败的实验、被否掉的假设、用户偏好。
    记录**失败**和**负面结果**往往比记录成功更有价值（见综述 §11.4）。
    """

    def __init__(self, index: Optional[EmbeddingIndex] = None, path: Optional[str] = None) -> None:
        self.index = index or EmbeddingIndex()
        self.records: List[MemoryRecord] = []
        self.path = path
        if path and os.path.exists(path):
            self.load(path)

    def add(self, text: str, kind: str = "note", **meta: Any) -> MemoryRecord:
        rec = MemoryRecord(text=text, kind=kind, meta=meta)
        self.records.append(rec)
        self.index.add(text, {"kind": kind, "idx": len(self.records) - 1, **meta})
        if self.path:
            self.save(self.path)
        return rec

    def recall(self, query: str, top_k: int = 3, kinds: Optional[Iterable[str]] = None) -> List[MemoryRecord]:
        hits = self.index.search(query, top_k=top_k * 3 if kinds else top_k)
        out: List[MemoryRecord] = []
        for h in hits:
            if kinds and h["meta"].get("kind") not in set(kinds):
                continue
            idx = h["meta"].get("idx")
            if idx is not None and 0 <= idx < len(self.records):
                out.append(self.records[idx])
            if len(out) >= top_k:
                break
        return out

    def as_context(self, query: str, top_k: int = 3) -> str:
        hits = self.recall(query, top_k=top_k)
        if not hits:
            return ""
        lines = ["【长期记忆检索结果】"]
        for i, r in enumerate(hits, 1):
            lines.append(f"{i}. [{r.kind}] {r.text}  (记录于 {r.ts})")
        return "\n".join(lines)

    def save(self, path: Optional[str] = None) -> None:
        path = path or self.path
        if not path:
            return
        with open(path, "w", encoding="utf-8") as f:
            json.dump([r.__dict__ for r in self.records], f, ensure_ascii=False, indent=2)

    def load(self, path: Optional[str] = None) -> "LongTermMemory":
        path = path or self.path
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        self.records = [MemoryRecord(**d) for d in data]
        for i, r in enumerate(self.records):
            self.index.add(r.text, {"kind": r.kind, "idx": i})
        return self


# --------------------------------------------------------------------------------------
# 文件系统作为持久记忆（Agent 长任务的核心技巧）
# --------------------------------------------------------------------------------------
class FileStore:
    """把文件系统当成 agent 的"外部记忆"。

    这是当前编程 agent（Claude Code、Codex 等）最有效的一个工程技巧：日志、结构
    文件、分析脚本、diff 全部落到磁盘，上下文里只放**摘要 + 路径**。好处：

    * 不受上下文窗口限制；
    * 可中断、可恢复；
    * 人类可以直接打开检查（这就是可审计性）。
    """

    def __init__(self, root: str) -> None:
        self.root = os.path.abspath(root)
        os.makedirs(self.root, exist_ok=True)

    def _path(self, rel: str) -> str:
        p = os.path.abspath(os.path.join(self.root, rel))
        if not p.startswith(self.root):
            raise ValueError(f"路径越界：{rel}")
        return p

    def write(self, rel: str, content: str) -> str:
        p = self._path(rel)
        os.makedirs(os.path.dirname(p) or self.root, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(content)
        return p

    def read(self, rel: str) -> str:
        with open(self._path(rel), encoding="utf-8") as f:
            return f.read()

    def append(self, rel: str, line: str) -> None:
        p = self._path(rel)
        os.makedirs(os.path.dirname(p) or self.root, exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            f.write(line.rstrip("\n") + "\n")

    def list(self) -> List[str]:
        out = []
        for dirpath, _dirs, files in os.walk(self.root):
            for fn in files:
                out.append(os.path.relpath(os.path.join(dirpath, fn), self.root))
        return sorted(out)


# --------------------------------------------------------------------------------------
# 上下文组装
# --------------------------------------------------------------------------------------
class ContextBuilder:
    """把 system prompt、工具清单、长期记忆、短期消息拼成一次模型调用。

    ``token_budget`` 用**字符数**近似（1 token ≈ 3~4 字符，中文约 1.5 字符）。
    超预算时优先裁掉最早的消息，其次裁掉记忆条数——保留 system + 任务。
    """

    def __init__(
        self,
        system_prompt: str = "",
        task: str = "",
        short_term: Optional[ShortTermMemory] = None,
        long_term: Optional[LongTermMemory] = None,
        tools_desc: Optional[Callable[[], str]] = None,
        token_budget: int = 12000,
        recall_k: int = 3,
    ) -> None:
        self.system_prompt = system_prompt
        self.task = task
        self.short_term = short_term or ShortTermMemory()
        self.long_term = long_term
        self.tools_desc = tools_desc
        self.token_budget = token_budget
        self.recall_k = recall_k

    def build(self, query: Optional[str] = None, extra: Sequence[ChatMessage] = ()) -> List[ChatMessage]:
        system = [ChatMessage("system", self.system_prompt)]
        if self.tools_desc:
            system.append(ChatMessage("system", self.tools_desc()))
        if self.task:
            system.append(ChatMessage("system", f"【当前任务】{self.task}"))
        if self.long_term is not None and query:
            mem = self.long_term.as_context(query, top_k=self.recall_k)
            if mem:
                system.append(ChatMessage("system", mem))

        body = self.short_term.messages() + list(extra)

        # 预算裁剪：从最早的消息开始丢
        while body and self._approx_len(system + body) > self.token_budget:
            body = body[1:]
        return system + body

    @staticmethod
    def _approx_len(msgs: Sequence[ChatMessage]) -> int:
        return sum(len(m.content) for m in msgs)


class RollingSummarizer:
    """可直接传给 ``ShortTermMemory(summarizer=...)`` 的滚动摘要器。

    有 LLM 就用 LLM 摘要；没有 LLM 就退化为"前 N 字 + 工具名列表"，永远不会
    因为模型不可用而中断主流程。
    """

    def __init__(self, llm: Optional[Any] = None, max_chars: int = 200) -> None:
        self.llm = llm
        self.max_chars = max_chars

    def __call__(self, msgs: Sequence[ChatMessage]) -> str:
        joined = "\n".join(f"{m.role}: {m.content}" for m in msgs)
        if self.llm is not None:
            try:
                from .llm import LLMProvider  # 避免循环导入
                if isinstance(self.llm, LLMProvider):
                    resp = self.llm.chat([
                        ChatMessage("system", "把下面这段对话压成不超过 3 句的事实摘要，保留数字、参数名和结论，不要评价。"),
                        ChatMessage("user", joined[:6000]),
                    ])
                    return resp.text.strip()[: self.max_chars * 3]
            except Exception:
                pass
        return joined[: self.max_chars]
