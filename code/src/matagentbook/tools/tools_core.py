"""工具（Tool）系统：Agent 与外部世界唯一的接口。

教学要点
--------
* 工具 = **名字 + 描述 + JSON Schema + 一个普通 Python 函数**。
* 描述和 schema 是写给**模型**看的，不是写给程序员看的。写清楚"什么时候用、
  参数单位是什么、返回什么、失败长什么样"，比写清楚算法更重要。
* 工具内部**必须**自己做输入校验和异常兜底：模型经常会传错类型、漏参数。
  一个工具崩掉不应该拖垮整个 agent 循环。
* 所有工具调用都应该经过 ``ToolRegistry``，这样才有统一的日志、权限检查与缓存。

模块结构：``tools`` 是一个**包**。本文件提供工具框架（``Tool`` / ``ToolRegistry``
/ ``@tool``）；``tools_materials.py`` 提供材料科研工具集，由 ``tools/__init__.py``
统一导出。
"""

from __future__ import annotations

import inspect
import json
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

__all__ = ["Tool", "ToolResult", "ToolRegistry", "tool"]


# --------------------------------------------------------------------------------------
# 工具结果
# --------------------------------------------------------------------------------------
@dataclass
class ToolResult:
    """工具调用结果。

    ``ok=False`` 时，``error`` 里是一句**给模型看的**错误说明（要能指导它改正），
    而不是 Python traceback——traceback 留给 ``details`` 给人类看。
    """

    name: str
    ok: bool
    output: str = ""
    error: Optional[str] = None
    latency_s: float = 0.0
    args: Dict[str, Any] = field(default_factory=dict)
    details: Optional[str] = None

    def to_observation(self, max_chars: int = 4000) -> str:
        """转成喂回模型的 observation 文本。截断很重要：观测过长会挤爆上下文。"""
        body = self.output if self.ok else f"ERROR: {self.error}"
        if len(body) > max_chars:
            body = body[:max_chars] + f"\n...[已截断，原长 {len(body)} 字符]"
        return body


# --------------------------------------------------------------------------------------
# 工具定义
# --------------------------------------------------------------------------------------
_PY_TO_JSON = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
    List: "array",
    Dict: "object",
}

# 字符串注解（``from __future__ import annotations`` 时）到类型的映射
_NAME_TO_TYPE = {
    "str": str, "int": int, "float": float, "bool": bool,
    "list": list, "dict": dict,
    "List": List, "Dict": Dict,
}


@dataclass
class Tool:
    """一个可被 agent 调用的工具。

    优先用 ``@tool`` 装饰器创建::

        @tool
        def mp_query(formula: str) -> str:
            '''查询 Materials Project 中某个化学式的带隙。'''
            ...

    装饰器会从函数签名和 docstring 自动生成 JSON Schema。参数没有类型注解时会
    退化为 ``string``。
    """

    name: str
    description: str
    func: Callable[..., Any]
    parameters: Dict[str, Any]
    risk: str = "low"  # low / medium / high，供 Guardrail 使用
    tags: Sequence[str] = ()

    # ------------------------------------------------------------------ schema
    def schema(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }

    # ------------------------------------------------------------------ call
    def call(self, args: Optional[Dict[str, Any]] = None, cache: Optional[Dict[str, str]] = None) -> ToolResult:
        args = dict(args or {})
        key = None
        if cache is not None:
            try:
                key = self.name + "|" + json.dumps(args, sort_keys=True, ensure_ascii=False)
                if key in cache:
                    return ToolResult(name=self.name, ok=True, output=cache[key], args=args,
                                      details="cache hit")
            except TypeError:
                key = None
        t0 = time.time()
        try:
            raw = self.func(**args)
            if isinstance(raw, ToolResult):
                out = raw
            elif isinstance(raw, str):
                out = ToolResult(name=self.name, ok=True, output=raw)
            else:
                out = ToolResult(name=self.name, ok=True,
                                 output=json.dumps(raw, ensure_ascii=False, default=str))
        except TypeError as e:
            # 最常见的错误：参数名/个数不对
            out = ToolResult(
                name=self.name,
                ok=False,
                error=(
                    f"参数不匹配：{e}。本工具需要的参数是 "
                    f"{json.dumps(self.parameters.get('properties', {}), ensure_ascii=False)}"
                ),
                args=args,
                details=traceback.format_exc(),
            )
        except Exception as e:  # noqa: BLE001 - 工具必须自己兜住所有异常
            out = ToolResult(
                name=self.name,
                ok=False,
                error=f"{type(e).__name__}: {e}",
                args=args,
                details=traceback.format_exc(),
            )
        out.latency_s = time.time() - t0
        out.args = args
        if cache is not None and key is not None and out.ok:
            cache[key] = out.output
        return out


def _json_type(ann: Any) -> str:
    """把 Python 类型注解映射成 JSON Schema 类型。

    ``from __future__ import annotations`` 生效时，注解是**字符串**（``"float"``）
    而不是类型对象，所以这里要同时处理两种形式。这是写工具 schema 时最常见的坑：
    用 ``float`` 注解却得到 ``"string"``，模型就会把数字当字符串传进来。
    """
    if ann is inspect.Parameter.empty or ann is None:
        return "string"
    if isinstance(ann, str):
        name = ann.strip()
        for pre in ("typing.", "builtins."):
            if name.startswith(pre):
                name = name[len(pre):]
        ann = _NAME_TO_TYPE.get(name, None)
        if ann is None:
            return "string"
    return _PY_TO_JSON.get(ann, "string")


def _schema_from_signature(func: Callable[..., Any]) -> Dict[str, Any]:
    sig = inspect.signature(func)
    props: Dict[str, Any] = {}
    required: List[str] = []
    doc = inspect.getdoc(func) or ""
    param_docs = _parse_param_docs(doc)
    for pname, p in sig.parameters.items():
        if pname in ("self", "cls"):
            continue
        jtype = _json_type(p.annotation)
        entry: Dict[str, Any] = {"type": jtype}
        if pname in param_docs:
            entry["description"] = param_docs[pname]
        if p.default is inspect.Parameter.empty:
            required.append(pname)
        else:
            entry["default"] = p.default
        props[pname] = entry
    return {"type": "object", "properties": props, "required": required}


def _parse_param_docs(doc: str) -> Dict[str, str]:
    """解析 Google 风格 docstring 里的 ``Args:`` 段（也兼容 ``:param x:``）。"""
    out: Dict[str, str] = {}
    in_args = False
    for line in doc.splitlines():
        s = line.strip()
        if s.lower().startswith(("args:", "arguments:", "参数:")):
            in_args = True
            continue
        if in_args:
            if s and not line.startswith((" ", "\t")):
                in_args = False
                continue
            if ":" in s:
                k, v = s.split(":", 1)
                k = k.strip()
                if k:
                    out[k] = v.strip()
    for m in __import__("re").finditer(r":param\s+(\w+)\s*:\s*(.+)", doc):
        out.setdefault(m.group(1), m.group(2).strip())
    return out


def _short_description(doc: str) -> str:
    """docstring 第一段作为工具描述——模型最先看到的就是这句话。"""
    if not doc:
        return ""
    para = doc.strip().split("\n\n")[0]
    return " ".join(l.strip() for l in para.splitlines()).strip()


def tool(
    func: Optional[Callable[..., Any]] = None,
    *,
    name: Optional[str] = None,
    description: Optional[str] = None,
    risk: str = "low",
    tags: Sequence[str] = (),
) -> Any:
    """把普通函数变成 ``Tool``。可直接 ``@tool``，也可 ``@tool(name="...")``。"""

    def wrap(f: Callable[..., Any]) -> Tool:
        doc = inspect.getdoc(f) or ""
        return Tool(
            name=name or f.__name__,
            description=description or _short_description(doc) or f.__name__,
            func=f,
            parameters=_schema_from_signature(f),
            risk=risk,
            tags=tuple(tags),
        )

    if func is not None:
        return wrap(func)
    return wrap


# --------------------------------------------------------------------------------------
# 注册表
# --------------------------------------------------------------------------------------
class ToolRegistry:
    """工具注册表 + 调用入口。

    * ``schemas()`` 给模型看的工具清单
    * ``call(name, args)`` 统一执行入口，负责缓存、日志、错误归一
    * ``allowed`` 可以按阶段限制可用工具（例如"先只许检索，不许执行"）
    * ``on_call`` 回调把每次调用写进 trace / 审计日志
    """

    def __init__(
        self,
        tools: Iterable[Tool] = (),
        allowed: Optional[Iterable[str]] = None,
        on_call: Optional[Callable[[ToolResult], None]] = None,
        enable_cache: bool = True,
    ) -> None:
        self._tools: Dict[str, Tool] = {}
        self.allowed = set(allowed) if allowed is not None else None
        self.on_call = on_call
        self._cache: Optional[Dict[str, str]] = {} if enable_cache else None
        for t in tools:
            self.add(t)

    # ---------------------------------------------------------------- 增删查
    def add(self, t: Tool) -> "ToolRegistry":
        if not isinstance(t, Tool):
            raise TypeError("ToolRegistry.add 需要 matagentbook.tools.Tool，请用 @tool 装饰函数")
        self._tools[t.name] = t
        return self

    def extend(self, tools: Iterable[Tool]) -> "ToolRegistry":
        for t in tools:
            self.add(t)
        return self

    def remove(self, name: str) -> None:
        self._tools.pop(name, None)

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def names(self) -> List[str]:
        return sorted(self._tools)

    def subset(self, names: Iterable[str]) -> "ToolRegistry":
        names = set(names)
        return ToolRegistry(
            [t for n, t in self._tools.items() if n in names],
            on_call=self.on_call,
            enable_cache=self._cache is not None,
        )

    def schemas(self) -> List[Dict[str, Any]]:
        return [
            t.schema()
            for n, t in self._tools.items()
            if self.allowed is None or n in self.allowed
        ]

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    # ---------------------------------------------------------------- 调用
    def call(self, name: str, args: Optional[Dict[str, Any]] = None) -> ToolResult:
        t = self._tools.get(name)
        if t is None:
            res = ToolResult(
                name=name,
                ok=False,
                error=f"没有名为 '{name}' 的工具。可用工具：{', '.join(self.names())}",
                args=dict(args or {}),
            )
        elif self.allowed is not None and name not in self.allowed:
            res = ToolResult(
                name=name,
                ok=False,
                error=f"当前阶段不允许使用 '{name}'，可用：{', '.join(sorted(self.allowed))}",
                args=dict(args or {}),
            )
        else:
            res = t.call(args, cache=self._cache)
        if self.on_call is not None:
            self.on_call(res)
        return res
