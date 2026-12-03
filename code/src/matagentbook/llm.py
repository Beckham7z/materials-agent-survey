"""LLM 抽象层。

教学要点
--------
* Agent 里最重要的东西不是模型，而是**模型外面那一圈壳（harness）**。所以本库
  刻意把"模型"抽象成一个只有 ``chat`` 一个方法的接口，换模型不影响其它任何代码。
* ``ScriptedLLM`` 是"假模型"：它按剧本返回预先写好的工具调用/最终答案。用途有两个：
  (1) 教学时不需要 API Key 也能看到 agent 循环；
  (2) 单元测试里让 agent 行为**完全可复现**——这是工程化 agent 的第一步。
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

__all__ = [
    "ChatMessage",
    "LLMResponse",
    "LLMProvider",
    "ScriptedLLM",
    "HeuristicLLM",
    "OpenAIChatLLM",
    "build_llm_from_env",
    "model_or_default",
    "DEFAULT_SYSTEM_PROMPT",
]

DEFAULT_SYSTEM_PROMPT = """你是一个严谨的科研助手 agent。
你可以使用工具来检索文献、查询材料数据库、运行计算、分析数据。
规则：
1. 每次只做一件事；需要工具时输出一个 JSON 对象：{"thought": "...", "tool": "<工具名>", "args": {...}}
2. 信息足够时输出：{"thought": "...", "final": "<最终回答>"}
3. 不允许编造数值、文献 DOI 或计算结果；没查到就明确说没查到。
4. 对任何"结论"都要给出证据来源（工具名 + 参数）。"""


@dataclass
class ChatMessage:
    """一条对话消息（OpenAI chat 格式的超集）。"""

    role: str  # system / user / assistant / tool
    content: str
    name: Optional[str] = None
    tool_call_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"role": self.role, "content": self.content}
        if self.name:
            d["name"] = self.name
        return d


@dataclass
class LLMResponse:
    """模型的单次输出。

    ``raw`` 保存原始文本（用于审计），``parsed`` 是解析出的动作 JSON
    （如果模型没用 JSON 就为 None），``usage`` 记录 token 消耗用于成本核算。
    """

    text: str
    parsed: Optional[Dict[str, Any]] = None
    usage: Dict[str, int] = field(default_factory=dict)
    latency_s: float = 0.0
    model: str = "unknown"

    @property
    def cost_tokens(self) -> int:
        return int(self.usage.get("prompt_tokens", 0)) + int(
            self.usage.get("completion_tokens", 0)
        )


class LLMProvider:
    """所有模型适配器的基类。只需要实现 ``chat``。"""

    name = "base"

    def chat(
        self,
        messages: Sequence[ChatMessage],
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        temperature: float = 0.0,
        stop: Optional[Sequence[str]] = None,
    ) -> LLMResponse:  # pragma: no cover - 抽象方法
        raise NotImplementedError


# --------------------------------------------------------------------------------------
# 1. 假模型：按剧本演出
# --------------------------------------------------------------------------------------
class ScriptedLLM(LLMProvider):
    """剧本模型。

    用法::

        ScriptedLLM([
            {"thought": "先查一下", "tool": "search_literature", "args": {"query": "LiFePO4"}},
            {"thought": "够了", "final": "找到了 2 篇。"},
        ])

    剧本用完后重复最后一条（``repeat_last=True``），这样循环不会因为剧本耗尽而崩。
    ``on_call`` 回调可以用于记录每次被调用的消息，方便教学演示上下文增长。
    """

    name = "scripted"

    def __init__(
        self,
        script: Sequence[Dict[str, Any]],
        repeat_last: bool = True,
        on_call: Optional[Callable[[Sequence[ChatMessage]], None]] = None,
    ) -> None:
        self._script = [dict(x) for x in script]
        self._i = 0
        self.repeat_last = repeat_last
        self.on_call = on_call
        self.calls: List[List[ChatMessage]] = []

    def chat(self, messages, tools=None, temperature=0.0, stop=None) -> LLMResponse:
        self.calls.append(list(messages))
        if self.on_call is not None:
            self.on_call(messages)
        if self._i >= len(self._script):
            if not self.repeat_last or not self._script:
                raise RuntimeError("剧本已用完，且 repeat_last=False")
            item = self._script[-1]
        else:
            item = self._script[self._i]
            self._i += 1
        text = json.dumps(item, ensure_ascii=False)
        return LLMResponse(
            text=text,
            parsed=dict(item),
            usage={"prompt_tokens": sum(len(m.content) for m in messages) // 4},
            model="scripted",
        )


# --------------------------------------------------------------------------------------
# 2. 规则模型：无需 Key 也能"真的思考一点点"
# --------------------------------------------------------------------------------------
class HeuristicLLM(LLMProvider):
    """一个极简的规则型"模型"，用于在完全离线的环境下演示多步工具调用。

    它在最后一条 user/tool 消息里寻找关键词，命中就发工具调用；都不命中就输出
    ``final``。这**不是**语言模型，只是为了让教学循环看起来像真的。
    """

    name = "heuristic"

    def __init__(self, rules: Sequence[Dict[str, Any]]) -> None:
        # rules: [{"contains": "熔点", "tool": "mp_query", "args": {...}}, ...]
        self.rules = list(rules)
        self._used: set = set()

    def chat(self, messages, tools=None, temperature=0.0, stop=None) -> LLMResponse:
        last = messages[-1].content if messages else ""
        for idx, r in enumerate(self.rules):
            if idx in self._used:
                continue
            keys = r.get("contains", [])
            if isinstance(keys, str):
                keys = [keys]
            if any(k in last for k in keys):
                self._used.add(idx)
                item = {"thought": r.get("thought", "命中规则"),
                        "tool": r["tool"], "args": r.get("args", {})}
                return LLMResponse(text=json.dumps(item, ensure_ascii=False),
                                   parsed=item, model="heuristic")
        item = {"thought": "没有更多可做的步骤", "final": last[:500] or "完成。"}
        return LLMResponse(text=json.dumps(item, ensure_ascii=False),
                           parsed=item, model="heuristic")


# --------------------------------------------------------------------------------------
# 3. 真实模型适配器（OpenAI 兼容 / 火山方舟 / DeepSeek / 本地 vLLM/Ollama 均可）
# --------------------------------------------------------------------------------------
class OpenAIChatLLM(LLMProvider):
    """OpenAI 兼容的 chat completions 适配器。

    只要 ``base_url`` 指向一个 OpenAI 兼容服务即可，例如：

    * 火山方舟 ARK: ``https://ark.cn-beijing.volces.com/api/v3``（model 填 endpoint id ``ep-xxx``）
    * DeepSeek: ``https://api.deepseek.com/v1``
    * 本地 vLLM / Ollama / LM Studio: ``http://localhost:8000/v1``

    注意：本适配器把工具调用交给**文本 JSON 协议**（见 ``DEFAULT_SYSTEM_PROMPT``），
    而不是原生 function calling，这样不同后端的行为更一致、教学时更容易观察。
    """

    name = "openai-compatible"

    def __init__(
        self,
        model: str,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        max_retries: int = 3,
        timeout: float = 120.0,
    ) -> None:
        try:
            from openai import OpenAI  # 延迟导入，离线用户不需要装
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "需要安装 openai>=1.0：pip install openai（或用 pip install matagentbook[llm]）"
            ) from e
        self.model = model
        self.client = OpenAI(
            api_key=api_key or os.environ.get("OPENAI_API_KEY", "EMPTY"),
            base_url=base_url,
            timeout=timeout,
        )
        self.max_retries = max_retries

    def chat(self, messages, tools=None, temperature=0.0, stop=None) -> LLMResponse:
        payload = [m.to_dict() for m in messages]
        if tools:
            payload.insert(0, {
                "role": "system",
                "content": "可用工具：\n" + json.dumps(tools, ensure_ascii=False, indent=2),
            })
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            t0 = time.time()
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=payload,
                    temperature=temperature,
                    stop=list(stop) if stop else None,
                )
                text = resp.choices[0].message.content or ""
                usage = {}
                if getattr(resp, "usage", None) is not None:
                    usage = {
                        "prompt_tokens": resp.usage.prompt_tokens,
                        "completion_tokens": resp.usage.completion_tokens,
                    }
                return LLMResponse(
                    text=text,
                    parsed=extract_json(text),
                    usage=usage,
                    latency_s=time.time() - t0,
                    model=self.model,
                )
            except Exception as e:  # 网络抖动、限流等，指数退避
                last_err = e
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"LLM 调用失败（已重试 {self.max_retries} 次）: {last_err}")


def model_or_default(model: Optional[str]) -> str:
    return model or os.environ.get("QWEN_MODEL", "qwen3.8-flash-next-pgx4")


def build_llm_from_env(
    default_model: str = "doubao-seed-1.6",
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> LLMProvider:
    """按环境变量选择一个可用的 LLM。

    识别顺序：

    1. ``MATAGENT_LLM=scripted`` -> 剧本模型（默认离线）
    2. 存在 ``QWEN_API_KEY``  -> 自建/内网 OpenAI 兼容网关
       （``QWEN_API_BASE``、``QWEN_MODEL``；默认指向 ``http://localhost:8000/v1``，请按自己的网关修改）
    3. 存在 ``ARK_API_KEY``   -> 火山方舟（``ARK_BASE_URL`` 可覆盖，``ARK_MODEL`` 指定 ep id）
    4. 存在 ``OPENAI_API_KEY``-> OpenAI 兼容（``OPENAI_BASE_URL``、``OPENAI_MODEL``）
    5. 都没有 -> ``HeuristicLLM``（需要调用方提供规则）或脚本模型

    这样一份代码在"无网教学环境"和"有 Key 的真实科研环境"里都能跑。
    """
    mode = os.environ.get("MATAGENT_LLM", "auto").lower()
    if mode == "scripted":
        return ScriptedLLM([{"thought": "离线模式", "final": "离线模式：未配置模型。"}])

    # 显式传入的 base_url/model 优先级最高（notebook 里直接给）
    if base_url and api_key and mode in ("auto", "qwen", "openai"):
        return OpenAIChatLLM(model=model_or_default(model), base_url=base_url,
                             api_key=api_key)

    qwen_key = os.environ.get("QWEN_API_KEY")
    if qwen_key and mode in ("auto", "qwen"):
        return OpenAIChatLLM(
            model=os.environ.get("QWEN_MODEL", default_model),
            base_url=os.environ.get("QWEN_API_BASE", "http://localhost:8000/v1"),
            api_key=qwen_key,
        )

    ark_key = os.environ.get("ARK_API_KEY")
    if ark_key and mode in ("auto", "ark"):
        return OpenAIChatLLM(
            model=os.environ.get("ARK_MODEL", default_model),
            base_url=os.environ.get(
                "ARK_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3"
            ),
            api_key=ark_key,
        )

    oai_key = os.environ.get("OPENAI_API_KEY")
    if oai_key and mode in ("auto", "openai"):
        return OpenAIChatLLM(
            model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            base_url=os.environ.get("OPENAI_BASE_URL"),
            api_key=oai_key,
        )

    return HeuristicLLM([])


# --------------------------------------------------------------------------------------
# 工具函数
# --------------------------------------------------------------------------------------
_JSON_BLOCK = re.compile(r"\{.*\}", re.S)


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    """从模型输出中稳健地抽取第一个 JSON 对象。

    模型经常在 JSON 前后加解释、加 ```json 代码块、或输出不合法 JSON。这个函数
    只做"尽力而为"的解析，失败返回 None，由上层决定是否重试（这也是 agent 工程
    里常见的"解析失败 -> 重问一次"策略）。
    """
    if not text:
        return None
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    m = _JSON_BLOCK.search(text)
    if not m:
        return None
    snippet = m.group(0)
    try:
        obj = json.loads(snippet)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        # 常见毛病：单引号、尾逗号
        fixed = snippet.replace("'", '"')
        fixed = re.sub(r",\s*([}\]])", r"\1", fixed)
        try:
            obj = json.loads(fixed)
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
