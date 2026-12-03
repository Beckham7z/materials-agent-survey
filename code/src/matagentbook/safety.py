"""安全护栏（Guardrail）：在 agent 动手之前拦住危险动作。

教学要点
--------
LLM agent 的失败模式里，最贵的一种不是"答错"，而是**真的执行了一个不该执行的
动作**：误删数据、跑爆算力、把错误参数提交给自动实验室、把未公开数据发到外部
API。

三层防线：

1. **静态白名单**：工具本身分级（low/medium/high），high-risk 默认不自动执行，
   需要人类批准（``approve``）。
2. **动作前检查**：参数合理性（温度范围、压力上限、算力预算、路径是否越界、
   是否包含 PII/未公开数据）。
3. **动作后校验**：结果是否满足物理约束，不满足就回滚/告警。

``Guardrail`` 是第 2 层的最小实现：一组 ``check`` 函数，返回 ``allow=False``
就阻断。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

__all__ = ["ActionRisk", "GuardrailResult", "Guardrail", "approve", "default_material_guardrail"]


class ActionRisk:
    LOW = "low"          # 只读、可重算（查数据库、读文件）
    MEDIUM = "medium"    # 有成本但不破坏性（DFT 计算、调用付费 API）
    HIGH = "high"        # 破坏性/不可逆（删文件、提交合成实验、发布）

    ORDER = {LOW: 0, MEDIUM: 1, HIGH: 2}


@dataclass
class GuardrailResult:
    allow: bool
    reason: str = ""
    requires_human: bool = False
    details: Dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.allow


def approve(prompt: str, auto_yes: bool = False) -> bool:
    """人类批准环节。自动化测试里用 ``auto_yes=True``。"""
    if auto_yes:
        return True
    try:
        ans = input(f"[需要批准] {prompt}\n是否允许？[y/N] ").strip().lower()
    except EOFError:  # 非交互环境 -> 默认拒绝
        return False
    return ans in ("y", "yes", "是")


class Guardrail:
    """动作前检查。

    ::

        g = Guardrail(
            max_risk="medium",
            checks=[("温度范围", lambda name, args: 300 <= args.get("T", 300) <= 1800)],
            auto_approve=False,
        )
        res = g.check("run_dft", {"T": 5000})
        if not res.allow:
            ...
    """

    def __init__(
        self,
        max_risk: str = "medium",
        checks: Sequence[Any] = (),
        auto_approve: bool = False,
        budget: Optional[Dict[str, float]] = None,
    ) -> None:
        self.max_risk = max_risk
        self.checks = list(checks)
        self.auto_approve = auto_approve
        self.budget = dict(budget or {})  # 例如 {"dft_calls": 5, "cost_usd": 20}
        self.spent: Dict[str, float] = {}

    # ------------------------------------------------------------------ 预算
    def consume(self, key: str, amount: float = 1.0) -> bool:
        if key not in self.budget:
            self.spent[key] = self.spent.get(key, 0.0) + amount
            return True
        left = self.budget[key] - self.spent.get(key, 0.0)
        if amount > left + 1e-12:
            return False
        self.spent[key] = self.spent.get(key, 0.0) + amount
        return True

    # ------------------------------------------------------------------ 检查
    def check(self, tool_name: str, args: Dict[str, Any], risk: str = ActionRisk.LOW) -> GuardrailResult:
        if ActionRisk.ORDER.get(risk, 0) > ActionRisk.ORDER.get(self.max_risk, 1):
            ok = approve(f"工具 {tool_name} 风险等级={risk}，参数={args}", self.auto_approve)
            if not ok:
                return GuardrailResult(False, f"{tool_name} 属 {risk} 风险，未获人类批准",
                                       requires_human=True)

        for item in self.checks:
            if isinstance(item, tuple):
                label, fn = item
            else:
                fn = item
                label = getattr(fn, "__name__", "check")
            try:
                r = fn(tool_name, args)
            except Exception as e:  # noqa: BLE001
                return GuardrailResult(False, f"检查 '{label}' 异常：{e}")
            if not r:
                return GuardrailResult(False, f"未通过安全检查：{label}")

        return GuardrailResult(True, "通过安全检查")


def default_material_guardrail(auto_approve: bool = False) -> Guardrail:
    """一套面向材料计算/实验的默认护栏，可作为自己项目的起点。"""

    def _temp(name, args):
        T = args.get("temperature", args.get("T"))
        return T is None or (0 < float(T) <= 3000)

    def _pressure(name, args):
        p = args.get("pressure")
        return p is None or (0 <= float(p) <= 100)  # GPa，超过 100 GPa 需人工确认

    def _no_rm(name, args):
        cmd = str(args.get("command", ""))
        return "rm -rf" not in cmd and "mkfs" not in cmd

    def _safe_formula(name, args):
        f = args.get("formula")
        if f is None:
            return True
        bad = set(";|&$`><")
        return not (set(str(f)) & bad)

    return Guardrail(
        max_risk=ActionRisk.MEDIUM,
        checks=[
            ("温度 0-3000 K", _temp),
            ("压力 0-100 GPa", _pressure),
            ("禁止破坏性 shell 命令", _no_rm),
            ("化学式不含 shell 注入字符", _safe_formula),
        ],
        auto_approve=auto_approve,
    )
