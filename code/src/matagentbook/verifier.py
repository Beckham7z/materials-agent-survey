"""验证器（Verifier）：区分"看起来对"和"确实对"。

教学要点
--------
这是本库最想强调的一层。一个 agent 的价值上限，几乎等于它所在环境能提供
的**独立验证信号**的强度。按可信度从高到低排一个"验证阶梯"：

==  ======================================  =============================
级别  验证信号                              材料科研的例子
==  ======================================  =============================
I     形式化证明/确定性检查器               单位与量纲检查、化学式配平、
                                            晶体结构是否满足空间群对称性
II    可执行测试/留出集                     预测误差是否达到阈值；脚本能否
                                            在干净环境里跑通
III   物理/数值模拟 oracle                  DFT 能量、MD 稳定性、MD 轨迹
IV    引用/来源接地                        每个数字都能定位到 DOI 或数据库 ID
V     代理奖励/学习型判别器                 用另一个模型/回归模型打分
VI    人类专家判断                          PI 看实验方案
VII   弱信号（agent 互相评审、日志一致性）  多 agent 投票
VIII  模型自己的判断                       "我觉得这没问题"
==  ======================================  =============================

**不要用 VIII 冒充 III。** 这是当前大量"AI 科学家"系统最大的问题：闭环里
最关键的判断常常由模型自己完成（见综述 §6 与 Ding et al. 的 verification gap）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

__all__ = [
    "Verdict",
    "Verifier",
    "RuleVerifier",
    "LLMJudgeVerifier",
    "CompositeVerifier",
    "SchemaVerifier",
    "UnitVerifier",
    "CitationVerifier",
    "Tier",
]


class Tier:
    """验证信号等级（数字越小越可信）。"""

    FORMAL = 1
    EXECUTABLE = 2
    PHYSICAL_ORACLE = 3
    GROUNDING = 4
    LEARNED = 5
    HUMAN = 6
    WEAK = 7
    SELF = 8

    NAMES = {
        1: "形式化/确定性检查",
        2: "可执行测试/留出集",
        3: "物理/数值 oracle",
        4: "引用/来源接地",
        5: "代理奖励/学习型判别器",
        6: "人类专家判断",
        7: "弱信号（互评/日志）",
        8: "模型自评",
    }


@dataclass
class Verdict:
    ok: bool
    reason: str = ""
    tier: int = Tier.SELF
    score: Optional[float] = None
    evidence: Dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.ok

    def to_markdown(self) -> str:
        flag = "PASS" if self.ok else "FAIL"
        return (f"{flag} [Tier {self.tier} {Tier.NAMES.get(self.tier, '?')}] "
                f"{self.reason}")


class Verifier:
    """验证器基类。任何实现了 ``__call__(candidate, context=...) -> Verdict`` 的对象
    都可以直接塞进 ``CompositeVerifier``。"""

    name = "verifier"
    tier = Tier.SELF

    def __call__(self, candidate: Any, context: Optional[Dict[str, Any]] = None) -> Verdict:  # pragma: no cover
        raise NotImplementedError

    def describe(self) -> str:
        return f"{self.name} (Tier {self.tier}: {Tier.NAMES.get(self.tier, '?')})"


# --------------------------------------------------------------------------------------
# Tier I：确定性规则
# --------------------------------------------------------------------------------------
class RuleVerifier(Verifier):
    """用一组纯 Python 规则做确定性检查（Tier I）。

    ::

        v = RuleVerifier([
            ("化学式元素守恒", lambda c: balanced(c["formula"])),
            ("温度在 300-1500 K", lambda c: 300 <= c["T"] <= 1500),
        ], name="plan_rules")

    ``rules`` 里每条是 ``(说明, 判定函数)``，判定函数返回 ``True/False``，也可以
    返回 ``(False, "细节")`` 或抛异常（视为不通过）。
    """

    tier = Tier.FORMAL

    def __init__(self, rules: Sequence[Any], name: str = "rule_verifier") -> None:
        self.rules = list(rules)
        self.name = name

    def __call__(self, candidate, context=None) -> Verdict:
        failures: List[str] = []
        for item in self.rules:
            label, fn = item
            try:
                r = fn(candidate)
            except Exception as e:  # noqa: BLE001
                failures.append(f"{label}: 异常 {type(e).__name__}: {e}")
                continue
            if isinstance(r, tuple):
                ok, detail = r
                if not ok:
                    failures.append(f"{label}: {detail}")
            elif not r:
                failures.append(label)
        return Verdict(ok=not failures, tier=self.tier,
                       reason="; ".join(failures) if failures else "全部规则通过",
                       evidence={"n_rules": len(self.rules)})


class SchemaVerifier(Verifier):
    """检查候选是否具备必需字段/类型（Tier I）。对"结构化输出"最有用。"""

    tier = Tier.FORMAL

    def __init__(self, required: Dict[str, type], name: str = "schema_verifier") -> None:
        self.required = dict(required)
        self.name = name

    def __call__(self, candidate, context=None) -> Verdict:
        if not isinstance(candidate, dict):
            return Verdict(False, f"期望 dict，得到 {type(candidate).__name__}", self.tier)
        problems = []
        for k, t in self.required.items():
            if k not in candidate:
                problems.append(f"缺字段 {k}")
            elif not isinstance(candidate[k], t):
                problems.append(f"{k} 类型应为 {t.__name__}，实际 {type(candidate[k]).__name__}")
        return Verdict(not problems, "; ".join(problems) or "schema 通过", self.tier)


class UnitVerifier(Verifier):
    """量纲/单位一致性检查（Tier I）。材料计算里最常见的错误之一是单位串了
    （eV vs Ry vs Ha、Å vs nm、GPa vs MPa）。"""

    tier = Tier.FORMAL

    KNOWN = {
        "energy": {"eV", "meV", "Ry", "Ha", "J", "kJ/mol", "eV/atom"},
        "length": {"A", "Å", "nm", "m", "angstrom"},
        "pressure": {"GPa", "MPa", "Pa", "bar", "kbar"},
        "temperature": {"K", "C", "degC"},
        "time": {"s", "fs", "ps", "ns"},
    }

    def __init__(self, expected: Dict[str, str], name: str = "unit_verifier") -> None:
        self.expected = dict(expected)  # {"gap": "energy", "lattice_a": "length"}
        self.name = name

    def _family(self, unit: str) -> Optional[str]:
        for fam, units in self.KNOWN.items():
            if unit in units:
                return fam
        return None

    def __call__(self, candidate, context=None) -> Verdict:
        problems = []
        if not isinstance(candidate, dict):
            return Verdict(False, "需要一个 dict(字段 -> 单位)", self.tier)
        for field_name, fam in self.expected.items():
            unit = candidate.get(field_name)
            if unit is None:
                problems.append(f"{field_name} 没有单位")
                continue
            got = self._family(str(unit))
            if got != fam:
                problems.append(f"{field_name} 单位 '{unit}' 不属于 {fam}")
        return Verdict(not problems, "; ".join(problems) or "单位一致", self.tier)


# DOI 允许括号（如 10.1016/0550-3213(96)00001-1），但括号必须成对；常见误抓是
# "10.1126/science.abn4116)" 这类句子里的右括号，所以用「括号平衡」的写法。
_DOI = re.compile(r"10\.\d{4,9}/[-._;()/:A-Za-z0-9]*(?:\([-._;()/:A-Za-z0-9]*\)[-._;()/:A-Za-z0-9]*)?")


def _clean_doi(raw: str) -> str:
    """去掉 DOI 末尾的标点（句号、逗号、分号、右括号）。"""
    s = raw
    while s and s[-1] in ".,;":
        s = s[:-1]
    # 只在括号不平衡时剥掉右括号
    while s and s[-1] == ")" and s.count("(") < s.count(")"):
        s = s[:-1]
        while s and s[-1] in ".,;":
            s = s[:-1]
    return s


class CitationVerifier(Verifier):
    """引用接地检查（Tier IV）：结论里的每个 DOI 必须能在给定证据集中找到。

    这是抑制"文献幻觉"最便宜也最有效的办法：**要求模型给出 DOI，然后由程序
    核对 DOI 是否真实存在于检索结果里**。
    """

    tier = Tier.GROUNDING

    def __init__(self, known_dois: Sequence[str], name: str = "citation_verifier") -> None:
        self.known = {d.lower() for d in known_dois}
        self.name = name

    def __call__(self, candidate, context=None) -> Verdict:
        text = candidate if isinstance(candidate, str) else str(candidate)
        found = [_clean_doi(m.group(0)) for m in _DOI.finditer(text)]
        found = [d for d in found if d]
        if not found:
            return Verdict(False, "文中没有任何 DOI，无法接地", self.tier)
        bad = [d for d in found if d.lower() not in self.known]
        return Verdict(
            ok=not bad,
            reason=("未在检索结果中的 DOI: " + ", ".join(bad)) if bad else f"{len(found)} 个 DOI 全部可追溯",
            tier=self.tier,
            evidence={"dois": found, "unknown": bad},
        )


# --------------------------------------------------------------------------------------
# Tier II/III：可执行 / 数值 oracle
# --------------------------------------------------------------------------------------
class CallableVerifier(Verifier):
    """把任意函数包成验证器（例如运行测试、调用 DFT 复核、计算留出集误差）。

    ::

        v = CallableVerifier("dfT_recheck", lambda cand: abs(cand["e_dft"] - cand["e_mlip"]) < 0.05,
                             tier=Tier.PHYSICAL_ORACLE)
    """

    def __init__(self, name: str, fn: Callable[[Any], Any], tier: int = Tier.EXECUTABLE) -> None:
        self.name = name
        self.fn = fn
        self.tier = tier

    def __call__(self, candidate, context=None) -> Verdict:
        try:
            r = self.fn(candidate)
        except Exception as e:  # noqa: BLE001
            return Verdict(False, f"验证过程异常：{type(e).__name__}: {e}", self.tier)
        if isinstance(r, Verdict):
            return r
        if isinstance(r, tuple):
            ok, reason = r[0], r[1] if len(r) > 1 else ""
            score = r[2] if len(r) > 2 else None
            return Verdict(bool(ok), str(reason), self.tier, score)
        return Verdict(bool(r), "通过" if r else "未通过", self.tier)


# --------------------------------------------------------------------------------------
# Tier V/VIII：模型判别
# --------------------------------------------------------------------------------------
class LLMJudgeVerifier(Verifier):
    """让另一个模型当裁判（Tier VIII，**不是可靠验证**）。

    之所以提供它，是因为很多任务确实没有更强的 oracle；但请务必：

    * 用**不同的**模型做裁判（避免自评自夸）；
    * 让裁判输出结构化 JSON（``{"ok": bool, "reason": str}``）；
    * 在报告里明确写出"这里的验证是 LLM-as-judge"，不要包装成客观检查。
    """

    tier = Tier.SELF

    def __init__(self, llm: Any, rubric: str, name: str = "llm_judge") -> None:
        self.llm = llm
        self.rubric = rubric
        self.name = name

    def __call__(self, candidate, context=None) -> Verdict:
        from .llm import ChatMessage, extract_json

        ctx = ""
        if context:
            ctx = "\n【上下文】\n" + str(context)[:3000]
        msgs = [
            ChatMessage("system", "你是严格的评审。只输出 JSON：{\"ok\": true/false, \"reason\": \"...\"}"),
            ChatMessage("user", f"评审标准：{self.rubric}\n【待评审内容】\n{candidate}{ctx}"),
        ]
        resp = self.llm.chat(msgs)
        parsed = resp.parsed or extract_json(resp.text) or {}
        ok = bool(parsed.get("ok", False))
        return Verdict(ok, str(parsed.get("reason", resp.text[:200])), self.tier)


# --------------------------------------------------------------------------------------
# 组合验证器
# --------------------------------------------------------------------------------------
class CompositeVerifier(Verifier):
    """把多个验证器串起来。

    ``mode="all"``：全部通过才算通过（严格，适合关键步骤）。
    ``mode="any"``：任一通过即通过（宽松，适合探索阶段）。
    ``mode="cascade"``：**推荐**。按 tier 从强到弱依次尝试，返回**最强的那个
    可用信号**的结论；如果某个强验证器报 ok=False，直接返回失败（不给弱验证器
    翻案的机会）。这样既便宜又不容易被弱信号洗白。
    """

    def __init__(self, verifiers: Sequence[Verifier], mode: str = "cascade",
                 name: str = "composite") -> None:
        self.verifiers = list(verifiers)
        self.mode = mode
        self.name = name
        if isinstance(self.verifiers, list):
            self.verifiers.sort(key=lambda v: v.tier)

    def __call__(self, candidate, context=None) -> Verdict:
        pairs: List[tuple] = []  # [(verifier, verdict), ...] 按 tier 从强到弱
        for v in self.verifiers:
            try:
                pairs.append((v, v(candidate, context=context)))
            except Exception as e:  # noqa: BLE001
                pairs.append((v, Verdict(False, f"{v.name} 异常: {e}", v.tier)))
        if not pairs:
            return Verdict(False, "没有可用的验证器", Tier.SELF)

        verdicts = [vd for _, vd in pairs]

        if self.mode == "all":
            bad = [(v, vd) for v, vd in pairs if not vd.ok]
            return Verdict(
                ok=not bad,
                reason="; ".join(f"[T{vd.tier} {v.name}] {vd.reason}"
                                 for v, vd in (bad or pairs)),
                tier=max(vd.tier for vd in verdicts),
                evidence={"all": [vd.to_markdown() for vd in verdicts]},
            )
        if self.mode == "any":
            good = [(v, vd) for v, vd in pairs if vd.ok]
            v, pick = good[0] if good else pairs[0]
            return Verdict(pick.ok, f"[T{pick.tier} {v.name}] {pick.reason}", pick.tier,
                           pick.score,
                           evidence={"all": [vd.to_markdown() for vd in verdicts]})

        # cascade：按 tier 从强到弱依次检查，第一个判负的直接失败；
        # 全部通过则报告**最强**的那个信号通过了。
        for v, vd in pairs:
            if not vd.ok:
                return Verdict(False, f"[Tier {vd.tier} {v.name}] {vd.reason}", vd.tier,
                               evidence={"all": [x.to_markdown() for x in verdicts]})
        v0, vd0 = pairs[0]
        return Verdict(True, f"[Tier {vd0.tier} {v0.name}] {vd0.reason}", vd0.tier,
                       vd0.score, evidence={"all": [x.to_markdown() for x in verdicts]})
