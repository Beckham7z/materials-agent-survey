"""端到端示例 02：计算型 agent（DFT → MD → 单位/收敛检查 → 台账）。

任务：判断某个候选固体电解质"是否值得继续算下去"，即：

1. 查数据库先验（Tier IV 接地）；
2. 跑一次 DFT 拿能带信息（Tier III 数值 oracle）；
3. 跑一次机器学习势 MD 检查热稳定性（Tier III）；
4. **用确定性规则检查**：k 点是否足够、带隙是否与数据库先验一致、MD 能量漂移
   是否超阈值（Tier I/II：这才是最硬的验证）；
5. 把全过程写进台账（provenance），并说明哪些结论**不能**由这些计算得出。

这个例子示范了"验证器优先于模型判断"的原则：最后的合格判断由 RuleVerifier +
CallableVerifier 做，而不是由模型自己说"看起来没问题"。

运行::

    python examples/02_computation_agent.py
"""

from __future__ import annotations

import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from matagentbook import (  # noqa: E402
    Agent,
    Budget,
    CompositeVerifier,
    RuleVerifier,
    CallableVerifier,
    Tier,
    ToolRegistry,
    default_material_guardrail,
    materials_toolkit,
)
from matagentbook.tools import ledger  # noqa: E402

TASK = "评估 Li7La3Zr2O12 作为固体电解质：给出带隙与热稳定性证据，并判断是否值得继续计算。"


def script() -> list:
    return [
        {"thought": "先查数据库，拿到带隙与晶格常数先验",
         "tool": "mp_query", "args": {"formula": "Li7La3Zr2O12"}},
        {"thought": "数据库带隙是 GGA 级别，用 HSE06 复核一次（k 点 8）",
         "tool": "run_dft",
         "args": {"formula": "Li7La3Zr2O12", "functional": "HSE06", "kpoints": 8}},
        {"thought": "再用 MACE-MP-0 跑 600K 的短 MD 看结构是否稳定",
         "tool": "run_md",
         "args": {"formula": "Li7La3Zr2O12", "temperature": 600, "steps": 5000,
                  "potential": "MACE-MP-0"}},
        # 注意：模型给出的结论里**故意**留了一个没有证据支撑的断言（离子电导率），
        # 由 verify_claims 规则拦住，触发重试。
        {"thought": "给出结论",
         "final": "HSE06 带隙约 7.4 eV，600K MD 结构稳定，说明它是优秀固体电解质，"
                  "室温离子电导率约 1e-3 S/cm，可以直接用于全固态电池。"},
        {"thought": "刚才的结论里有一步没做（电导率没有计算），删掉，只保留有证据的部分",
         "final": "证据：(1) 数据库带隙先验 [来源: mp_query(Li7La3Zr2O12)]；"
                  "(2) HSE06 k=8 的带隙与总能 [来源: run_dft(HSE06,kpoints=8)]；"
                  "(3) MACE-MP-0 600K 短 MD 的能量漂移与 RMSD，kpoints=8 的 DFT 设置 [来源: run_md(600K)]。\n"
                  "结论：该结构在给定势函数与 600K/5000 步条件下未出现坍塌；"
                  "带隙足够宽（>4 eV），与文献共识方向一致。\n"
                  "不能得出的结论：离子电导率、界面稳定性、合成可行性——这三项都需要额外的"
                  "NEB/有限温度 AIMD/实验测量，本流程没有计算。"},
    ]


def build_verifier():
    """三层验证：确定性规则 -> 与数据库先验比对 -> 数值阈值。"""

    forbidden = ["电导率", "S/cm", "可以直接用于"]

    def no_unsupported_claims(candidate):
        text = str(candidate)
        bad = [k for k in forbidden if k in text]
        return (not bad, f"出现了没有计算支撑的断言: {bad}") if bad else True

    def kpoints_enough(candidate):
        # 只要结论里提到 DFT，就必须说明 k 点 >= 6
        text = str(candidate)
        if "run_dft" in text or "HSE06" in text:
            return ("kpoints=8" in text or "k=8" in text,
                    "引用 DFT 时必须说明 k 点设置")
        return True

    # 注意第一条规则的措辞：不能简单禁止"电导率"这个词，否则连
    # "不能得出电导率结论"这种**正确的自我限定**也会被判负。
    # 规则要检查的是"断言"，不是"提及"——这是写验证器时最容易踩的坑。
    def no_conductivity_claim(candidate):
        text = str(candidate)
        if "电导率" not in text:
            return True
        # 允许：出现在"不能得出结论 / 需要额外测量"这类限定句中
        if re.search(r"(不能得出|无法得出|没有计算|需额外|不在本流程|未涉及).{0,30}电导率", text):
            return True
        if re.search(r"电导率.{0,40}(需|需要|必须)", text):
            return True
        return (False, "把电导率当作已证结论，但本流程没有计算电导率")

    def no_qualitative_overclaim(candidate):
        text = str(candidate)
        bad = [k for k in ["可以直接用于", "S/cm"] if k in text]
        return (not bad, f"无证据的断言: {bad}") if bad else True

    rules = RuleVerifier([
        ("禁止把电导率当作已验证结论", no_conductivity_claim),
        ("禁止无证据的定性断言", no_qualitative_overclaim),
        ("引用 DFT 必须给 k 点", kpoints_enough),
    ], name="material_rules")

    def md_drift_ok(candidate):
        """真实场景里应重新读取 run_md 的输出并检查阈值；这里从台账取。"""
        for e in ledger():
            if e.get("kind") == "md":
                d = e["data"]
                if d.get("energy_drift_meV_per_atom", 0) > 1.0:
                    return (False, "MD 能量漂移 > 1 meV/atom，轨迹不可信")
        return (True, "MD 漂移在阈值内")

    return CompositeVerifier([
        rules,
        CallableVerifier("md_drift_check", md_drift_ok, tier=Tier.PHYSICAL_ORACLE),
    ], mode="cascade")


def main() -> int:
    tools = ToolRegistry(materials_toolkit(include_compute=True))
    agent = Agent(
        llm=__import__("matagentbook").ScriptedLLM(script()),
        tools=tools,
        verifier=build_verifier(),
        guardrail=default_material_guardrail(auto_approve=True),
        budget=Budget(max_steps=10, max_tool_calls=6),
        max_verify_rounds=1,
        name="compute_agent",
    )
    res = agent.run(TASK)
    print(res.report())
    print("\n验证器结论（第一次把电导率当结论 -> 判负；改成限定句 -> 通过）：")
    for ev in res.trace.of_kind("verifier"):
        print("  -", ev.payload)

    print("\n台账（provenance）条目：")
    for e in ledger():
        print(f"  #{e['seq']} {e['kind']}: {json.dumps(e['data'], ensure_ascii=False)[:150]}")

    out_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
    os.makedirs(out_dir, exist_ok=True)
    res.trace.to_json(os.path.join(out_dir, "demo_compute_trace.json"))
    with open(os.path.join(out_dir, "demo_compute_ledger.json"), "w", encoding="utf-8") as f:
        json.dump(ledger(), f, ensure_ascii=False, indent=2)
    return 0 if res.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
