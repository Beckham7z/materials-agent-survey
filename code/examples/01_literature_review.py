"""端到端示例 01：文献综述型 agent（ReAct + 引用接地验证）。

任务：回答"用机器学习发现材料的代表性工作有哪些？它们报告的结论在什么条件下成立？"

这个例子演示了四个关键点：

1. **工具选择**：先用检索，再用"精读"抽取结构化字段，而不是一次把全文塞进上下文。
2. **引用接地**：最终答案里出现 DOI，必须由 ``CitationVerifier`` 核对——DOI 不在
   检索结果里就判负，agent 带着反馈重来一次。
3. **轨迹**：完整记录每一步，导出 JSON/Markdown 供人工复核。
4. **离线可跑**：默认用 ``ScriptedLLM`` 剧本，模拟一个"先查、再读、再写"的模型。

运行::

    python examples/01_literature_review.py
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from matagentbook import (  # noqa: E402
    Agent,
    Budget,
    CitationVerifier,
    ScriptedLLM,
    ToolRegistry,
    Trace,
    materials_toolkit,  # 由 tools 包导出
)
from matagentbook.tools import ledger, search_literature  # noqa: E402


TASK = "总结用机器学习/agent 加速材料发现的代表性工作，并说明它们结论的成立条件。"


def build_script() -> list:
    """手写一个"好模型"的行为剧本。

    注意第一次的 final 里故意写了**不存在的** DOI（10.9999/fake.2026），
    用来演示验证器如何拦住文献幻觉；第二次 final 只引用检索到的 DOI。
    """
    return [
        {"thought": "先检索机器学习发现材料的代表性工作，拿到真实 DOI",
         "tool": "search_literature",
         "args": {"query": "materials discovery machine learning active learning", "max_results": 3}},
        {"thought": "对最相关的 GNoME 做精读，抽取主张和成立条件",
         "tool": "read_paper",
         "args": {"doi": "10.1038/s41586-023-06735-9", "fields": "claims,conditions,numbers"}},
        {"thought": "再读一下 A-Lab，区分'预测'与'实验合成'两类工作",
         "tool": "read_paper",
         "args": {"doi": "10.1126/science.abn4116", "fields": "claims,conditions,numbers"}},
        # ---- 第一次尝试：夹带了一个编造的 DOI，应被验证器拦住 ----
        {"thought": "可以总结了",
         "final": (
             "代表性工作有两类：(1) 大规模筛选类——GNoME 用图网络+主动学习给出约 220 万稳定候选 "
             "[来源: search_literature, read_paper(10.1038/s41586-023-06735-9)]；"
             "(2) 实验闭环类——A-Lab 用机器人合成把部分候选做成粉末 "
             "[来源: read_paper(10.1126/science.abn4116)]。"
             "另有工作声称室温超导 [来源: 10.9999/fake.2026]。"
         )},
        # ---- 第二次尝试：删掉编造的 DOI，补上条件 ----
        {"thought": "上次引用了不在检索结果里的 DOI，删掉它并写清成立条件",
         "final": (
             "代表性工作分两类。\n"
             "1) 大规模候选筛选：GNoME 结合图神经网络与主动学习，用 DFT 复核给出约 220 万稳定候选，"
             "其成立条件限于所采用的 DFT 泛函、收敛判据与结构原型库，"
             "[来源: search_literature, read_paper(10.1038/s41586-023-06735-9)]。\n"
             "2) 自动化实验闭环：A-Lab 在 17 天内尝试 41 个化合物，报告的合成成功率仅在该"
             "机器人平台与前驱体化学范围内成立，不可外推为通用合成能力，"
             "[来源: read_paper(10.1126/science.abn4116)]。\n"
             "两类工作的共同局限：报告值是特定条件（泛函/平台/时间窗）下的结果，"
             "复现需要原始输入集与代码/轨迹。"
         )},
    ]


def main() -> int:
    tools = ToolRegistry(materials_toolkit(include_compute=False))
    # 先把检索跑一遍，拿到"真实存在于检索结果里的 DOI 集合"
    known = []
    for q in ["materials discovery machine learning", "self-driving lab synthesis"]:
        res = tools.call("search_literature", {"query": q, "max_results": 5})
        for hit in json.loads(res.output)["hits"]:
            known.append(hit["doi"])

    verifier = CitationVerifier(known, name="doi_grounding")
    llm = ScriptedLLM(build_script())

    agent = Agent(
        llm=llm,
        tools=tools,
        verifier=verifier,
        name="literature_agent",
        budget=Budget(max_steps=10, max_tool_calls=8),
        max_verify_rounds=1,
    )
    res = agent.run(TASK, trace=Trace(task=TASK, run_id="demo-lit-001"))

    print(res.report())
    print("\n验证器结论（第一次故意编造 DOI，第二次修正后通过）：")
    for ev in res.trace.of_kind("verifier"):
        print("  -", ev.payload)

    out_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
    os.makedirs(out_dir, exist_ok=True)
    res.trace.to_json(os.path.join(out_dir, "demo_literature_trace.json"))
    with open(os.path.join(out_dir, "demo_literature_report.md"), "w", encoding="utf-8") as f:
        f.write(res.report())
    print(f"\n轨迹已导出到 {out_dir}/demo_literature_trace.json")
    return 0 if res.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
