"""快速自检：不需要 pytest 就能看出环境是否正确。"""

from __future__ import annotations

import sys


def main() -> int:
    print(f"Python {sys.version.split()[0]}")
    try:
        import matagentbook
        print(f"matagentbook {matagentbook.__version__} 导入成功")
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] 导入失败：{e}")
        print("   如果是从源码目录运行，请先 pip install -e . 或设置 PYTHONPATH=src")
        return 1

    from matagentbook import ScriptedLLM, ToolRegistry, Agent, tool
    from matagentbook.tools import materials_toolkit

    @tool
    def add(a: float, b: float) -> float:
        """两数相加。"""
        return a + b

    llm = ScriptedLLM([
        {"thought": "需要算一下", "tool": "add", "args": {"a": 1, "b": 2}},
        {"thought": "够了", "final": "结果是 3。"},
    ])
    res = Agent(llm=llm, tools=ToolRegistry([add])).run("1+2 等于多少？")
    ok = res.ok and "3" in res.output
    print(f"{'[OK]' if ok else '[FAIL]'} 最小 agent 循环：{res.output}")

    tools = ToolRegistry(materials_toolkit())
    print(f"[OK] 材料工具 {len(tools)} 个：{', '.join(tools.names())}")

    lit = tools.call("search_literature", {"query": "GNoME discovery"})
    print(f"{'[OK]' if lit.ok else '[FAIL]'} 文献检索返回 {len(lit.output)} 字符")

    bo = tools.call("propose_composition", {
        "history_csv": "x,y,hardness\n1,2,100\n2,1,98\n3,3,120\n4,2,110\n5,5,130\n6,4,125\n7,1,95\n8,6,140\n9,3,118\n10,4,128",
        "candidates_csv": "x,y\n1,1\n2,4\n5,2\n6,6\n3,5",
        "target": "hardness",
        "batch": 2,
    })
    print(f"{'[OK]' if bo.ok else '[FAIL]'} 贝叶斯优化推荐：{bo.output[:160]}...")

    return 0 if ok and lit.ok and bo.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
