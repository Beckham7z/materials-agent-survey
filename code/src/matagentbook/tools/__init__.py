"""工具（Tool）系统：Agent 与外部世界唯一的接口。

教学要点
--------
* 工具 = **名字 + 描述 + JSON Schema + 一个普通 Python 函数**。
* 描述和 schema 是写给**模型**看的，不是写给程序员看的。写清楚"什么时候用、
  参数单位是什么、返回什么、失败长什么样"，比写清楚算法更重要。
* 工具内部**必须**自己做输入校验和异常兜底：模型经常会传错类型、漏参数。
  一个工具崩掉不应该拖垮整个 agent 循环。
* 所有工具调用都应该经过 ``ToolRegistry``，这样才有统一的日志、权限检查与缓存。

模块结构：``tools`` 是一个**包**。``tools/tools_core.py`` 提供工具框架
（``Tool`` / ``ToolRegistry`` / ``@tool``），``tools_materials.py`` 提供材料科研
工具。本文件把两者一起导出，用户只需要 ``from matagentbook.tools import ...``。
"""

from .tools_core import Tool, ToolRegistry, ToolResult, tool  # noqa: F401
from ..tools_materials import (  # noqa: F401
    all_tools,
    analyze_table,
    ledger,
    log_experiment,
    materials_toolkit,
    mp_query,
    propose_composition,
    read_paper,
    run_dft,
    run_md,
    run_python,
    search_literature,
)

__all__ = [
    "Tool",
    "ToolRegistry",
    "ToolResult",
    "tool",
    "search_literature",
    "read_paper",
    "mp_query",
    "run_dft",
    "run_md",
    "analyze_table",
    "run_python",
    "propose_composition",
    "log_experiment",
    "materials_toolkit",
    "all_tools",
    "ledger",
]
