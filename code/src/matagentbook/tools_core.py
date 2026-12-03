"""兼容层：旧版 ``matagentbook.tools`` 曾是模块，现在 ``tools_core`` 位于 ``tools`` 包内。

保留本文件是为了让早先写的 ``from matagentbook.tools import tool`` /
``from matagentbook.tools_core import ToolRegistry`` 两种写法都能用。
真实实现见 ``matagentbook/tools/tools_core.py``。
"""

from .tools.tools_core import Tool, ToolRegistry, ToolResult, tool  # noqa: F401

__all__ = ["Tool", "ToolResult", "ToolRegistry", "tool"]
