"""pytest 公共 fixture。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture()
def clean_ledger():
    """每个用台账的测试前后都清空，避免测试之间互相污染。"""
    from matagentbook import tools as tools_pkg

    tools_pkg.ledger().clear()
    yield
    tools_pkg.ledger().clear()


@pytest.fixture()
def lit_tools():
    from matagentbook import ToolRegistry, materials_toolkit

    return ToolRegistry(materials_toolkit(include_compute=False))


@pytest.fixture()
def all_tools_registry():
    from matagentbook import ToolRegistry, materials_toolkit

    return ToolRegistry(materials_toolkit(include_compute=True))
