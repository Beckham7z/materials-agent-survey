"""受限 Python 执行沙箱（Tier II 验证器的主力）。

教学要点
--------
"让 agent 写代码然后跑起来"是当前**验证信号最强**的通用手段之一：代码要么跑通
要么报错，要么输出对要么对不上——这是可执行测试（Tier II）。

但直接 ``exec`` 模型生成的代码是灾难。本模块提供两层隔离：

1. **静态黑名单**：扫描源码，出现 ``import os/subprocess/socket/ctypes``、
   ``open(``、``__import__``、``eval/exec`` 之类直接拒绝。
2. **受限内置**：执行时 ``__builtins__`` 白名单化，只留数学/迭代相关的东西，
   并提供 ``np``、``pd``、``math``、``statistics``。

这**不是**真正的安全沙箱（真正的隔离需要容器/子进程/权限降级）。生产环境请把
代码放到 Docker/gVisor/firejail 里跑，并给 CPU/内存/时间配额。本模块的定位是
"教学 + 本地可信环境"，并在文档里反复提醒这一点。
"""

from __future__ import annotations

import io
import re
import traceback
from contextlib import redirect_stdout
from typing import Any, Dict, Optional

__all__ = ["PythonSandbox", "SandboxResult"]

_FORBIDDEN_PATTERNS = [
    r"\bimport\s+(os|sys|subprocess|socket|shutil|ctypes|importlib|pickle|multiprocessing|threading|requests|urllib|http)\b",
    r"\bfrom\s+(os|sys|subprocess|socket|shutil|ctypes|importlib|pickle|multiprocessing|threading|requests|urllib|http)\s+import\b",
    r"\b__import__\b",
    r"\beval\s*\(",
    r"\bexec\s*\(",
    r"\bcompile\s*\(",
    r"\bopen\s*\(",
    r"\bglobals\s*\(",
    r"\blocals\s*\(",
    r"\bgetattr\s*\(.*__",
    r"\bsetattr\s*\(",
    r"\bdelattr\s*\(",
    r"\binput\s*\(",
    r"rm\s+-rf",
]

_SAFE_BUILTINS = {
    name: __builtins__[name] if isinstance(__builtins__, dict) else getattr(__builtins__, name)
    for name in [
        "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "float",
        "format", "frozenset", "int", "isinstance", "len", "list", "map", "max", "min",
        "pow", "print", "range", "reversed", "round", "set", "slice", "sorted", "str",
        "sum", "tuple", "zip", "True", "False", "None", "Exception", "ValueError",
        "TypeError", "ZeroDivisionError", "KeyError", "IndexError", "AssertionError",
    ]
    if (isinstance(__builtins__, dict) and name in __builtins__)
    or (not isinstance(__builtins__, dict) and hasattr(__builtins__, name))
}


class SandboxResult:
    def __init__(self, ok: bool, output: str = "", error: str = "", namespace: Optional[Dict[str, Any]] = None):
        self.ok = ok
        self.output = output
        self.error = error
        self.namespace = namespace or {}

    def __bool__(self) -> bool:
        return self.ok

    def __repr__(self) -> str:
        return f"SandboxResult(ok={self.ok}, output={self.output[:80]!r}, error={self.error[:80]!r})"


class PythonSandbox:
    """执行一段（受限的）Python 代码。

    ::

        sb = PythonSandbox()
        res = sb.run("import numpy as np\\nprint(np.mean([1,2,3]))")
        assert res.ok and "2.0" in res.output
        # 拿回变量，供后续验证器使用
        res2 = sb.run("result = x * 2", globals={"x": 21})
        assert res2.namespace["result"] == 42
    """

    def __init__(self, allow_numpy: bool = True, allow_pandas: bool = True, max_output: int = 20000) -> None:
        self.allow_numpy = allow_numpy
        self.allow_pandas = allow_pandas
        self.max_output = max_output

    # ------------------------------------------------------------------ 静态检查
    def check_source(self, code: str) -> Optional[str]:
        for pat in _FORBIDDEN_PATTERNS:
            if re.search(pat, code):
                return f"源码包含被禁止的模式：/{pat}/"
        return None

    # ------------------------------------------------------------------ 执行
    def run(self, code: str, globals: Optional[Dict[str, Any]] = None, timeout_s: int = 30) -> SandboxResult:
        bad = self.check_source(code)
        if bad:
            return SandboxResult(False, error=bad)
        if timeout_s > 300:
            return SandboxResult(False, error="timeout_s 不得超过 300 秒")

        ns: Dict[str, Any] = {"__builtins__": dict(_SAFE_BUILTINS)}
        try:
            import math
            import statistics
            ns["math"] = math
            ns["statistics"] = statistics
            if self.allow_numpy:
                import numpy as np  # noqa: F401
                ns["np"] = np
                ns["numpy"] = np
            if self.allow_pandas:
                import pandas as pd  # noqa: F401
                ns["pd"] = pd
                ns["pandas"] = pd
        except ImportError:
            pass
        if globals:
            for k, v in globals.items():
                if k != "__builtins__":
                    ns[k] = v

        buf = io.StringIO()
        try:
            with redirect_stdout(buf):
                exec(compile(code, "<sandbox>", "exec"), ns, ns)  # noqa: S102 - 教学用途，已做静态过滤
        except Exception as e:  # noqa: BLE001
            out = buf.getvalue()[: self.max_output]
            return SandboxResult(False, output=out,
                                 error=f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}",
                                 namespace={k: v for k, v in ns.items()
                                            if not k.startswith("__") and k not in ("np", "pd", "numpy", "pandas", "math", "statistics")})
        out = buf.getvalue()[: self.max_output]
        public = {k: v for k, v in ns.items()
                  if not k.startswith("__") and k not in ("np", "pd", "numpy", "pandas", "math", "statistics")}
        return SandboxResult(True, output=out, namespace=public)
