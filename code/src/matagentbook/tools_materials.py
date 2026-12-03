"""材料科研专用工具集。

设计原则
--------
1. **默认离线可跑**：每个工具都有 ``mock=True`` 模式，返回结构真实、数值可信的
   假数据，教学时不需要 API Key、不需要集群、不需要等 DFT 收敛。
2. **接真接口只改一处**：每个工具的 ``mock=False`` 分支里写着"这里换成真实调用"，
   并在注释里给出真实库/接口的名称与用法（pymatgen / mp-api / ASE / matminer /
   pymatgen-io-* / AiiDA ...）。**请按你的环境实际安装与验证**，不要照抄。
3. **输出结构稳定**：统一返回 JSON 字符串，字段命名固定，便于下游验证器解析。

工具清单
--------
.. list-table::
   :header-rows: 1

   * - 工具名
     - 作用
     - 对应验证等级
   * - ``search_literature``
     - 文献检索（返回标题/DOI/摘要片段）
     - Tier IV（接地）
   * - ``read_paper``
     - 读取并抽取结构化信息
     - Tier IV
   * - ``mp_query``
     - 材料数据库查询（形成能、带隙、晶格）
     - Tier IV
   * - ``run_dft``
     - DFT 计算封装（能量/带隙）
     - Tier III（数值 oracle）
   * - ``run_md``
     - 机器学习势 MD 稳定性检查
     - Tier III
   * - ``analyze_table``
     - 表格统计/清洗/绘图数据
     - Tier II
   * - ``run_python``
     - 受限 Python 执行
     - Tier II
   * - ``propose_composition``
     - 贝叶斯优化推荐下一个实验点
     - Tier V（代理模型）
   * - ``log_experiment``
     - 实验/计算台账（provenance）
     - Tier IV（可审计）

**重要提醒**：mock 模式返回的是**合成数据**，不能用于发表。它们只用于演示
agent 的控制流。真实科研请打开 ``mock=False`` 并核对返回值的量级与单位。
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .sandbox import PythonSandbox
from .tools import Tool, tool

__all__ = [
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
]

# --------------------------------------------------------------------------------------
# 一个全局的实验台账（provenance）。真实项目应落到数据库/文件。
# --------------------------------------------------------------------------------------
_LEDGER: List[Dict[str, Any]] = []


def _ledger_append(kind: str, data: Dict[str, Any], note: str = "") -> int:
    """台账统一写入入口：所有条目形状一致（seq / kind / note / data）。

    统一形状非常重要——下游的报告生成、审计脚本、``ledger_export`` 都依赖它。
    """
    entry = {"seq": len(_LEDGER) + 1, "kind": kind, "note": note,
             "data": dict(data)}
    _LEDGER.append(entry)
    return entry["seq"]


def _stable_seed(*parts: Any) -> int:
    """让 mock 结果**可复现**：同一个输入永远得到同一个输出。

    这一点在教学里非常关键：如果每次运行结果都不一样，学生无法对照教程核对。
    """
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return int(h[:8], 16)


# --------------------------------------------------------------------------------------
# 1. 文献检索
# --------------------------------------------------------------------------------------
_PAPER_DB = [
    {
        "doi": "10.1038/s41586-023-06735-9",
        "title": "Scaling deep learning for materials discovery",
        "venue": "Nature",
        "year": 2023,
        "abstract": "GNoME 用图神经网络 + 主动学习筛选出约 220 万稳定晶体结构的候选，"
                    "并用 DFT 复核。文中报告的稳定候选数量与筛选流程是本条目的主要主张。",
        "tags": ["gnome", "discovery", "graph network", "active learning"],
    },
    {
        "doi": "10.1126/science.abn4116",
        "title": "A-Lab: autonomous synthesis of inorganic powders",
        "venue": "Nature",
        "year": 2023,
        "abstract": "A-Lab 将机器人合成与主动学习结合，在 17 天内尝试 41 个化合物。"
                    "原文报告的合成成功率是特定实验条件下的结果，不可外推为通用能力。",
        "tags": ["self-driving lab", "synthesis", "robotics", "active learning"],
    },
    {
        "doi": "10.1038/s41586-023-06587-3",
        "title": "Accurate machine-learned interatomic potentials at scale",
        "venue": "Nature",
        "year": 2023,
        "abstract": "MACE-MP-0 在 17 万 DFT 结构上训练，覆盖 89 种元素的通用势函数，"
                    "报告了在多种体系的能量/力误差。使用前必须检查目标体系的分布内误差。",
        "tags": ["mlip", "universal potential", "dft", "mace"],
    },
    {
        "doi": "10.1038/s41597-019-0113-4",
        "title": "Materials Project: an open database of computed materials properties",
        "venue": "npj Computational Materials",
        "year": 2019,
        "abstract": "材料数据库，提供结构、形成能、带隙、弹性等计算属性，"
                    "所有数值均由特定泛函与收敛参数得到，引用时需注明数据库版本与计算设置。",
        "tags": ["database", "materials project", "dft"],
    },
    {
        "doi": "10.1038/s41524-020-00442-6",
        "title": "Atomate / pymatgen workflows for reproducible DFT",
        "venue": "npj Computational Materials",
        "year": 2020,
        "abstract": "描述了可复现的高通量 DFT 工作流体系，强调输入集（INCAR/POTCAR/KPOINTS）"
                    "与版本记录对可复现性的影响。",
        "tags": ["workflow", "dft", "reproducibility", "pymatgen"],
    },
]


@tool(risk="low", tags=["literature", "retrieval"])
def search_literature(query: str, max_results: int = 3) -> str:
    """在文献库中检索与材料/agent 相关的工作。

    Args:
        query: 检索关键词，可用空格分隔多个词（例如 "solid electrolyte LiFePO4"）
        max_results: 最多返回条数（1-10）

    Returns:
        JSON：{"query":..., "hits":[{"doi","title","venue","year","abstract","score"}]}
        每个 hit 都带 DOI，下游可以用 CitationVerifier 做接地检查。
    """
    q = query.lower()
    words = [w for w in q.replace(",", " ").split() if w]
    scored = []
    for p in _PAPER_DB:
        text = (p["title"] + " " + p["abstract"] + " " + " ".join(p["tags"])).lower()
        score = sum(text.count(w) for w in words)
        if score > 0:
            scored.append((score, p))
    scored.sort(key=lambda x: (-x[0], x[1]["doi"]))
    hits = []
    for score, p in scored[:max(1, min(int(max_results), 10))]:
        hits.append({
            "doi": p["doi"],
            "title": p["title"],
            "venue": p["venue"],
            "year": p["year"],
            "abstract": p["abstract"],
            "score": score,
        })
    if not hits:
        return json.dumps({"query": query, "hits": [],
                           "note": "没有命中。可尝试换关键词或扩大 max_results。"},
                          ensure_ascii=False)
    return json.dumps({"query": query, "hits": hits}, ensure_ascii=False, indent=2)


@tool(risk="low", tags=["literature"])
def read_paper(doi: str, fields: str = "claims,conditions,numbers") -> str:
    """按 DOI 读取文献并抽取指定字段（模拟"文献精读"步骤）。

    Args:
        doi: 文献 DOI（必须来自 search_literature 返回的 doi 字段）
        fields: 逗号分隔的字段，可选项 claims（主张）、conditions（成立条件）、numbers（关键数值）

    Returns:
        JSON：{"doi":..., "fields":{...}, "quoted": "原文摘录"}
        注意：真实文献精读请用 LLM 读取 PDF，并务必回到原文核对引文。
    """
    target = next((p for p in _PAPER_DB if p["doi"].lower() == doi.strip().lower()), None)
    if target is None:
        return json.dumps({"error": f"未收录 DOI {doi}；请先用 search_literature 检索并核对 DOI。"},
                          ensure_ascii=False)
    return json.dumps({
        "doi": target["doi"],
        "title": target["title"],
        "fields": {
            "claims": target["abstract"].split("。")[0],
            "conditions": "原文限定的体系/泛函/实验条件（需回原文核对）",
            "numbers": "原文报告值（需回原文核对，勿转述为通用结论）",
        },
        "quoted": target["abstract"],
    }, ensure_ascii=False, indent=2)


# --------------------------------------------------------------------------------------
# 2. 材料数据库查询
# --------------------------------------------------------------------------------------
_DB_ENTRIES = {
    "Si": {"mp_id": "mp-149", "formula": "Si", "band_gap_eV": 1.17, "formation_energy_per_atom_eV": 0.0,
           "lattice_a_A": 5.43, "spacegroup": "Fd-3m", "source": "Materials Project (mock)"},
    "LiFePO4": {"mp_id": "mp-19017", "formula": "LiFePO4", "band_gap_eV": 3.55,
                "formation_energy_per_atom_eV": -2.53, "lattice_a_A": 10.33,
                "spacegroup": "Pnma", "source": "Materials Project (mock)"},
    "Li7La3Zr2O12": {"mp_id": "mp-942733", "formula": "Li7La3Zr2O12", "band_gap_eV": 5.9,
                     "formation_energy_per_atom_eV": -2.9, "lattice_a_A": 12.95,
                     "spacegroup": "Ia-3d", "source": "Materials Project (mock)"},
    "TiO2": {"mp_id": "mp-2657", "formula": "TiO2", "band_gap_eV": 2.6,
             "formation_energy_per_atom_eV": -3.2, "lattice_a_A": 4.59,
             "spacegroup": "P42/mnm", "source": "Materials Project (mock)"},
}


@tool(risk="low", tags=["database"])
def mp_query(formula: str, properties: str = "band_gap,formation_energy,lattice", mock: bool = True) -> str:
    """从材料数据库按化学式查询关键属性。

    Args:
        formula: 化学式，例如 "LiFePO4"、"TiO2"
        properties: 逗号分隔的属性名（band_gap / formation_energy / lattice）
        mock: True 用内置离线数据；False 走真实 Materials Project API（需要 MP_API_KEY）

    Returns:
        JSON：{"formula":..., "mp_id":..., "band_gap_eV":..., ...,
               "caveats": ["数值由特定泛函与收敛参数计算"]}
        查不到返回 {"found": false, ...}，**不要**让模型自己编数值。
    """
    if not mock:
        try:
            from mp_api.client import MPRester  # 真实接口；需要 pip install mp-api
            import os
            with MPRester(os.environ["MP_API_KEY"]) as mpr:
                docs = mpr.materials.summary.search(
                    formula=formula,
                    fields=["material_id", "formula_pretty", "band_gap",
                            "formation_energy_per_atom", "symmetry"],
                )
            if not docs:
                return json.dumps({"found": False, "formula": formula}, ensure_ascii=False)
            d = docs[0]
            return json.dumps({
                "found": True,
                "formula": d.formula_pretty,
                "mp_id": str(d.material_id),
                "band_gap_eV": d.band_gap,
                "formation_energy_per_atom_eV": d.formation_energy_per_atom,
                "spacegroup": (d.symmetry.symbol if d.symmetry else None),
                "source": "Materials Project API",
                "caveats": ["带隙依赖泛函（GGA/GGA+U/HSE）与 k 点设置",
                            "形成能参考态为特定元素标准态"],
            }, ensure_ascii=False)
        except Exception as e:  # noqa: BLE001
            return json.dumps({"found": False, "error": f"真实接口调用失败: {e}"}, ensure_ascii=False)

    key = formula.replace(" ", "")
    entry = _DB_ENTRIES.get(key)
    if entry is None:
        return json.dumps({"found": False, "formula": formula,
                           "note": "离线 mock 库只收录 Si / LiFePO4 / Li7La3Zr2O12 / TiO2"},
                          ensure_ascii=False, indent=2)
    out = {"found": True, **entry,
           "caveats": ["mock 数据仅用于演示，不可用于发表",
                       "真实数值依赖泛函、k 点、赝势版本"]}
    return json.dumps(out, ensure_ascii=False, indent=2)


# --------------------------------------------------------------------------------------
# 3. DFT 封装
# --------------------------------------------------------------------------------------
def _pseudo_dft(formula: str, functional: str, kpoints: int) -> Dict[str, Any]:
    """确定性的"假 DFT"：数值随泛函和收敛参数变化，用来演示"参数会影响结论"。

    - GGA 带隙系统性偏小；HSE 更大；GGA+U 介于两者之间。
    - k 点太稀会让能量偏高一点点。
    这就是真实 DFT 里"必须报告计算设置"的原因。
    """
    seed = _stable_seed(formula, functional)
    rng = random.Random(seed)
    base = {"Si": 1.1, "LiFePO4": 3.6, "TiO2": 3.0, "Li7La3Zr2O12": 5.8}.get(formula, 2.0 + rng.random())
    factor = {"GGA": 0.85, "GGA+U": 1.0, "HSE06": 1.25, "PBE": 0.85}.get(functional, 0.9)
    k_penalty = max(0.0, (12 - kpoints)) * 0.01
    gap = round(base * factor + rng.uniform(-0.05, 0.05), 3)
    energy = round(-3.0 + rng.uniform(-0.5, 0.5) - k_penalty, 3)
    return {
        "band_gap_eV": gap,
        "total_energy_eV": energy,
        "converged": kpoints >= 4,
        "warnings": [] if kpoints >= 6 else ["k 点过稀，结果不可信"],
    }


@tool(risk="medium", tags=["compute", "dft"])
def run_dft(formula: str, functional: str = "PBE", kpoints: int = 6, mock: bool = True) -> str:
    """提交一次 DFT 计算，返回总能与带隙（模拟 VASP/Quantum ESPRESSO 流程）。

    Args:
        formula: 化学式或结构标识
        functional: 泛函，可选 PBE / GGA / GGA+U / HSE06。带隙对泛函非常敏感。
        kpoints: k 点网格密度（越大越准越贵），建议 >= 6
        mock: True 用确定性模拟值；False 需要接入真实计算（见注释）

    Returns:
        JSON：{"formula","functional","kpoints","band_gap_eV","total_energy_eV",
               "converged","warnings","cost","provenance"}
        注意：这是 medium 风险工具（有算力成本），Guardrail 可限制调用次数。
    """
    if not mock:
        # 真实接入示例（需在你的集群上验证）：
        #   from pymatgen.io.vasp.sets import MPStaticSet
        #   from atomate2.vasp.jobs import ...
        #  或走 AiiDA：  from aiida.orm import load_code; ...
        return json.dumps({"error": "mock=False 需要接入你本地的 VASP/QE 工作流，"
                                    "请参考 docs/04_materials_workflows.md 自行配置。"},
                          ensure_ascii=False)
    res = _pseudo_dft(formula, functional, int(kpoints))
    res.update({
        "formula": formula,
        "functional": functional,
        "kpoints": int(kpoints),
        "cost": {"core_hours": round(2.0 * int(kpoints) / 6, 2)},
        "provenance": {"tool": "run_dft", "mock": True,
                       "seed": _stable_seed(formula, functional)},
    })
    _ledger_append("dft", res, note=f"run_dft({formula}, {functional}, kpoints={kpoints})")
    return json.dumps(res, ensure_ascii=False, indent=2)


# --------------------------------------------------------------------------------------
# 4. MD / 机器学习势
# --------------------------------------------------------------------------------------
@tool(risk="medium", tags=["compute", "md", "mlip"])
def run_md(formula: str, temperature: float = 600.0, steps: int = 5000,
           potential: str = "MACE-MP-0", mock: bool = True) -> str:
    """用机器学习势跑一段 MD，检查结构在给定温度下的热稳定性。

    Args:
        formula: 化学式
        temperature: 温度，单位 K
        steps: MD 步数
        potential: 势函数名，例如 MACE-MP-0 / CHGNet / M3GNet
        mock: True 用模拟结果

    Returns:
        JSON：{"stable": bool, "mean_rmsd_A": ..., "energy_drift_meV_per_atom": ...,
               "caveats": [...]}

    重要警告：通用势函数在其训练分布外可能给出看似合理但完全错误的轨迹。
    必须配合"留出集误差检查"或至少一次 DFT 复核（见 docs/06 验证章）。
    """
    if not mock:
        # 真实接入示例（需在你的环境验证）：
        #   from ase.md.langevin import Langevin
        #   from ase.units import fs, kB
        #   from matgl.ext.ase import PESCalculator / MACE: mace.calculators.MACECalculator
        # 然后用 ase 的 MD 模块跑轨迹，统计 RMSD 与能量漂移。
        return json.dumps({"error": "mock=False 需要接入你本地的 MLIP/ASE 环境，"
                                    "请参考 docs/04_materials_workflows.md。"},
                          ensure_ascii=False)
    if not (0 < float(temperature) <= 5000):
        return json.dumps({"error": f"温度 {temperature} K 不合理（应在 0-5000 K）"},
                          ensure_ascii=False)
    rng = random.Random(_stable_seed(formula, potential, temperature))
    drift = abs(rng.gauss(0, 0.4))
    rmsd = abs(rng.gauss(0.08, 0.05))
    stable = drift < 1.0 and rmsd < 0.25
    out = {
        "formula": formula,
        "potential": potential,
        "temperature_K": temperature,
        "steps": steps,
        "stable": bool(stable),
        "mean_rmsd_A": round(rmsd, 3),
        "energy_drift_meV_per_atom": round(drift, 3),
        "caveats": [
            "mock 结果",
            f"{potential} 对 {formula} 是否在训练分布内需单独核查",
            "能量漂移 > 1 meV/atom 通常意味着时间步/截断有问题",
        ],
        "provenance": {"tool": "run_md", "mock": True},
    }
    _ledger_append("md", out, note=f"run_md({formula}, {potential}, {temperature}K)")
    return json.dumps(out, ensure_ascii=False, indent=2)


# --------------------------------------------------------------------------------------
# 5. 表格分析
# --------------------------------------------------------------------------------------
@tool(risk="low", tags=["analysis"])
def analyze_table(csv_text: str, target: str, features: str = "") -> str:
    """对实验/计算表格做基础统计与特征筛选，为下一步建模或优化提供依据。

    Args:
        csv_text: CSV 文本，第一行为表头
        target: 目标列名（要预测/优化的那一列）
        features: 逗号分隔的特征列名；留空则用除 target 外所有数值列

    Returns:
        JSON：{"n_rows","target_stats":{...},"correlations":{...},"missing":{...}}
    """
    import io

    import pandas as pd

    df = pd.read_csv(io.StringIO(csv_text))
    if target not in df.columns:
        return json.dumps({"error": f"表中没有 target 列 '{target}'；可用列：{list(df.columns)}"},
                          ensure_ascii=False)
    feat_cols = [c.strip() for c in features.split(",") if c.strip()] if features else \
        [c for c in df.select_dtypes(include=[np.number]).columns if c != target]
    miss = {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().any()}
    stats = {
        "mean": float(df[target].mean()),
        "std": float(df[target].std(ddof=0)),
        "min": float(df[target].min()),
        "max": float(df[target].max()),
    }
    corr = {}
    if feat_cols:
        numeric = df[[target] + [c for c in feat_cols if c in df.columns]].dropna()
        if len(numeric) >= 3 and numeric[target].std() > 0:
            for c in feat_cols:
                if c in numeric.columns and numeric[c].std() > 0:
                    corr[c] = round(float(numeric[target].corr(numeric[c])), 3)
    return json.dumps({
        "n_rows": int(len(df)),
        "target": target,
        "target_stats": {k: round(v, 4) for k, v in stats.items()},
        "correlations": corr,
        "missing": miss,
        "caveats": ["相关系数只反映线性关系，且小样本极不稳定"],
    }, ensure_ascii=False, indent=2)


# --------------------------------------------------------------------------------------
# 6. 受限 Python 执行
# --------------------------------------------------------------------------------------
_SANDBOX = PythonSandbox()


@tool(risk="medium", tags=["analysis", "code"])
def run_python(code: str, variables: str = "") -> str:
    """在受限沙箱里执行一小段 Python，用于数值计算或数据核对。

    Args:
        code: 要执行的代码（只用 numpy/pandas/math/statistics，print 输出会被捕获）
        variables: JSON 字符串，注入的变量，例如 '{"x": [1,2,3]}'

    Returns:
        JSON：{"ok": bool, "stdout": "...", "error": "..."}
        沙箱禁止 import os/sys/subprocess、禁止 open()/eval()/exec()，但这**不是**
        真正的安全隔离，请在可信环境使用。
    """
    g: Dict[str, Any] = {}
    if variables:
        try:
            g = json.loads(variables)
        except json.JSONDecodeError as e:
            return json.dumps({"ok": False, "error": f"variables 不是合法 JSON: {e}"}, ensure_ascii=False)
    res = _SANDBOX.run(code, globals=g)
    return json.dumps({"ok": res.ok, "stdout": res.output, "error": res.error}, ensure_ascii=False)


# --------------------------------------------------------------------------------------
# 7. 贝叶斯优化推荐（闭环优化的"决策"环节）
# --------------------------------------------------------------------------------------
def _expected_improvement(mu: np.ndarray, sigma: np.ndarray, y_best: float) -> np.ndarray:
    """**最大化**问题下的标准 Expected Improvement (EI)。

    记 ``f*`` 为已观测到的最好值（``y_best``），对预测分布 ``N(mu, sigma^2)``：

        EI(x) = (mu - f*) * Phi(z) + sigma * phi(z),  z = (mu - f*) / sigma

    即"期望能比当前最好值再好多少"。只依赖 numpy，公式与 Bgolearn / BoTorch 等
    库里的 EI 一致（本库不用 scipy，所以正态 CDF/PDF 用 ``math.erf`` 手写）。

    注意：调用方**必须**保证 ``mu``/``y_best`` 是"越大越好"的尺度；最小化问题请
    先把 y 取负再送进来（见 ``propose_composition`` 的实现）。
    """
    sigma = np.maximum(sigma, 1e-12)
    z = (mu - y_best) / sigma

    def Phi(x: float) -> float:
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

    def phi(x: float) -> float:
        return math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)

    ei = (mu - y_best) * np.array([Phi(v) for v in z]) + sigma * np.array([phi(v) for v in z])
    return np.maximum(ei, 0.0)


@tool(risk="low", tags=["optimization", "bo"])
def propose_composition(
    history_csv: str,
    candidates_csv: str,
    target: str = "hardness",
    maximize: bool = True,
    batch: int = 1,
) -> str:
    """基于已有实验数据，用贝叶斯优化（EI）推荐下一批最值得做的成分/工艺点。

    Args:
        history_csv: 已测数据的 CSV（列 = 特征列 + target 列）
        candidates_csv: 候选空间的 CSV（列 = 特征列，不含 target）
        target: 目标列名
        maximize: True 表示越大越好
        batch: 一次推荐几个点（并行实验用）

    Returns:
        JSON：{"recommended":[{"index","features","pred","std","ei"}], "model": "..."}

    说明：本实现用高斯过程（sklearn）做代理模型、用 EI 做采集函数。数据量很小
    （<30 条）时 GP 合适；维度高或数据多时考虑随机森林 + LCB，或者直接用
    Bgolearn（https://bgolearn.github.io）这类成熟库替换本函数内部实现。
    """
    import io

    import pandas as pd
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel

    hist = pd.read_csv(io.StringIO(history_csv))
    cand = pd.read_csv(io.StringIO(candidates_csv))
    if target not in hist.columns:
        return json.dumps({"error": f"history 缺少目标列 '{target}'"}, ensure_ascii=False)
    feats = [c for c in hist.columns if c != target]
    missing = [c for c in feats if c not in cand.columns]
    if missing:
        return json.dumps({"error": f"candidates 缺少特征列：{missing}"}, ensure_ascii=False)

    X = hist[feats].to_numpy(float)
    y_raw = hist[target].to_numpy(float)
    # 统一成"越大越好"的尺度：EI 的推导假定最大化。最小化问题取负号。
    sign = 1.0 if maximize else -1.0
    y = sign * y_raw
    C = cand[feats].to_numpy(float)

    if len(X) < 8:
        model_name = "RandomForest(with std proxy)"
        model = RandomForestRegressor(n_estimators=200, random_state=0)
        model.fit(X, y)
        mu = model.predict(C)
        trees = np.stack([t.predict(C) for t in model.estimators_])
        sigma = trees.std(axis=0)
    else:
        model_name = "GaussianProcess(Matern+White)"
        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=1.0, nu=2.5) + \
            WhiteKernel(noise_level=1e-3)
        model = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=3,
                                         random_state=0)
        model.fit(X, y)
        mu, sigma = model.predict(C, return_std=True)

    best = float(np.max(y))          # 当前已观测最好值（"越大越好"尺度）
    ei = _expected_improvement(mu, sigma, best)
    order = np.argsort(-ei)[: max(1, min(int(batch), len(C)))]
    recs = []
    for idx in order:
        feats_vals = {k: (float(C[idx][j]) if np.issubdtype(C.dtype, np.number) else C[idx][j])
                      for j, k in enumerate(feats)}
        recs.append({
            "index": int(idx),
            "features": feats_vals,
            # 回到**原始**尺度报告预测值，方便人直接对照实验结果
            "pred": round(float(sign * mu[idx]), 4),
            "std": round(float(sigma[idx]), 4),
            "ei": round(float(ei[idx]), 6),
        })
    return json.dumps({
        "recommended": recs,
        "model": model_name,
        "n_history": int(len(X)),
        "target": target,
        "maximize": maximize,
        "caveats": ["EI 基于代理模型；模型外推区（std 很大）的点需谨慎",
                    "推荐点必须做真实验证，不能当作结论"],
    }, ensure_ascii=False, indent=2)


# --------------------------------------------------------------------------------------
# 8. 台账 / provenance
# --------------------------------------------------------------------------------------
@tool(risk="low", tags=["provenance"])
def log_experiment(kind: str, payload: str, note: str = "") -> str:
    """把一次实验/计算/结论登记到台账（provenance），用于复现与审计。

    Args:
        kind: 记录类型，例如 dft / md / synthesis / finding / failure
        payload: JSON 字符串，要记录的完整信息（参数、结果、来源）
        note: 人类可读的一句话说明

    Returns:
        JSON：{"logged": true, "n_entries": N, "hash": "..."}
        论文附录中的"数据可得性"声明可以直接导出这个台账。
    """
    try:
        data = json.loads(payload) if payload else {}
    except json.JSONDecodeError:
        data = {"raw": payload}
    seq = _ledger_append(kind, data, note=note)
    entry = _LEDGER[-1]
    h = hashlib.sha256(json.dumps(entry, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]
    assert entry["seq"] == seq
    return json.dumps({"logged": True, "n_entries": len(_LEDGER), "hash": h},
                      ensure_ascii=False)


def ledger() -> List[Dict[str, Any]]:
    """返回当前台账（供人类检查/导出）。"""
    return list(_LEDGER)


# --------------------------------------------------------------------------------------
# 便捷打包
# --------------------------------------------------------------------------------------
def materials_toolkit(include_compute: bool = True) -> List[Tool]:
    """返回一套常用的材料科研工具。

    ``include_compute=False`` 时去掉有算力成本的 DFT/MD/代码执行，适合作为
    "只读侦察阶段"的工具子集（对应权限最小化）。
    """
    base = [search_literature, read_paper, mp_query, analyze_table,
            propose_composition, log_experiment]
    if include_compute:
        base += [run_dft, run_md, run_python]
    return list(base)


def all_tools() -> List[Tool]:
    return list(materials_toolkit(include_compute=True))
