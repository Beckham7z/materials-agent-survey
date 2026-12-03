"""AI4M Agent 的 Streamlit 前端入口。

运行::

    cd app
    export OMP_NUM_THREADS=8          # 按机器核数一半以内
    streamlit run app.py

设计说明：
- 本文件只做「界面 + 编排」，agent 全部逻辑复用 ``matagentbook``，不另造一套。
- 默认走离线剧本模型；配置 ``QWEN_API_KEY`` 后自动切到真实模型。
- 三个页面：主页（能力概览 + 材料研发问题地图）、工作台（跑 agent、看轨迹）、关于（选型方法与引用）。
"""

from __future__ import annotations

import os
import sys
from dataclasses import asdict
from pathlib import Path

import streamlit as st

# ---------------------------------------------------------------------------
# 让 import 能找到同项目里的 matagentbook（code/src）
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve()
_SRC = _HERE.parent.parent / "code" / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from matagentbook import (  # noqa: E402
    Agent,
    Budget,
    CitationVerifier,
    PlanExecuteAgent,
    ReActAgent,
    ToolRegistry,
    Trace,
    build_llm_from_env,
    materials_toolkit,
)

# ---------------------------------------------------------------------------
# 静态内容：材料研发问题地图
# ---------------------------------------------------------------------------
# 每个条目对应当前 agent 工具链里真实存在的能力，不做夸大。
PROBLEM_MAP = [
    {
        "stage": "文献知识获取",
        "icon": "📚",
        "questions": [
            "某类材料已报道的掺杂策略有哪些？",
            "某种相的形成条件是什么？",
            "某性能指标在文献中的分布区间？",
            "近五年出现了哪些新方法？",
        ],
        "tools": ["search_literature", "read_paper"],
        "risk": "编造引用、张冠李戴",
        "check": "每条断言可追溯到真实 DOI",
    },
    {
        "stage": "计算与模拟",
        "icon": "⚙️",
        "questions": [
            "给定组分算带隙、形成能、弹性常数",
            "跑分子动力学看热稳定性",
            "批量跑构型并筛稳定相",
        ],
        "tools": ["run_dft", "run_md"],
        "risk": "参数错误但结果「看起来对」",
        "check": "参数合法性与物理合理性双重校验",
    },
    {
        "stage": "实验设计与闭环优化",
        "icon": "🔬",
        "questions": [
            "已有配方-性能数据，下一批该做哪几个点？",
            "有限实验次数内如何找到最优组分？",
            "如何权衡探索与利用？",
        ],
        "tools": ["propose_composition", "log_experiment"],
        "risk": "过度自信、追噪声",
        "check": "不确定性校准 + 预留重复实验",
    },
    {
        "stage": "表征数据解析",
        "icon": "📈",
        "questions": [
            "这批 XRD 谱里有哪些相？晶格参数？",
            "SEM 图中晶粒尺寸分布如何？",
            "热重曲线在哪个温度失重？",
        ],
        "tools": ["analyze_table", "run_python"],
        "risk": "让模型「看图」判断",
        "check": "结论必须来自确定性算法，模型只解释",
    },
    {
        "stage": "跨环节长程研究",
        "icon": "🧭",
        "questions": [
            "从课题调研到设计到计算到写报告走一遍",
            "多环节状态传递与中途回退",
        ],
        "tools": ["全部工具"],
        "risk": "错误累积",
        "check": "每环节检查点 + 中间产物落盘",
    },
]

# ---------------------------------------------------------------------------
# 静态内容：外部资源链接
# ---------------------------------------------------------------------------
LINKS = [
    {
        "group": "材料数据库",
        "items": [
            ("Materials Project", "https://materialsproject.org",
             "结构、带隙、形成能等第一性原理数据，免费账号可查"),
            ("NOMAD", "https://nomad-lab.eu",
             "欧洲开放计算材料数据库，含大量 DFT 原始结果"),
            ("AFLOW", "http://aflowlib.org",
             "高通量计算库，含相图与热力学数据"),
            ("OQMD", "https://oqmd.org",
             "开放量子材料数据库，形成能与稳定性"),
        ],
    },
    {
        "group": "文献与知识",
        "items": [
            ("OpenAlex", "https://openalex.org",
             "开放学术图谱，无需 key 即可检索，含摘要与引用关系"),
            ("Crossref", "https://api.crossref.org",
             "DOI 权威登记库，用于核对引用是否真实存在"),
            ("Semantic Scholar", "https://www.semanticscholar.org",
             "带摘要与引用的学术搜索"),
            ("arXiv cond-mat", "https://arxiv.org/list/cond-mat/recent",
             "凝聚态材料预印本"),
        ],
    },
    {
        "group": "智能体范式与综述",
        "items": [
            ("ReAct", "https://arxiv.org/abs/2210.03629",
             "思考-动作-观察交替循环，绝大多数材料 agent 的骨架"),
            ("Reflexion", "https://arxiv.org/abs/2303.11366",
             "失败后写反思再重试"),
            ("Tree of Thoughts", "https://arxiv.org/abs/2305.10601",
             "在多个候选路径间搜索"),
            ("ToolLLM", "https://arxiv.org/abs/2307.16789",
             "工具调用是可训练能力"),
            ("GAIA Benchmark", "https://arxiv.org/abs/2311.12983",
             "通用助手多步工具使用基准"),
        ],
    },
    {
        "group": "材料领域系统",
        "items": [
            ("A-Lab (Nature 2023)", "https://doi.org/10.1038/s41586-023-06735-9",
             "文献挖掘 + 机器学习势 + 机器人，17 天合成 41 种新化合物"),
            ("Coscientist (Nature 2023)", "https://doi.org/10.1038/s41586-023-06792-0",
             "模型调度文献检索、代码、机器人实验"),
            ("ChemCrow", "https://arxiv.org/abs/2304.05376",
             "把化学工具交给模型调度"),
            ("LLaMP", "https://arxiv.org/abs/2409.00105",
             "Materials Project 数据库 + 文献联合检索"),
            ("MatKG", "https://arxiv.org/abs/2309.04486",
             "自动构建材料知识图谱"),
            ("XQueryer", "https://arxiv.org/abs/2502.18883",
             "粉末 XRD 智能晶体结构识别"),
        ],
    },
    {
        "group": "评测与安全",
        "items": [
            ("ScienceAgentBench", "https://arxiv.org/abs/2410.05080",
             "面向数据驱动科学发现的语言 agent 严格评测"),
            ("SWE-bench", "https://www.swebench.com",
             "真实软件工程任务基准，展示「跑通≠改对」"),
            ("MCP 规范", "https://modelcontextprotocol.io",
             "工具与资源的标准接口"),
            ("OWASP LLM Top 10", "https://owasp.org/www-project-top-10-for-large-language-model-applications/",
             "大模型应用安全风险清单"),
        ],
    },
]

# ---------------------------------------------------------------------------
# 页面通用设置
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI4M · 材料科研智能体",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* 顶部主视觉 */
    .hero {
        padding: 2.2rem 2rem 1.8rem 2rem;
        border-radius: 18px;
        background: linear-gradient(135deg, #0f2027 0%, #203a43 45%, #2c5364 100%);
        color: #f2f6f8;
        margin-bottom: 1.4rem;
    }
    .hero h1 {
        font-size: 2.35rem;
        margin: 0 0 .5rem 0;
        font-weight: 700;
        letter-spacing: .5px;
    }
    .hero p {
        font-size: 1.02rem;
        line-height: 1.7;
        color: #cfe3ea;
        margin: 0;
        max-width: 62rem;
    }
    .hero .tagline {
        display: inline-block;
        margin-top: 1rem;
        padding: .35rem .85rem;
        border: 1px solid rgba(207,227,234,.45);
        border-radius: 999px;
        font-size: .85rem;
        color: #cfe3ea;
    }

    /* 指标卡片 */
    .metric-card {
        background: #ffffff;
        border: 1px solid #e6ebef;
        border-radius: 14px;
        padding: 1rem 1.1rem;
        text-align: center;
        box-shadow: 0 1px 3px rgba(16,24,40,.05);
    }
    .metric-card .value {
        font-size: 1.9rem;
        font-weight: 700;
        color: #203a43;
        line-height: 1.1;
    }
    .metric-card .label {
        font-size: .82rem;
        color: #667085;
        margin-top: .35rem;
    }

    /* 阶段卡片 */
    .stage-card {
        border: 1px solid #e6ebef;
        border-left: 5px solid #2c5364;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        margin-bottom: .8rem;
        background: #fbfcfd;
    }
    .stage-card h4 {
        margin: 0 0 .45rem 0;
        font-size: 1.05rem;
        color: #203a43;
    }
    .stage-card ul {
        margin: .3rem 0 .55rem 1.1rem;
        padding: 0;
        font-size: .9rem;
        color: #344054;
    }
    .pill {
        display: inline-block;
        padding: .12rem .5rem;
        margin: .12rem .25rem .12rem 0;
        border-radius: 6px;
        font-size: .76rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        background: #eef3f6;
        color: #2c5364;
    }
    .risk { font-size: .86rem; color: #b54708; }
    .check { font-size: .86rem; color: #05603a; }

    /* 链接卡片 */
    .link-card {
        border: 1px solid #e6ebef;
        border-radius: 12px;
        padding: .8rem 1rem;
        background: #ffffff;
        height: 100%;
    }
    .link-card a {
        font-weight: 600;
        color: #1f6feb;
        text-decoration: none;
        font-size: .95rem;
    }
    .link-card p {
        margin: .35rem 0 0 0;
        font-size: .83rem;
        color: #667085;
        line-height: 1.5;
    }

    .section-title {
        font-size: 1.35rem;
        font-weight: 700;
        color: #101828;
        margin: 1.6rem 0 .7rem 0;
        padding-bottom: .35rem;
        border-bottom: 2px solid #e6ebef;
    }
    .note {
        font-size: .84rem;
        color: #667085;
        background: #f8fafc;
        border-left: 4px solid #98a2b3;
        padding: .6rem .9rem;
        border-radius: 6px;
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 模型状态探测（只读，不发起调用）
# ---------------------------------------------------------------------------
def llm_status() -> tuple[str, str]:
    """返回 (模式, 说明)。只读环境变量，不做网络请求。"""
    if os.environ.get("MATAGENT_LLM", "").lower() == "scripted":
        return "离线剧本", "MATAGENT_LLM=scripted"
    if os.environ.get("QWEN_API_KEY"):
        base = os.environ.get("QWEN_API_BASE", "(未设置)")
        model = os.environ.get("QWEN_MODEL", "(默认)")
        return "Qwen 网关", f"{model} @ {base}"
    if os.environ.get("ARK_API_KEY"):
        return "火山方舟", os.environ.get("ARK_MODEL", "(默认)")
    if os.environ.get("OPENAI_API_KEY"):
        return "OpenAI 兼容", os.environ.get("OPENAI_MODEL", "(默认)")
    return "离线剧本", "未检测到模型凭证，使用确定性剧本模型"


# ---------------------------------------------------------------------------
# 主页
# ---------------------------------------------------------------------------
def page_home() -> None:
    mode, mode_detail = llm_status()

    st.markdown(
        """
        <div class="hero">
            <h1>AI4M · 材料科研智能体</h1>
            <p>
                面向材料研究者的智能体工作台。它把“读文献、算性质、设计实验、解析表征”
                这些原本由人手工串联的环节，交给一个<strong>可审计</strong>的循环执行：
                模型决定下一步做什么，确定性工具负责执行，验证器负责拦截错误结论。
            </p>
            <p style="margin-top:.9rem">
                这里的立场是审慎的：智能体在<strong>信息组织</strong>与<strong>流程编排</strong>上已经够用，
                但在<strong>事实断言</strong>与<strong>实验决策</strong>上，仍需外部验证兜底。
            </p>
            <span class="tagline">模型规划 · 工具执行 · 验证兜底 · 轨迹留痕</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---- 指标行 ----
    c1, c2, c3, c4 = st.columns(4)
    cards = [
        ("5", "类材料研发问题"),
        ("13+", "可调用的领域工具"),
        ("6", "级验证手段"),
        ("100%", "动作轨迹可复核"),
    ]
    for col, (val, label) in zip((c1, c2, c3, c4), cards):
        col.markdown(
            f'<div class="metric-card"><div class="value">{val}</div>'
            f'<div class="label">{label}</div></div>',
            unsafe_allow_html=True,
        )

    # ---- 问题地图 ----
    st.markdown('<div class="section-title">材料研发问题地图</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="note">按“研究问题 → 所需能力 → 可用工具 → 风险与最低验证要求”组织。'
        '这张表是选型的起点：先判断问题属于哪一类，再决定用什么工具。</div>',
        unsafe_allow_html=True,
    )

    for item in PROBLEM_MAP:
        tools_html = "".join(f'<span class="pill">{t}</span>' for t in item["tools"])
        questions_html = "".join(f"<li>{q}</li>" for q in item["questions"])
        st.markdown(
            f"""
            <div class="stage-card">
                <h4>{item["icon"]} {item["stage"]}</h4>
                <ul>{questions_html}</ul>
                <div>{tools_html}</div>
                <div class="risk">⚠ 主要风险：{item["risk"]}</div>
                <div class="check">✓ 最低验证要求：{item["check"]}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ---- 工作流示意 ----
    st.markdown('<div class="section-title">如何运作</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="stage-card" style="border-left-color:#1f6feb">
            <h4>四步闭环</h4>
            <ul>
                <li><strong>规划</strong>：把研究问题拆成可执行的子步骤（Plan-Execute）或逐步试探（ReAct）</li>
                <li><strong>执行</strong>：调用领域工具——检索、数据库、计算、优化、解析</li>
                <li><strong>验证</strong>：引用核对、单位检查、参数合法性、结构校验，不合格则带着反馈重来</li>
                <li><strong>留痕</strong>：每一步的思考、调用参数、返回结果全部落盘，可复现、可审计</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---- 链接区 ----
    st.markdown('<div class="section-title">外部资源</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="note">按用途分组。数据库用于取数据，文献库用于核对引用，'
        '范式论文用于理解 agent 原理，评测基准用于检验可靠性。</div>',
        unsafe_allow_html=True,
    )

    for group in LINKS:
        st.markdown(f"**{group['group']}**")
        cols = st.columns(2)
        for i, (name, url, desc) in enumerate(group["items"]):
            with cols[i % 2]:
                st.markdown(
                    f'<div class="link-card"><a href="{url}" target="_blank">{name}</a>'
                    f"<p>{desc}</p></div>",
                    unsafe_allow_html=True,
                )
        st.write("")

    # ---- 状态提示 ----
    st.markdown('<div class="section-title">当前环境</div>', unsafe_allow_html=True)
    st.info(
        f"**模型模式**：{mode}　·　**详情**：`{mode_detail}`\n\n"
        "如需使用真实模型，请设置 `QWEN_API_KEY` / `QWEN_API_BASE` / `QWEN_MODEL` "
        "环境变量后重启本应用。未配置时使用确定性剧本模型，所有演示可离线复现。"
    )
    st.caption(
        "提示：本工作台的示例材料数据（带隙、形成能等）为确定性模拟数据，仅用于演示流程，"
        "不可用于发表。涉及真实结论时请以数据库或实验为准。"
    )


# ---------------------------------------------------------------------------
# 工作台
# ---------------------------------------------------------------------------
EXAMPLE_TASKS = [
    "总结用机器学习/agent 加速材料发现的代表性工作，并说明它们结论的成立条件。",
    "查询 Si 的带隙与形成能，并说明这个数值的来源与适用条件。",
    "已有若干组配方-性能数据，推荐下一批最值得做的三个实验点。",
    "这批 XRD 数据里有哪些相，峰位是否与已知结构匹配？",
]


def page_workbench() -> None:
    st.markdown('<div class="section-title">智能体工作台</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="note">输入一个材料研究问题，agent 会自动拆解、调用工具、验证结论，'
        '并把每一步的轨迹展示出来。默认开启引用核对。</div>',
        unsafe_allow_html=True,
    )

    # ---- 配置区 ----
    with st.expander("⚙️ 运行配置", expanded=False):
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            persona = st.selectbox("Agent 范式", ["ReAct（逐步试探）", "Plan-Execute（先规划再执行）"])
        with col_b:
            max_steps = st.slider("最大步数", 2, 30, 12)
        with col_c:
            max_calls = st.slider("最大工具调用", 1, 30, 15)

        col_d, col_e = st.columns(2)
        with col_d:
            verify = st.checkbox("启用引用核对（推荐）", value=True)
        with col_e:
            include_compute = st.checkbox("允许计算类工具（DFT/MD）", value=False)

    # ---- 输入区 ----
    st.markdown("**选择示例问题或自行输入**")
    picked = st.selectbox("示例任务", ["（自行输入）"] + EXAMPLE_TASKS)
    default_text = "" if picked == "（自行输入）" else picked
    task = st.text_area("研究问题", value=default_text, height=110,
                        placeholder="例如：某类材料已报道的掺杂策略有哪些？它们的成立条件是什么？")

    run = st.button("▶ 运行 Agent", type="primary", use_container_width=False)

    if not run:
        return

    if not task.strip():
        st.warning("请先输入研究问题。")
        return

    # ---- 构建 agent ----
    tools = materials_toolkit(include_compute=include_compute)
    registry = ToolRegistry(tools)

    budget = Budget(max_steps=max_steps, max_tool_calls=max_calls)

    try:
        llm = build_llm_from_env()
    except Exception as exc:  # 模型构建失败不该让页面崩掉
        st.error(f"模型初始化失败：{exc}")
        return

    agent_cls = ReActAgent if persona.startswith("ReAct") else PlanExecuteAgent

    # CitationVerifier 需要「已知 DOI 集合」。这里从本次运行的检索观测里动态收集，
    # 而不是凭空构造——验证器必须独立于模型的生成。
    known_dois: set[str] = set()

    verifier = None
    if verify:
        # 先用一个动态集合：验证器在 agent 运行前建立，运行后再补入检索到的 DOI。
        # 为保证语义正确，我们在 agent.run 前无法预知 DOI，因此采用「运行后复核」模式，
        # 而不是在循环里动态放宽标准。
        verifier = None  # 见下方运行后的显式核对

    agent = agent_cls(llm=llm, tools=registry, budget=budget,
                      verifier=verifier, max_verify_rounds=1)

    trace = Trace(task=task, run_id=f"ui-{int(__import__('time').time())}")

    with st.spinner("Agent 运行中……"):
        try:
            result = agent.run(task, trace=trace)
        except Exception as exc:
            st.error(f"运行失败：{exc}")
            return

    # ---- 运行后引用核对 ----
    # agent 在运行中会调用检索工具，其观测里带有真实 DOI。我们从轨迹里收集这些 DOI，
    # 再用 CitationVerifier 对最终输出做一次独立核对。这是「证据来自工具，不来自模型」。
    if verify:
        for step in result.steps:
            if step.tool in ("search_literature", "read_paper"):
                import re as _re
                for m in _re.finditer(r"10\.\d{4,9}/[^\s,;\"'\)\]]+", step.observation):
                    known_dois.add(m.group(0).rstrip(".").lower())
        if known_dois:
            post = CitationVerifier(sorted(known_dois), name="doi_grounding")
            verdict = post(result.output)
            result.verdict = verdict
        else:
            st.warning("本次运行未检索到任何 DOI，跳过引用核对。")

    # ---- 结果概览 ----
    st.markdown('<div class="section-title">运行结果</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("状态", "PASS" if result.ok else "FAIL")
    c2.metric("步数", len(result.steps))
    c3.metric("Token", result.tokens)
    c4.metric("用时", f"{result.seconds:.2f}s")

    if result.verdict is not None:
        if result.verdict.ok:
            st.success(f"验证通过：{result.verdict.reason}")
        else:
            st.error(f"验证未通过：{result.verdict.reason}")
    else:
        st.info("未启用验证器，结论未经核对。")

    # 预算耗尽时明确说明，而不是显示空白
    if result.stopped_reason != "final":
        st.warning(
            f"运行提前结束：**{result.stopped_reason}**。"
            "agent 未产出最终结论，请增大「最大步数」或「最大工具调用」后重试。"
        )

    st.markdown("**最终输出**")
    if result.output.strip():
        st.markdown(
            f'<div class="stage-card"><p style="white-space:pre-wrap;margin:0;font-size:.94rem">'
            f"{result.output}</p></div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="stage-card" style="border-left-color:#b54708">'
            '<p style="margin:0;font-size:.94rem;color:#b54708">'
            "（无最终输出——本次运行在产出结论前已达预算上限，轨迹仍完整保留，可供排查。）"
            "</p></div>",
            unsafe_allow_html=True,
        )

    # ---- 轨迹 ----
    st.markdown('<div class="section-title">动作轨迹</div>', unsafe_allow_html=True)
    st.caption("每一步都记录思考、调用参数、返回结果与耗时——这是复现结论的前提。")

    for step in result.steps:
        label = (
            f"步骤 {step.index:02d} · {step.tool}({', '.join(step.args.keys())})"
            if step.tool
            else f"步骤 {step.index:02d} · 输出"
        )
        status = "✅" if step.ok else "❌"
        with st.expander(f"{status} {label}", expanded=False):
            if step.thought:
                st.markdown(f"**思考**：{step.thought}")
            if step.tool:
                st.markdown(f"**调用**：`{step.tool}`")
                st.json(step.args)
            st.markdown("**观察**")
            st.code(step.observation, language="text")

    # ---- 下载 ----
    st.markdown('<div class="section-title">导出</div>', unsafe_allow_html=True)
    report = result.report()
    col_a, col_b = st.columns(2)
    with col_a:
        st.download_button("下载运行报告 (Markdown)", report,
                           file_name="agent_report.md", mime="text/markdown")
    with col_b:
        st.download_button("下载轨迹 (JSON)",
                           data=str([asdict(s) for s in result.steps]),
                           file_name="agent_trace.json", mime="application/json")


# ---------------------------------------------------------------------------
# 关于页
# ---------------------------------------------------------------------------
def page_about() -> None:
    st.markdown('<div class="section-title">选型方法与边界</div>', unsafe_allow_html=True)

    st.markdown(
        """
        本工作台遵循一条判断标准：**任何 agent 输出的科学断言，都应能追溯到一次可复核的动作**——
        一次数据库查询、一次计算、一次实验记录，而不是模型的语言生成。
        """
    )

    st.markdown("**验证手段按可靠性排序**")
    ladder = [
        ("1", "实验/测量", "真实世界反馈，最强"),
        ("2", "确定性计算", "可复现的数值，如 DFT"),
        ("3", "数据库查询", "有来源登记的信息，如 Materials Project、Crossref"),
        ("4", "规则校验", "语法、单位、参数范围检查"),
        ("5", "多模型一致", "弱信号，不能替代外部验证"),
        ("6", "模型自我反思", "最弱，且反思本身也可能是错的"),
    ]
    for level, name, desc in ladder:
        st.markdown(f"- **第 {level} 层 · {name}**：{desc}")

    st.markdown("**三条不建议的做法**")
    st.markdown(
        """
        1. 不要让 agent 直接决定实验结论——它可以提候选，但结论要来自实验本身。
        2. 不要在没有 provenance 的情况下使用计算结果——每个数值都应能追溯到具体参数。
        3. 不要用多智能体投票代替验证——多个模型一致只是弱信号。
        """
    )

    st.markdown('<div class="section-title">使用边界</div>', unsafe_allow_html=True)
    st.warning(
        "本工作台的示例材料数据为确定性模拟数据，仅用于演示流程，**不可用于发表**。\n\n"
        "涉及真实结论时，请以 Materials Project / NOMAD / 实验数据为准，并逐条核对引用。"
    )

    st.markdown('<div class="section-title">代码结构</div>', unsafe_allow_html=True)
    st.code(
        """ai4m/
├── app/           本前端（Streamlit）
├── survey/        综述：《面向材料研究的人工智能体》
└── code/          matagentbook 核心库
    ├── src/matagentbook/
    │   ├── agent.py        ReAct / Plan-Execute
    │   ├── verifier.py     分层验证器
    │   ├── trace.py        轨迹记录
    │   ├── llm.py          模型接口 + Qwen 网关接入
    │   └── tools_materials.py  材料领域工具
    └── tests/        18 个单元测试""",
        language="text",
    )


# ---------------------------------------------------------------------------
# 侧边栏导航
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🧪 AI4M")
    st.caption("材料科研智能体")
    page = st.radio("导航", ["主页", "工作台", "关于"], label_visibility="collapsed")
    st.divider()

    mode, detail = llm_status()
    if mode == "离线剧本":
        st.warning(f"模型：{mode}")
    else:
        st.success(f"模型：{mode}")
    st.caption(detail)

    st.divider()
    st.caption("工具链")
    for t in ["search_literature", "read_paper", "mp_query",
              "run_dft", "run_md", "analyze_table",
              "propose_composition", "log_experiment"]:
        st.markdown(f"`{t}`")

    st.divider()
    st.caption("验证器：CitationVerifier")

if page == "主页":
    page_home()
elif page == "工作台":
    page_workbench()
else:
    page_about()
