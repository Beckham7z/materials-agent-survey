"""真实文献检索层：OpenAlex + Crossref（都不需要 API Key）。

为什么用这两个
--------------
* **OpenAlex**：开放、覆盖广、返回结构化字段（DOI、年份、被引数、摘要倒排索引、
  作者、机构），而且 ``/works`` 支持 ``search`` / ``filter`` / ``sort``，适合
  "按主题找代表作"。
* **Crossref**：DOI 的官方注册库，适合做**DOI 真实性核对**（``/works/{doi}``）。

两者都无需 Key，内网单机部署时不会因为没配 Key 而跑不起来；有 Key 时（OpenAlex
免费 key、Crossref polite pool 邮箱）可提高配额，本模块通过环境变量支持。

设计原则
--------
1. **任何网络失败都不抛异常**，返回 ``ok=False`` 的结构化结果，让上层（agent 或 UI）
   明确告诉用户"没查到"而不是编一个结果。
2. **摘要还原**：OpenAlex 只给 ``abstract_inverted_index``（词 -> 位置列表），必须
   自己还原成正常语序的摘要，否则模型读到的是乱序词袋。
3. **可复现**：所有请求都记录 URL 与耗时，写进报告附录。
"""

from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

__all__ = [
    "Paper",
    "SearchResult",
    "search_openalex",
    "lookup_doi_crossref",
    "verify_doi",
    "reconstruct_abstract",
    "OPENALEX_BASE",
    "CROSSREF_BASE",
]

OPENALEX_BASE = "https://api.openalex.org"
CROSSREF_BASE = "https://api.crossref.org"
# 礼貌池：Crossref/OpenAlex 都建议带一个联系邮箱，配额更高且更稳定。
# 未设置时用项目默认值；**不会**影响功能。
CONTACT_EMAIL = os.environ.get("MATAGENT_CONTACT_EMAIL", "matagentbook@example.org")
OPENALEX_KEY = os.environ.get("OPENALEX_API_KEY", "")
HTTP_TIMEOUT = float(os.environ.get("MATAGENT_HTTP_TIMEOUT", "20"))


@dataclass
class Paper:
    """一篇文献的统一表示（字段与两个数据源对齐后取并集）。"""

    doi: str
    title: str
    year: Optional[int] = None
    venue: str = ""
    authors: List[str] = field(default_factory=list)
    cited_by: Optional[int] = None
    abstract: str = ""
    source: str = ""          # openalex / crossref
    openalex_id: str = ""
    landing_url: str = ""
    is_retracted: Optional[bool] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def short(self, n: int = 120) -> str:
        return f"{self.title} ({self.year}) — {self.venue} — doi:{self.doi}"[:n]


@dataclass
class SearchResult:
    ok: bool
    query: str
    papers: List[Paper] = field(default_factory=list)
    total: Optional[int] = None
    error: str = ""
    request_url: str = ""
    latency_s: float = 0.0

    def to_json(self) -> str:
        return json.dumps({
            "ok": self.ok, "query": self.query, "total": self.total,
            "error": self.error, "request_url": self.request_url,
            "latency_s": round(self.latency_s, 3),
            "papers": [p.to_dict() for p in self.papers],
        }, ensure_ascii=False, indent=2)


# --------------------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------------------
def _get_json(url: str) -> tuple[Optional[Dict[str, Any]], str]:
    """最小 HTTP 封装。返回 ``(json_or_None, error_msg)``。

    不用 requests 是为了少一个依赖；urllib 足够。
    """
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": f"matagentbook/0.1 (mailto:{CONTACT_EMAIL})",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
            raw = resp.read()
        return json.loads(raw.decode("utf-8")), ""
    except urllib.error.HTTPError as e:  # 429 / 404 / 500 等
        return None, f"HTTP {e.code}: {e.reason}"
    except urllib.error.URLError as e:
        return None, f"网络不可达: {e.reason}"
    except json.JSONDecodeError as e:
        return None, f"返回内容不是合法 JSON: {e}"
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"


# --------------------------------------------------------------------------------------
# 摘要还原
# --------------------------------------------------------------------------------------
def reconstruct_abstract(inverted_index: Optional[Dict[str, List[int]]]) -> str:
    """把 OpenAlex 的 ``abstract_inverted_index`` 还原成正常语序。

    格式是 ``{"word": [pos1, pos2, ...], ...}``：每个词出现的位置列表。
    还原方式：建立一个"位置 -> 词"的表，再按位置顺序拼接。

    这是 OpenAlex 文档里给出的标准做法；不做这一步，模型拿到的就是乱序词袋。
    """
    if not inverted_index:
        return ""
    positions: Dict[int, str] = {}
    for word, idxs in inverted_index.items():
        for i in idxs:
            positions[i] = word
    if not positions:
        return ""
    return " ".join(positions[i] for i in sorted(positions))


def _clean_doi(raw: Optional[str]) -> str:
    """OpenAlex 返回的 doi 带 ``https://doi.org/`` 前缀，统一剥掉。"""
    if not raw:
        return ""
    d = raw.strip()
    for pre in ("https://doi.org/", "http://doi.org/", "doi:"):
        if d.lower().startswith(pre):
            d = d[len(pre):]
    return d


# --------------------------------------------------------------------------------------
# OpenAlex 检索
# --------------------------------------------------------------------------------------
def search_openalex(
    query: str,
    max_results: int = 10,
    from_year: Optional[int] = None,
    sort: str = "relevance",
    only_with_doi: bool = True,
) -> SearchResult:
    """在 OpenAlex 里按关键词检索文献。

    Args:
        query: 检索词（空格分隔即可，OpenAlex 会在标题/摘要/全文中匹配）
        max_results: 返回条数上限（1-50）
        from_year: 只要该年及以后（用于"近五年进展"）
        sort: ``relevance``（相关度）或 ``cited_by_count``（被引最多，找代表作）
        only_with_doi: 只保留有 DOI 的条目。**强烈建议 True**，因为下游的引用
            接地验证要靠 DOI；没有 DOI 的条目没法被核对。

    Returns:
        ``SearchResult``；``ok=False`` 时 ``error`` 说明原因（不是编造的空结果）。
    """
    t0 = time.time()
    n = max(1, min(int(max_results), 50))
    params: Dict[str, str] = {
        "search": query,
        "per-page": str(n),
        "mailto": CONTACT_EMAIL,
    }
    filters = []
    if from_year:
        filters.append(f"from_publication_date:{int(from_year)}-01-01")
    if only_with_doi:
        filters.append("has_doi:true")
    if filters:
        params["filter"] = ",".join(filters)
    if sort == "cited_by_count":
        params["sort"] = "cited_by_count:desc"
    if OPENALEX_KEY:
        params["api_key"] = OPENALEX_KEY

    url = f"{OPENALEX_BASE}/works?" + urllib.parse.urlencode(params)
    data, err = _get_json(url)
    if data is None:
        return SearchResult(ok=False, query=query, error=err, request_url=url,
                            latency_s=time.time() - t0)

    papers: List[Paper] = []
    for w in data.get("results", []):
        doi = _clean_doi(w.get("doi"))
        if not doi:
            continue
        loc = w.get("primary_location") or {}
        src = (loc.get("source") or {}) or {}
        authors = [
            (a.get("author") or {}).get("display_name", "")
            for a in (w.get("authorships") or [])
        ]
        papers.append(Paper(
            doi=doi,
            title=(w.get("display_name") or w.get("title") or "").strip(),
            year=w.get("publication_year"),
            venue=src.get("display_name") or "",
            authors=[a for a in authors if a],
            cited_by=w.get("cited_by_count"),
            abstract=reconstruct_abstract(w.get("abstract_inverted_index")),
            source="openalex",
            openalex_id=w.get("id", ""),
            landing_url=loc.get("landing_page_url") or "",
            is_retracted=w.get("is_retracted"),
        ))
    total = (data.get("meta") or {}).get("count")
    return SearchResult(ok=True, query=query, papers=papers, total=total,
                        request_url=url, latency_s=time.time() - t0)


# --------------------------------------------------------------------------------------
# Crossref：DOI 核对
# --------------------------------------------------------------------------------------
def lookup_doi_crossref(doi: str) -> tuple[Optional[Paper], str]:
    """用 Crossref 查一个 DOI 是否真实存在，返回注册库里记录的元数据。

    用途：
    * 作为 **Tier IV 引用接地** 的独立核对源——模型引用的 DOI 必须先在这里查得到；
    * 拿到权威的标题/作者/年份，用于纠正模型转述时的错漏。

    返回 ``(paper_or_None, error)``。
    """
    d = _clean_doi(doi)
    if not d:
        return None, "DOI 为空"
    url = f"{CROSSREF_BASE}/works/{urllib.parse.quote(d)}?mailto={CONTACT_EMAIL}"
    data, err = _get_json(url)
    if data is None:
        return None, err
    m = data.get("message") or {}
    title = " ".join(m.get("title") or [])
    authors = []
    for a in m.get("author") or []:
        name = " ".join(x for x in [a.get("given"), a.get("family")] if x)
        if name:
            authors.append(name)
    year = None
    for key in ("published-print", "published-online", "issued"):
        parts = (m.get(key) or {}).get("date-parts") or []
        if parts and parts[0] and parts[0][0]:
            year = int(parts[0][0])
            break
    return Paper(
        doi=d,
        title=title.strip(),
        year=year,
        venue=" ".join(m.get("container-title") or []),
        authors=authors,
        cited_by=m.get("is-referenced-by-count"),
        abstract=(m.get("abstract") or ""),
        source="crossref",
        landing_url=m.get("URL") or "",
    ), ""


def verify_doi(doi: str) -> Dict[str, Any]:
    """核对一个 DOI；返回结构化结果，方便直接给验证器/UI 用。"""
    paper, err = lookup_doi_crossref(doi)
    if paper is None:
        return {"doi": _clean_doi(doi), "exists": False, "error": err, "paper": None}
    return {"doi": paper.doi, "exists": True, "error": "", "paper": paper.to_dict()}
