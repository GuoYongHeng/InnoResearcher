"""Native Edu Paper DB (search.innospark.cn) Chinese education paper retrieval adapter."""

from __future__ import annotations

import os
import re
from typing import Any

from innoresearcher.config import EduPaperConfig
from innoresearcher.plugins.retrieval.adapters.http import HttpRetrievalAdapter
from innoresearcher.plugins.retrieval.models import (
    RetrievalCapabilities,
    RetrievalItem,
    RetrievalRequest,
    SourceType,
)
from innoresearcher.plugins.retrieval.registry import AdapterRegistry

_VALID_SEARCH_TYPES = frozenset({"keyword", "auto", "neural"})
_FILTER_KEYS = ("year_min", "year_max", "journal", "author", "doi", "subject")
_SOURCE_PDF_COMMENT_RE = re.compile(r"<!--\s*source_pdf:.*?-->", re.DOTALL)
_MULTI_BLANK_RE = re.compile(r"\n{3,}")
_DEFAULT_MAX_RAW_CHARS = 32_000
_DEFAULT_SNIPPET_CHARS = 2_000


def _clean_raw_content(raw: Any, *, max_chars: int = _DEFAULT_MAX_RAW_CHARS) -> str:
    """Strip internal PDF reconstruction comments and cap raw full-text length."""
    text = str(raw or "").strip()
    if not text:
        return ""
    text = _SOURCE_PDF_COMMENT_RE.sub("", text)
    text = _MULTI_BLANK_RE.sub("\n\n", text).strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip()


def _format_fallback_citation(row: dict[str, Any]) -> str:
    """Construct a clean GB/T 7714-style citation when the API omits ``citation_text``."""
    title = str(row.get("title") or "").strip()
    if not title:
        return ""
    authors = [str(a).strip() for a in (row.get("authors") or []) if str(a).strip()]
    journal = str(row.get("journal") or "").strip()
    year = str(row.get("year") or "").strip()
    volume = str(row.get("volume") or "").strip()
    issue = str(row.get("issue") or "").strip()
    pages = str(row.get("pages") or "").strip()

    prefix = f"{', '.join(authors[:3])}. " if authors else ""
    if len(authors) > 3:
        prefix = f"{', '.join(authors[:3])}, 等. "
    head = f"{prefix}{title}[J]."
    tail_parts: list[str] = []
    if journal:
        tail_parts.append(journal)
    if year:
        vol_issue = f"{volume}({issue})" if volume and issue else (f"({issue})" if issue else volume)
        tail_parts.append(f"{year}, {vol_issue}" if volume else f"{year}{vol_issue}")
    tail = ", ".join(tail_parts)
    if pages:
        tail = f"{tail}: {pages}" if tail else pages
    return f"{head} {tail}.".strip() if tail else head


def _build_snippet(row: dict[str, Any], *, max_chars: int = _DEFAULT_SNIPPET_CHARS) -> str:
    """Build a concise preview combining bibliographic header, abstract, and highlights."""
    parts: list[str] = []
    authors = [str(a).strip() for a in (row.get("authors") or []) if str(a).strip()]
    journal = str(row.get("journal") or "").strip()
    year = str(row.get("year") or "").strip()
    meta_bits = [bit for bit in (", ".join(authors[:4]), journal, year) if bit]
    if meta_bits:
        parts.append(" | ".join(meta_bits))

    abstract = str(row.get("abstract") or "").strip()
    if abstract:
        parts.append(f"摘要：{abstract}")

    excerpt = str(row.get("content") or "").strip()
    if not excerpt:
        highlights = row.get("highlights") or []
        excerpt = "\n".join(
            str(h.get("text") or "").strip()
            for h in highlights
            if isinstance(h, dict) and str(h.get("text") or "").strip()
        )
    if excerpt and excerpt != abstract:
        parts.append(excerpt)

    combined = "\n\n".join(parts).strip()
    return combined[:max_chars].rstrip()


def _resolve_urls(row: dict[str, Any]) -> tuple[str, str, str]:
    """Return ``(primary_url, doi, paper_url)``, preferring public DOI links over auth-gated URLs."""
    doi = str(row.get("doi") or "").strip()
    doi_url = str(row.get("doi_url") or "").strip()
    if not doi_url and doi:
        doi_url = f"https://doi.org/{doi}"
    paper_url = str(row.get("paper_url") or "").strip()
    return (doi_url or paper_url), doi, paper_url


def _extract_filters(meta: dict[str, Any]) -> dict[str, Any]:
    return {
        key: meta[key]
        for key in _FILTER_KEYS
        if key in meta and meta[key] not in (None, "")
    }


class EduPaperAdapter(HttpRetrievalAdapter):
    """Stateless REST adapter for Edu Paper DB (670k+ Chinese education journal corpus)."""

    match_terms = (
        "教育",
        "高等教育",
        "职业教育",
        "基础教育",
        "教育数字化",
        "教学",
        "课程",
        "教改",
        "师范",
        "教育学",
        "人工智能教育",
        "pedagogy",
        "education",
    )
    adapter_id = "edu_paper"
    source_type = SourceType.ACADEMIC
    content_evidence_kind = "verbatim"
    publisher = "Edu Paper DB"
    default_endpoint = "https://search.innospark.cn/v1/search"

    def __init__(
        self,
        *,
        search_type: str = "keyword",
        include_raw_content: bool = True,
        include_bib: bool = True,
        max_characters: int = 3000,
        max_raw_chars: int = _DEFAULT_MAX_RAW_CHARS,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("timeout", 30.0)
        kwargs.setdefault("max_retries", 2)
        kwargs.setdefault("retry_base_delay", 0.5)
        super().__init__(**kwargs)
        cleaned_type = str(search_type or "keyword").strip().casefold()
        self.search_type = cleaned_type if cleaned_type in _VALID_SEARCH_TYPES else "keyword"
        self.include_raw_content = bool(include_raw_content)
        self.include_bib = bool(include_bib)
        self.max_characters = max(200, min(int(max_characters), 10_000))
        self.max_raw_chars = max(2_000, int(max_raw_chars))

    def _build_payload(self, request: RetrievalRequest) -> dict[str, Any]:
        req_type = str(request.metadata.get("search_type") or self.search_type).strip().casefold()
        effective_type = req_type if req_type in _VALID_SEARCH_TYPES else self.search_type
        max_chars = int(request.metadata.get("max_characters") or self.max_characters)
        payload: dict[str, Any] = {
            "query": request.query.strip(),
            "type": effective_type,
            "profile": "standard",
            "num_results": max(1, min(int(request.limit or 8), 50)),
            "include_raw_content": self.include_raw_content,
            "include_bib": self.include_bib,
            "citation_format": "both",
            "contents": {
                "highlights": True,
                "max_characters": max(200, min(max_chars, 10_000)),
            },
        }
        filters = _extract_filters(request.metadata)
        if filters:
            payload["filters"] = filters
        return payload

    def _retrieve_items(self, request: RetrievalRequest) -> list[RetrievalItem]:
        if not self.api_key:
            raise RuntimeError(
                "Edu Paper DB API key is not configured — contact repo maintainers or iAIE, ECNU to request access"
            )
        response = self._request(
            "POST",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=self._build_payload(request),
        )
        data = response.json()
        rows = data.get("results") if isinstance(data, dict) else None
        if not isinstance(rows, list):
            return []

        items: list[RetrievalItem] = []
        for rank, row in enumerate(rows, start=1):
            if not isinstance(row, dict):
                continue
            primary_url, doi, paper_url = _resolve_urls(row)
            if not primary_url:
                continue
            paper_id = str(row.get("id") or "").strip()
            citation_obj = row.get("citation_text") if isinstance(row.get("citation_text"), dict) else {}
            citation_gbt = str(citation_obj.get("gbt7714") or "").strip() or _format_fallback_citation(row)
            citation_bib = str(citation_obj.get("bibtex") or "").strip()
            full_text = _clean_raw_content(row.get("raw_content"), max_chars=self.max_raw_chars)
            snippet = _build_snippet(row)
            published_at = str(row.get("published_date") or row.get("year") or "").strip()
            # Normalize ES BM25 rank into [0.2, 0.92] so scores stay comparable with Exa/web sources.
            norm_score = round(max(0.2, 0.92 / (1.0 + 0.12 * (rank - 1))), 4)
            items.append(
                self._item(
                    request,
                    title=str(row.get("title") or "").strip(),
                    url=primary_url,
                    content=snippet,
                    external_id=paper_id or doi or primary_url,
                    score=norm_score,
                    metadata={
                        "lngid": paper_id,
                        "doi": doi,
                        "paper_url": paper_url,
                        "authors": row.get("authors") or [],
                        "organizations": row.get("organizations") or [],
                        "journal": row.get("journal"),
                        "year": row.get("year"),
                        "published_at": published_at,
                        "volume": row.get("volume"),
                        "issue": row.get("issue"),
                        "pages": row.get("pages"),
                        "issn": row.get("issn"),
                        "keywords": row.get("keywords") or [],
                        "citation": citation_gbt,
                        "citation_bibtex": citation_bib,
                        "omit_citation_url": True,
                        "full_text": full_text,
                        "es_score": row.get("score"),
                    },
                )
            )
        return items


def register_edu_paper_adapter(
    registry: AdapterRegistry,
    *,
    settings: dict[str, Any] | None = None,
) -> AdapterRegistry:
    """Register the Edu Paper DB adapter with explicit config/env wiring (rollout-safe)."""
    values = settings or {}
    edu_cfg = values.get("edu_paper_config")
    cfg = edu_cfg if isinstance(edu_cfg, EduPaperConfig) else EduPaperConfig()
    if "_env" in values:
        api_key = str(values.get("edu_paper_api_key") or "").strip()
    else:
        api_key = str(
            values.get("edu_paper_api_key") or os.environ.get(cfg.api_key_env) or ""
        ).strip()
    endpoint = f"{cfg.base_url.rstrip('/')}/v1/search"

    registry.register(
        RetrievalCapabilities(
            adapter_id="edu_paper",
            purpose=(
                "Chinese education & pedagogy peer-reviewed journal database (670k+ Edu Paper DB) "
                "returning full-text reconstructed Markdown and GB/T 7714 citations."
            ),
            boundary=(
                "Chinese education science, higher/vocational/K-12 education, EdTech, AI-in-education, "
                "and curriculum/policy academic papers only; query with 2-6 concise Chinese keywords."
            ),
            best_for=[
                "Chinese peer-reviewed education journal papers with full text and standard citations",
                "AI in education, digital transformation of education, higher/vocational/K-12 pedagogy in China",
            ],
            not_for=[
                "non-education fields (finance, clinical medicine, physics, general software engineering)",
                "real-time news, product pricing, or general non-academic web pages",
            ],
            cost_tier="free",
            content_modes=["native", "highlights", "text"],
        ),
        lambda: EduPaperAdapter(
            api_key=api_key,
            endpoint=endpoint,
            search_type=cfg.search_type,
            include_raw_content=cfg.include_raw_content,
            include_bib=cfg.include_bib,
            max_characters=cfg.max_characters,
        ),
        availability_check=lambda: (
            bool(api_key),
            ""
            if api_key
            else (
                f"EduPaper API key ({cfg.api_key_env}) is not configured "
                "(apply at https://search-site.innospark.cn/#apply or email yhguo@mail.ecnu.edu.cn — iAIE, ECNU)"
            ),
        ),
    )
    return registry


__all__ = ["EduPaperAdapter", "register_edu_paper_adapter"]
