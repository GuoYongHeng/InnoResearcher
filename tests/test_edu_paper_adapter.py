"""Offline unit tests for EduPaperAdapter, inline full-text persistence, citations, and isolation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from innoresearcher.config import (
    AdapterRoutingConfig,
    EduPaperConfig,
    InnoResearcherConfig,
    RetrievalConfig,
)
from innoresearcher.core.metrics import compute_report_metrics
from innoresearcher.core.sources.citation_index import source_id_for_url
from innoresearcher.core.sources.registry import SourceRegistryStore
from innoresearcher.core.writing.citations import CitationResolver
from innoresearcher.plugins.retrieval.adapters.edu_paper import (
    EduPaperAdapter,
    register_edu_paper_adapter,
)
from innoresearcher.plugins.retrieval.bootstrap import build_registry_from_config
from innoresearcher.plugins.retrieval.fetcher import WebFetcher
from innoresearcher.plugins.retrieval.manager import RetrievalManager, item_to_identity_payload
from innoresearcher.plugins.retrieval.models import RetrievalCapabilities, RetrievalRequest
from innoresearcher.plugins.retrieval.registry import AdapterRegistry
from innoresearcher.plugins.retrieval.toolkit import ResearchToolkit
from innoresearcher.research.context_budget import source_domain_label

CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"

_SAMPLE_PAPER_WITH_DOI: dict[str, Any] = {
    "id": "7108959362",
    "title": "教育数字化转型的核心技术引擎:可信教育人工智能",
    "authors": ["江波", "丁莹雯", "魏雨昂"],
    "organizations": ["华东师范大学"],
    "journal": "华东师范大学学报（教育科学版）",
    "year": 2023,
    "published_date": "2023-03-01",
    "volume": "41",
    "issue": "3",
    "pages": "52-61",
    "doi": "10.16382/j.cnki.1000-5560.2023.03.006",
    "doi_url": "https://doi.org/10.16382/j.cnki.1000-5560.2023.03.006",
    "issn": "1000-5560",
    "keywords": ["教育数字化", "可信教育人工智能"],
    "abstract": "随着教育数字化转型推进，可信教育人工智能成为核心技术引擎。",
    "score": 210.5,
    "content": "可信教育人工智能在公平性、透明度与可解释性方面提出了关键指标。",
    "raw_content": (
        "# 教育数字化转型的核心技术引擎:可信教育人工智能\n\n"
        "<!-- source_pdf: 86932X/2023/003/7108959362.pdf; reconstruction: pdftotext -->\n\n"
        "## 第 1 页\n\n"
        + ("可信教育人工智能需要覆盖隐私保护、算法可解释性与教学适切性。" * 25)
    ),
    "paper_url": "https://search.innospark.cn/v1/papers/7108959362",
    "pdf_url": "https://search.innospark.cn/v1/papers/7108959362/pdf",
    "markdown_url": "https://search.innospark.cn/v1/papers/7108959362/markdown",
    "citation_text": {
        "gbt7714": (
            "江波, 丁莹雯, 魏雨昂. 教育数字化转型的核心技术引擎:可信教育人工智能[J/OL]. "
            "华东师范大学学报（教育科学版）, 2023, 41(3): 52-61. "
            "DOI:10.16382/j.cnki.1000-5560.2023.03.006.\n"
        ),
        "bibtex": "@article{edu7108959362, title={教育数字化转型的核心技术引擎:可信教育人工智能}}",
    },
}

_SAMPLE_PAPER_NO_DOI: dict[str, Any] = {
    "id": "7111682363",
    "title": "人工智能引领高等教育数字化创新发展",
    "authors": ["王繁", "刘永强", "周天华"],
    "organizations": ["教育部高等教育司"],
    "journal": "中国高等教育",
    "year": 2024,
    "published_date": "2024-02-01",
    "volume": None,
    "issue": "3",
    "pages": "9-12",
    "doi": None,
    "doi_url": None,
    "issn": "1002-4417",
    "keywords": ["人工智能", "教育数字化"],
    "abstract": "数字技术正在重塑高等教育新生态。",
    "score": 180.2,
    "content": "人工智能驱动未来大学和教育变革。",
    "raw_content": (
        "# 人工智能引领高等教育数字化创新发展\n\n"
        + ("高等教育数字化战略行动正在走向集成化、智能化与国际化。" * 20)
    ),
    "paper_url": "https://search.innospark.cn/v1/papers/7111682363",
    "pdf_url": "https://search.innospark.cn/v1/papers/7111682363/pdf",
    "markdown_url": "https://search.innospark.cn/v1/papers/7111682363/markdown",
    "citation_text": None,
}


def _mock_client(handler: Any) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_edu_paper_adapter_request_payload_url_priority_and_cleanup() -> None:
    captured: dict[str, Any] = {}

    def _handler(req: httpx.Request) -> httpx.Response:
        captured["method"] = req.method
        captured["url"] = str(req.url)
        captured["auth"] = req.headers.get("authorization")
        captured["body"] = json.loads(req.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "request_id": "req-1",
                "backend": "elasticsearch-hybrid",
                "elapsed_ms": 620,
                "results": [_SAMPLE_PAPER_WITH_DOI, _SAMPLE_PAPER_NO_DOI],
            },
        )

    adapter = EduPaperAdapter(
        api_key="dummy_edu_unit_token_999",
        client=_mock_client(_handler),
    )
    req = RetrievalRequest(
        query="人工智能 教育数字化",
        limit=5,
        metadata={"year_min": 2022, "journal": "中国高等教育"},
    )
    result = adapter.retrieve(req)

    assert result.success is True
    assert captured["method"] == "POST"
    assert captured["url"] == "https://search.innospark.cn/v1/search"
    assert captured["auth"] == "Bearer dummy_edu_unit_token_999"
    assert captured["body"]["type"] == "keyword"
    assert captured["body"]["include_raw_content"] is True
    assert captured["body"]["include_bib"] is True
    assert captured["body"]["filters"] == {"year_min": 2022, "journal": "中国高等教育"}

    assert len(result.items) == 2
    first, second = result.items
    # Paper 1 prefers public DOI URL and strips internal source_pdf comment.
    assert first.url == "https://doi.org/10.16382/j.cnki.1000-5560.2023.03.006"
    assert "source_pdf:" not in first.metadata["full_text"]
    assert "华东师范大学学报" in first.metadata["citation"]
    assert "pdf_url" not in first.metadata
    assert "markdown_url" not in first.metadata
    assert 0.2 <= (first.score or 0.0) <= 1.0

    # Paper 2 falls back to paper_url and constructs a clean fallback GB/T 7714 citation.
    assert second.url == "https://search.innospark.cn/v1/papers/7111682363"
    assert (
        "王繁, 刘永强, 周天华. 人工智能引领高等教育数字化创新发展[J]. 中国高等教育, 2024(3): 9-12."
        == second.metadata["citation"]
    )
    assert (first.score or 0.0) > (second.score or 0.0)


@pytest.mark.parametrize("status_code", [401, 403, 429, 500])
def test_edu_paper_adapter_fail_open_and_secret_redaction(status_code: int) -> None:
    secret = "dummy_super_secret_token_xyz"

    def _handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json={"detail": f"failed for {secret}"})

    adapter = EduPaperAdapter(
        api_key=secret,
        client=_mock_client(_handler),
        max_retries=0,
    )
    res = adapter.retrieve(RetrievalRequest(query="教育数字化", limit=2))
    assert res.success is False
    assert res.items == []
    assert res.errors
    assert secret not in " ".join(res.errors)


def test_edu_paper_adapter_timeout_fail_open() -> None:
    def _handler(_req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("simulated timeout")

    adapter = EduPaperAdapter(api_key="dummy_timeout_key", client=_mock_client(_handler), max_retries=0)
    res = adapter.retrieve(RetrievalRequest(query="教育数字化", limit=2))
    assert res.success is False
    assert res.retry_action == "retry_same_input"


async def test_toolkit_inline_full_text_persistence_and_replay_cache(tmp_path: Path) -> None:
    call_count = 0

    def _handler(_req: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(
            200,
            json={
                "request_id": "req-inline",
                "backend": "elasticsearch-hybrid",
                "elapsed_ms": 500,
                "results": [_SAMPLE_PAPER_WITH_DOI, _SAMPLE_PAPER_NO_DOI],
            },
        )

    def _make_registry() -> AdapterRegistry:
        reg = AdapterRegistry()
        reg.register(
            RetrievalCapabilities(
                adapter_id="edu_paper",
                purpose="Chinese education journal DB",
                boundary="Education papers only",
                cost_tier="free",
            ),
            lambda: EduPaperAdapter(api_key="dummy_test_key", client=_mock_client(_handler)),
        )
        return reg

    cache_file = tmp_path / "edu_replay.sqlite"
    mgr_rw = RetrievalManager(
        RetrievalConfig(cache_mode="read_write", cache_path=str(cache_file)),
        registry=_make_registry(),
    )
    store1 = SourceRegistryStore(tmp_path / "run1")
    toolkit1 = ResearchToolkit(
        retrieval_manager=mgr_rw,
        fetcher=WebFetcher(strategy="none"),
        registry_store=store1,
        raw_dir=tmp_path / "run1" / "sources" / "raw",
    )

    sources = await toolkit1.search("人工智能 教育数字化", adapters=["edu_paper"], limit=2)
    assert call_count == 1
    assert len(sources) == 2
    for src in sources:
        assert src.has_full_text is True
        assert src.fetch_status == "full_text"
        assert src.fetch_method == "edu_paper:inline"
        text, kind = toolkit1.read_source_text(src.source_id)
        assert kind == "full_text"
        assert len(text) >= 400
        # Calling fetch() returns disk-cached text without hitting WebFetcher.
        doc = await toolkit1.fetch(src.source_id)
        assert doc.status == "cached"
        assert doc.cached is True

    # Replay-only second run re-hydrates inline full text straight from SQLite ReplayCache.
    mgr_ro = RetrievalManager(
        RetrievalConfig(cache_mode="replay_only", cache_path=str(cache_file)),
        registry=_make_registry(),
    )
    store2 = SourceRegistryStore(tmp_path / "run2")
    toolkit2 = ResearchToolkit(
        retrieval_manager=mgr_ro,
        fetcher=WebFetcher(strategy="none"),
        registry_store=store2,
        raw_dir=tmp_path / "run2" / "sources" / "raw",
    )
    replayed = await toolkit2.search("人工智能 教育数字化", adapters=["edu_paper"], limit=2)
    assert call_count == 1
    assert len(replayed) == 2
    assert all(s.has_full_text and s.fetch_status == "full_text" for s in replayed)
    assert (tmp_path / "run2" / "sources" / "raw" / f"{replayed[0].source_id}.md").is_file()


def test_edu_paper_gbt7714_citation_resolution_and_web_compatibility(tmp_path: Path) -> None:
    def _handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"results": [_SAMPLE_PAPER_WITH_DOI, _SAMPLE_PAPER_NO_DOI]},
        )

    adapter = EduPaperAdapter(api_key="dummy_cite_key", client=_mock_client(_handler))
    res = adapter.retrieve(RetrievalRequest(query="教育数字化", limit=2))
    payloads = [item_to_identity_payload(item, adapter_id="edu_paper") for item in res.items]

    store = SourceRegistryStore(tmp_path)
    store.register(payloads)
    store.save_atomic()

    # Reload from disk to verify lossless persistence of identifiers['citation'].
    reloaded = SourceRegistryStore(tmp_path)
    cit_reg = reloaded.to_citation_registry()
    sid_doi = source_id_for_url("https://doi.org/10.16382/j.cnki.1000-5560.2023.03.006")
    sid_no_doi = source_id_for_url("https://search.innospark.cn/v1/papers/7111682363")
    web_url = "https://example.org/education-policy"
    sid_web = source_id_for_url(web_url)
    cit_reg[sid_web] = {
        "url": web_url,
        "title": "Policy Overview",
        "source_family_id": f"url:{web_url}",
        "adapter_id": "exa",
    }

    draft = (
        "## 教育数字化进展\n\n"
        f"可信教育人工智能是核心技术引擎 [S:{sid_doi}]，"
        f"同时高等教育数字化正走向智能化 [S:{sid_no_doi}]，政策文件亦有明确指引 [S:{sid_web}]。"
    )
    resolved = CitationResolver(report_language="zh").resolve(draft, cit_reg)

    assert resolved.bibliography.startswith("## 参考文献")
    assert "search.innospark.cn" not in resolved.bibliography
    assert (
        "[1] 江波, 丁莹雯, 魏雨昂. 教育数字化转型的核心技术引擎:可信教育人工智能[J/OL]. "
        "华东师范大学学报（教育科学版）, 2023, 41(3): 52-61. "
        "DOI:10.16382/j.cnki.1000-5560.2023.03.006."
    ) in resolved.bibliography
    assert "— https://doi.org/" not in resolved.bibliography
    assert (
        "[2] 王繁, 刘永强, 周天华. 人工智能引领高等教育数字化创新发展[J]. 中国高等教育, 2024(3): 9-12."
    ) in resolved.bibliography
    assert "[3] Policy Overview — https://example.org/education-policy" in resolved.bibliography

    # Assembled report with URL-omitted edu_paper citations still scores 1.0 precision in metrics.
    assembled = f"{resolved.body}\n\n{resolved.bibliography}\n"
    metrics = compute_report_metrics(assembled, cit_reg, report_language="zh")
    assert metrics.citation_precision_structural == 1.0
    assert metrics.effective_unique_sources == 3
    assert metrics.unknown_source_ids_count == 0

    # Domain provenance tag hides private KB host when omit_url is set.
    assert (
        source_domain_label(
            "https://search.innospark.cn/v1/papers/7111682363",
            "edu_paper",
            omit_url=bool(cit_reg[sid_no_doi].get("omit_url")),
        )
        == "edu_paper"
    )


def test_adapter_isolation_disabled_adapters_and_default_profile(tmp_path: Path) -> None:
    # Rollout-safe: explicit empty env never leaks ambient os.environ keys.
    reg_empty = build_registry_from_config(RetrievalConfig(), env={})
    assert reg_empty.contains("edu_paper") is True
    empty_avail = reg_empty.availability("edu_paper")
    assert empty_avail.available is False
    assert "EDU_PAPER_API_KEY" in empty_avail.reason
    assert "search-site.innospark.cn" in empty_avail.reason
    assert "iAIE" in empty_avail.reason

    # Enabled automatically when key is present in env.
    reg_enabled = build_registry_from_config(
        RetrievalConfig(), env={"EDU_PAPER_API_KEY": "dummy_live_like_key"}
    )
    assert reg_enabled.availability("edu_paper").available is True

    mgr_enabled = RetrievalManager(
        RetrievalConfig(cache_mode="off"),
        registry=reg_enabled,
    )
    tk_enabled = ResearchToolkit(
        retrieval_manager=mgr_enabled,
        fetcher=WebFetcher(strategy="none"),
        registry_store=SourceRegistryStore(tmp_path / "en"),
        raw_dir=tmp_path / "en" / "raw",
    )
    catalog = tk_enabled.format_adapter_catalog()
    assert "`edu_paper`" in catalog
    assert "2-6 concise Chinese keywords" in catalog
    assert tk_enabled.resolve_adapters(["edu_paper"]) == ["edu_paper"]

    # Disabled via retrieval.adapters.disabled_adapters even when key exists.
    cfg_disabled = RetrievalConfig(
        adapters=AdapterRoutingConfig(
            disabled_adapters=["edu_paper"],
            edu_paper=EduPaperConfig(api_key_env="EDU_PAPER_API_KEY"),
        )
    )
    reg_disabled = build_registry_from_config(
        cfg_disabled, env={"EDU_PAPER_API_KEY": "dummy_live_like_key"}
    )
    avail = reg_disabled.availability("edu_paper")
    assert avail.available is False
    assert "disabled" in avail.reason

    mgr_disabled = RetrievalManager(cfg_disabled, registry=reg_disabled)
    tk_disabled = ResearchToolkit(
        retrieval_manager=mgr_disabled,
        fetcher=WebFetcher(strategy="none"),
        registry_store=SourceRegistryStore(tmp_path / "dis"),
        raw_dir=tmp_path / "dis" / "raw",
    )
    assert "`edu_paper`" not in tk_disabled.format_adapter_catalog()
    assert tk_disabled.resolve_adapters(["edu_paper"]) != ["edu_paper"]

    # Verify default YAML profile: fails open without key, auto-enables once EDU_PAPER_API_KEY is set.
    default_cfg = InnoResearcherConfig.from_yaml(CONFIGS_DIR / "default.yaml")
    default_reg_nokey = build_registry_from_config(default_cfg.retrieval, env={})
    assert default_reg_nokey.availability("edu_paper").available is False
    default_reg_key = build_registry_from_config(
        default_cfg.retrieval, env={"EDU_PAPER_API_KEY": "dummy_key"}
    )
    assert default_reg_key.availability("edu_paper").available is True

    # Direct registrar check preserves explicit settings isolation.
    standalone = AdapterRegistry()
    register_edu_paper_adapter(standalone, settings={"_env": {}, "edu_paper_api_key": ""})
    assert standalone.availability("edu_paper").available is False
