"""Explicitly construct an ``AdapterRegistry`` from ``RetrievalConfig``."""

from __future__ import annotations

from typing import Any

from innoresearcher.config import RetrievalConfig, resolve_secret_env
from innoresearcher.plugins.retrieval.adapters.registry_setup import register_default_adapters
from innoresearcher.plugins.retrieval.exa_client import resolve_exa_api_key
from innoresearcher.plugins.retrieval.registry import AdapterRegistry

_ENV_SETTING_FIELDS: tuple[tuple[str, str], ...] = (
    ("semantic_scholar_api_key", "semantic_scholar_api_key_env"),
    ("github_api_key", "github_api_key_env"),
    ("nasa_ads_api_key", "nasa_ads_api_key_env"),
    ("fred_api_key", "fred_api_key_env"),
    ("nasdaq_data_link_api_key", "nasdaq_data_link_api_key_env"),
    ("tiingo_api_key", "tiingo_api_key_env"),
    ("eodhd_api_key", "eodhd_api_key_env"),
    ("twelve_data_api_key", "twelve_data_api_key_env"),
    ("alpha_vantage_api_key", "alpha_vantage_api_key_env"),
    ("finance_proxy", "finance_proxy_env"),
)


def settings_from_config(
    config: RetrievalConfig,
    *,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Resolve adapter settings from explicit ``RetrievalConfig`` and optional ``env``."""
    settings: dict[str, Any] = {
        setting_key: config.secret(field_name, env)
        for setting_key, field_name in _ENV_SETTING_FIELDS
    }
    settings["exa_api_key"] = resolve_exa_api_key(config, env)
    edu_cfg = config.adapters.edu_paper
    settings["edu_paper_api_key"] = resolve_secret_env(edu_cfg.api_key_env, env)
    settings["edu_paper_config"] = edu_cfg
    settings["_retrieval_config"] = config
    if env is not None:
        settings["_env"] = dict(env)
    return settings


def build_registry_from_config(
    config: RetrievalConfig | None = None,
    *,
    env: dict[str, str] | None = None,
) -> AdapterRegistry:
    """Return a fresh registry wired with all default adapters (no process singletons)."""
    effective = config or RetrievalConfig()
    registry = AdapterRegistry(disabled_adapters=effective.adapters.disabled_adapters)
    register_default_adapters(registry, settings=settings_from_config(effective, env=env))
    return registry


__all__ = ["build_registry_from_config", "settings_from_config"]
