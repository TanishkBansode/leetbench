from __future__ import annotations

import gzip
import importlib.resources
import json
from typing import TYPE_CHECKING, Any

from leetbench.datasets.spec import (
    SUPPORTED_PARAM_TYPES,
    DatasetGenerator,
    infer_schema_from_cases,
    is_in_place_none_return,
    load_dataset_runtime,
    load_or_infer_schema,
    materialize_case_args,
    materialize_value,
    normalize_type_annotation,
    parse_test_cases,
    validate_dataset_cases,
    validate_supported_param_types,
)

if TYPE_CHECKING:
    from leetbench.datasets.cache import (
        DATASET_LICENSE,
        DATASET_REPO,
        VALID_SPLITS,
        ensure_split_cached,
        get_cache_db_path,
        get_cache_dir,
        get_cached_problem,
        is_split_cached,
        save_inferred_schema,
        sync_dataset_cache,
    )

_CACHE_EXPORTS: frozenset[str] = frozenset(
    {
        "DATASET_LICENSE",
        "DATASET_REPO",
        "VALID_SPLITS",
        "ensure_split_cached",
        "get_cache_db_path",
        "get_cache_dir",
        "get_cached_problem",
        "is_split_cached",
        "save_inferred_schema",
        "sync_dataset_cache",
    }
)


def __getattr__(name: str) -> Any:
    if name in _CACHE_EXPORTS:
        from leetbench.datasets import cache

        val = getattr(cache, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)

_CATALOG_CACHE: tuple[dict[str, Any], ...] | None = None


def load_dataset_catalog() -> tuple[dict[str, Any], ...]:
    """Lazily load bundled offline Tier-2 metadata from _dataset_catalog.json.gz."""
    global _CATALOG_CACHE
    if _CATALOG_CACHE is not None:
        return _CATALOG_CACHE
    resource = importlib.resources.files("leetbench.datasets").joinpath(
        "_dataset_catalog.json.gz"
    )
    raw_bytes = resource.read_bytes()
    payload = json.loads(gzip.decompress(raw_bytes).decode("utf-8"))
    problems = payload.get("problems", [])
    _CATALOG_CACHE = tuple(problems)
    return _CATALOG_CACHE


__all__ = [
    "DATASET_LICENSE",
    "DATASET_REPO",
    "SUPPORTED_PARAM_TYPES",
    "VALID_SPLITS",
    "DatasetGenerator",
    "ensure_split_cached",
    "get_cache_db_path",
    "get_cache_dir",
    "get_cached_problem",
    "infer_schema_from_cases",
    "is_in_place_none_return",
    "is_split_cached",
    "load_dataset_catalog",
    "load_dataset_runtime",
    "load_or_infer_schema",
    "materialize_case_args",
    "materialize_value",
    "normalize_type_annotation",
    "parse_test_cases",
    "save_inferred_schema",
    "sync_dataset_cache",
    "validate_dataset_cases",
    "validate_supported_param_types",
]
