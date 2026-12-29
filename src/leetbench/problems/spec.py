from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

from leetbench.discovery import _validate_sizes_seq, _validate_strata_override
from leetbench.models import ConfigValidationError, LoadedConfig

if TYPE_CHECKING:
    from leetbench.config_api import BenchmarkConfig, Stratum


class ProblemNotFoundError(ConfigValidationError):
    """Raised when a curated problem reference cannot be resolved."""


@dataclass(frozen=True, slots=True)
class ProblemMeta:
    """Lightweight metadata for a problem without loading its module."""

    id: int
    slug: str
    title: str
    difficulty: str
    kind: str
    tags: tuple[str, ...]
    lists: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    module_path: str | None = None
    method: str = "solve"
    min_n: int = 1
    official_max_n: int | None = None
    tier: str = "curated"
    source: str = "leetbench"
    split: str | None = None
    case_count: int | None = None
    param_names: tuple[str, ...] = ()
    param_types: tuple[str, ...] = ()
    return_type: str = "Any"
    prelude: tuple[str, ...] = ()


_ORDERED_INNER_TOKENS: tuple[str, ...] = (
    "interval",
    "matrix",
    "grid",
    "permut",
    "coord",
    "k-closest",
    "pair",
    "range",
    "skyline",
    "image",
    "path",
    "segment",
    "triangle",
    "queries",
    "level-order",
    "vertical-order",
)


def _is_ordered_inner_list(
    return_type: str,
    *,
    input_type: str | None = None,
    slug: str | None = None,
) -> bool:
    """Return True when List[List[...]] represents ordered pairs/rows (e.g. intervals)."""
    _ = return_type
    ctx = " ".join(part.lower() for part in (input_type, slug) if part)
    return any(tok in ctx for tok in _ORDERED_INNER_TOKENS)


def _select_unordered_comparator(
    return_type: str,
    *,
    input_type: str | None = None,
    slug: str | None = None,
) -> Callable[..., bool]:
    from leetbench.validators import (
        compare_unordered_elements,
        compare_unordered_lists_of_lists,
    )

    norm = return_type.strip().lower().replace(" ", "")
    if norm.startswith("list[list[") and not _is_ordered_inner_list(
        norm, input_type=input_type, slug=slug
    ):
        return compare_unordered_lists_of_lists
    return compare_unordered_elements


@dataclass(frozen=True, slots=True)
class ProblemSpec:
    """Full problem specification loaded lazily on demand."""

    id: int
    slug: str
    title: str
    difficulty: str
    kind: str
    tags: tuple[str, ...]
    lists: tuple[str, ...]
    aliases: tuple[str, ...]
    method: str
    param_names: tuple[str, ...]
    param_types: tuple[str, ...]
    return_type: str
    prelude: tuple[str, ...]
    input_type: str
    n_meaning: str
    official_constraints: dict[str, Any]
    min_n: int
    official_max_n: int | None
    default_sizes: tuple[int, ...]
    strata: tuple[str, ...]
    generate: Callable[[int, random.Random, str], tuple[Any, ...]]
    validate: Callable[..., bool] | None = None
    compare_outputs: Callable[..., bool] | None = None
    recursive_prone: bool = False
    standalone_imports: tuple[str, ...] = ()
    tier: str = "curated"
    source: str = "leetbench"
    dataset_cases: tuple[dict[str, Any], ...] | None = None
    unordered: bool = False

    def to_benchmark_config(self) -> BenchmarkConfig:
        """Convert this ProblemSpec into a BenchmarkConfig."""
        from leetbench.config_api import BenchmarkConfig, Stratum

        cmp_fn = self.compare_outputs
        if cmp_fn is None and self.unordered:
            cmp_fn = _select_unordered_comparator(
                self.return_type, input_type=self.input_type, slug=self.slug
            )

        return BenchmarkConfig(
            sizes=tuple(self.default_sizes),
            strata=tuple(Stratum(name=s, generator=None) for s in self.strata),
            input_type=self.input_type,
            problem_slug=self.slug,
            official_constraints=dict(self.official_constraints),
            min_n=self.min_n,
            official_max_n=self.official_max_n,
            validate_fn=self.validate,
            compare_outputs_fn=cmp_fn,
            tier=self.tier,
            source=self.source,
            unordered=self.unordered,
            _preset_strata=frozenset(self.strata),
        )

    def with_sizes(self, sizes: Sequence[int]) -> BenchmarkConfig:
        """Return a BenchmarkConfig derived from this preset with custom sizes."""
        return self.to_benchmark_config().with_sizes(sizes)

    def with_strata(
        self,
        strata: Sequence[Stratum | str] | Mapping[str, Any],
    ) -> BenchmarkConfig:
        """Return a BenchmarkConfig derived from this preset with custom strata."""
        return self.to_benchmark_config().with_strata(strata)

    def to_loaded_config(
        self,
        *,
        sizes: Sequence[int] | None = None,
        strata: Sequence[str] | None = None,
        unordered: bool = False,
    ) -> LoadedConfig:
        """Build an executable LoadedConfig directly from this ProblemSpec."""
        if sizes is not None:
            final_sizes = _validate_sizes_seq(
                sizes,
                min_n=self.min_n,
                label=f"sizes ({self.slug!r})",
            )
        else:
            final_sizes = list(self.default_sizes)

        if strata is not None:
            final_strata = _validate_strata_override(
                strata,
                declared_strata=self.strata,
                generate_arity=3,
                source_desc=f"preset:{self.slug}",
            )
        else:
            final_strata = list(self.strata)

        eff_unordered = bool(self.unordered or unordered)
        cmp_fn = self.compare_outputs
        if cmp_fn is None and eff_unordered:
            cmp_fn = _select_unordered_comparator(
                self.return_type, input_type=self.input_type, slug=self.slug
            )

        cfg_ref: dict[str, Any] = {
            "kind": "preset",
            "problem": self.slug,
            "sizes": list(final_sizes),
            "strata": list(final_strata),
        }
        if eff_unordered:
            cfg_ref["unordered"] = True

        return LoadedConfig(
            file_path=f"<preset:{self.slug}>",
            sizes=final_sizes,
            strata=final_strata,
            generate_arity=3,
            has_validate=self.validate is not None,
            has_compare_outputs=cmp_fn is not None,
            input_type=self.input_type,
            generate_fn=self.generate,
            validate_fn=self.validate,
            compare_outputs_fn=cmp_fn,
            sizes_explicit=True,
            config_ref=cfg_ref,
            problem_id=self.id,
            problem_slug=self.slug,
            official_constraints=dict(self.official_constraints),
            min_n=self.min_n,
            official_max_n=self.official_max_n,
            dataset_cases=self.dataset_cases,
            unordered=eff_unordered,
            tier=self.tier,
            source=self.source,
            param_types=tuple(self.param_types),
            return_type=self.return_type,
        )
