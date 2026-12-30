from __future__ import annotations

from typing import TYPE_CHECKING, Any

from leetbench import generators, validators
from leetbench.analysis import (
    OPCODE_NOTE,
    analyze_ast,
    fit_complexity,
    fit_opcode_scaling,
)
from leetbench.config_api import BenchmarkConfig, Stratum
from leetbench.discovery import (
    DEFAULT_ADAPTIVE_SIZES,
    discover_config,
    load_config,
    load_solution,
    validate_generator_compatibility,
)
from leetbench.models import (
    BenchmarkRuntimeError,
    BenchmarkTimeoutError,
    CompareResult,
    ComparisonEntry,
    ConfigSummary,
    ConfigValidationError,
    DiagnosticWarning,
    DifferentialCheckResult,
    DifferentialMismatch,
    DifferentialMismatchError,
    LeetBenchError,
    LoadedConfig,
    LoadedSolution,
    MemoryStats,
    ModelFit,
    OpcodeStats,
    ProfileHotspot,
    ProfileResult,
    RunResult,
    ScalingResult,
    SizeMeasurement,
    SolutionDiscoveryError,
    SolutionInfo,
    TimingStats,
)
from leetbench.problems import (
    ProblemMeta,
    ProblemNotFoundError,
    ProblemSpec,
    get_problem,
    list_problems,
    parse_leetcode_url,
    resolve_problem_ref,
)
from leetbench.reporting import (
    format_compare_compact,
    format_compare_report,
    format_run_compact,
    format_run_report,
    to_json_dict,
)
from leetbench.structures import (
    GraphNode,
    ListNode,
    TreeNode,
    clone_value,
    linked_list_has_cycle,
    linked_list_to_list,
    list_to_linked_list,
    list_to_tree,
    safe_repr,
    tree_to_list,
    values_equal,
)
from leetbench.templates import (
    TemplateMeta,
    TemplateNotFoundError,
    get_template,
    get_template_meta,
    list_templates,
)

if TYPE_CHECKING:
    from leetbench.datasets.cache import is_split_cached, sync_dataset_cache
    from leetbench.runner import compare_solutions, run_benchmark

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "is_split_cached": ("leetbench.datasets.cache", "is_split_cached"),
    "sync_dataset_cache": ("leetbench.datasets.cache", "sync_dataset_cache"),
    "run_benchmark": ("leetbench.runner", "run_benchmark"),
    "compare_solutions": ("leetbench.runner", "compare_solutions"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        mod_name, attr_name = target
        import importlib

        mod = importlib.import_module(mod_name)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)

__all__ = [
    # Version / submodules
    "generators",
    "validators",
    # Custom config & strata API
    "Stratum",
    "BenchmarkConfig",
    # Curated & dataset problem presets
    "ProblemMeta",
    "ProblemSpec",
    "ProblemNotFoundError",
    "get_problem",
    "list_problems",
    "resolve_problem_ref",
    "parse_leetcode_url",
    "is_split_cached",
    "sync_dataset_cache",
    # Tier-3 templates
    "TemplateMeta",
    "TemplateNotFoundError",
    "get_template",
    "get_template_meta",
    "list_templates",
    # Exceptions
    "LeetBenchError",
    "ConfigValidationError",
    "SolutionDiscoveryError",
    "DifferentialMismatchError",
    "BenchmarkTimeoutError",
    "BenchmarkRuntimeError",
    # Models
    "SolutionInfo",
    "LoadedSolution",
    "LoadedConfig",
    "ConfigSummary",
    "TimingStats",
    "MemoryStats",
    "OpcodeStats",
    "SizeMeasurement",
    "ModelFit",
    "ScalingResult",
    "DiagnosticWarning",
    "ProfileHotspot",
    "ProfileResult",
    "DifferentialMismatch",
    "DifferentialCheckResult",
    "ComparisonEntry",
    "RunResult",
    "CompareResult",
    # Structures & Helpers
    "ListNode",
    "TreeNode",
    "GraphNode",
    "list_to_linked_list",
    "linked_list_has_cycle",
    "linked_list_to_list",
    "list_to_tree",
    "tree_to_list",
    "clone_value",
    "values_equal",
    "safe_repr",
    # Discovery
    "DEFAULT_ADAPTIVE_SIZES",
    "discover_config",
    "load_solution",
    "load_config",
    "validate_generator_compatibility",
    # Analysis
    "OPCODE_NOTE",
    "fit_complexity",
    "fit_opcode_scaling",
    "analyze_ast",
    # Runner
    "run_benchmark",
    "compare_solutions",
    # Reporting
    "format_run_report",
    "format_run_compact",
    "format_compare_report",
    "format_compare_compact",
    "to_json_dict",
]
