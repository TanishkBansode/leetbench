from __future__ import annotations

from leetbench import generators
from leetbench.analysis import (
    OPCODE_NOTE,
    analyze_ast,
    fit_complexity,
    fit_opcode_scaling,
)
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
from leetbench.reporting import (
    format_compare_report,
    format_run_report,
    to_json_dict,
)
from leetbench.runner import compare_solutions, run_benchmark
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

__all__ = [
    # Version / submodules
    "generators",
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
    "format_compare_report",
    "to_json_dict",
]
