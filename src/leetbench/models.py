from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


class LeetBenchError(Exception):
    """Base exception for all LeetBench errors."""


class ConfigValidationError(LeetBenchError):
    """Raised when a benchmark configuration file or generator output is invalid."""


class SolutionDiscoveryError(LeetBenchError):
    """Raised when loading or binding a user Solution class/method fails."""


class DifferentialMismatchError(LeetBenchError):
    """Raised when differential testing or output validation fails."""


class BenchmarkTimeoutError(LeetBenchError):
    """Raised when a benchmark worker exceeds its configured timeout."""

    def __init__(
        self,
        message: str = "",
        *,
        solution_label: str = "",
        size: int = 0,
        stratum: str = "",
        timeout_s: float = 0.0,
    ) -> None:
        if not message:
            label = solution_label or "solution"
            message = (
                f"Benchmark timed out after {timeout_s:.3g}s for {label} "
                f"(size={size}, stratum={stratum!r})"
            )
        super().__init__(message)
        self.solution_label = solution_label
        self.size = size
        self.stratum = stratum
        self.timeout_s = timeout_s


class BenchmarkRuntimeError(LeetBenchError):
    """Raised when user solution or configuration code raises at runtime."""

    def __init__(
        self,
        message: str = "",
        *,
        solution_label: str = "",
        size: int = 0,
        stratum: str = "",
        traceback_text: str = "",
    ) -> None:
        if not message:
            label = solution_label or "solution"
            message = (
                f"Runtime error in {label} "
                f"(size={size}, stratum={stratum!r})"
            )
            if traceback_text:
                message = f"{message}\n{traceback_text}"
        super().__init__(message)
        self.solution_label = solution_label
        self.size = size
        self.stratum = stratum
        self.traceback_text = traceback_text


@dataclass(slots=True)
class SolutionInfo:
    file_path: str
    class_name: str
    method_name: str
    param_names: list[str]
    min_args: int
    max_args: int | None
    has_varargs: bool
    annotations: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class LoadedSolution:
    info: SolutionInfo
    solution_cls: type
    module: Any


@dataclass(slots=True)
class LoadedConfig:
    file_path: str
    sizes: list[int]
    strata: list[str]
    generate_arity: int
    has_validate: bool
    has_compare_outputs: bool
    input_type: str | None
    generate_fn: Callable[..., tuple[Any, ...]]
    validate_fn: Callable[..., bool] | None = None
    compare_outputs_fn: Callable[..., bool] | None = None
    sizes_explicit: bool = True
    config_ref: dict[str, Any] | None = None
    problem_id: int | None = None
    problem_slug: str | None = None
    official_constraints: dict[str, Any] | None = None
    min_n: int = 1
    official_max_n: int | None = None
    dataset_cases: tuple[dict[str, Any], ...] | None = None
    unordered: bool = False
    tier: str | None = None
    source: str | None = None
    param_types: tuple[str, ...] = ()
    return_type: str | None = None


@dataclass(slots=True)
class ConfigSummary:
    file_path: str
    sizes: list[int]
    strata: list[str]
    samples: int
    warmup: int
    seed: int
    timeout_s: float
    has_validate: bool
    has_compare_outputs: bool
    input_type: str | None
    sizes_explicit: bool = True
    config_ref: dict[str, Any] | None = None
    problem_id: int | None = None
    problem_slug: str | None = None
    official_constraints: dict[str, Any] | None = None
    tier: str | None = None
    source: str | None = None


@dataclass(slots=True)
class TimingStats:
    samples: int
    median_ns: float
    iqr_ns: float
    q25_ns: float
    q75_ns: float
    min_ns: float
    max_ns: float
    p95_ns: float
    raw_ns: list[float]
    inner_reps: int = 1


@dataclass(slots=True)
class MemoryStats:
    measured: bool
    current_bytes: int
    peak_bytes: int
    note: str


@dataclass(slots=True)
class OpcodeStats:
    measured: bool
    opcodes: int | None
    run1_opcodes: int | None = None
    run2_opcodes: int | None = None
    agreed: bool = False
    note: str = ""


@dataclass(slots=True)
class SizeMeasurement:
    size: int
    stratum: str
    timing: TimingStats
    memory: MemoryStats
    opcodes: OpcodeStats | None = None


@dataclass(slots=True)
class ModelFit:
    complexity: str
    r2: float | None
    nrmse: float
    bic: float
    a_coeff: float
    b_coeff: float
    valid: bool


@dataclass(slots=True)
class ScalingResult:
    stratum: str
    classification: str
    is_inconclusive: bool
    reason: str
    sizes_used: list[int]
    medians_ns: list[float]
    best_fit: ModelFit | None
    runner_up: ModelFit | None
    candidates: list[ModelFit]
    disclaimer: str
    bootstrap_support: float | None = None
    bootstrap_distribution: dict[str, float] | None = None


@dataclass(slots=True)
class DiagnosticWarning:
    code: str
    severity: str
    line: int
    col: int
    symbol: str
    message: str
    explanation: str


@dataclass(slots=True)
class ProfileHotspot:
    function: str
    filename: str
    line: int
    ncalls: str
    tottime_s: float
    cumtime_s: float


@dataclass(slots=True)
class ProfileResult:
    enabled: bool
    size: int | None
    stratum: str | None
    total_time_s: float
    hotspots: list[ProfileHotspot]
    error: str | None = None


@dataclass(slots=True)
class DifferentialMismatch:
    size: int
    stratum: str
    case_index: int
    seed: int
    inputs_repr: str
    output_a_repr: str
    output_b_repr: str
    reason: str


@dataclass(slots=True)
class DifferentialCheckResult:
    passed: bool
    cases_checked: int
    used_custom_comparator: bool
    used_validator: bool
    mismatch: DifferentialMismatch | None = None


@dataclass(slots=True)
class ComparisonEntry:
    size: int
    stratum: str
    stats_a: TimingStats
    stats_b: TimingStats
    memory_a: MemoryStats
    memory_b: MemoryStats
    speedup_a_over_b: float
    faster: str
    statistically_meaningful: bool
    note: str
    ratio_a_over_b: float | None = None
    ci_low_a_over_b: float | None = None
    ci_high_a_over_b: float | None = None
    noise_floor: float | None = None
    opcodes_a: OpcodeStats | None = None
    opcodes_b: OpcodeStats | None = None


@dataclass(slots=True)
class RunResult:
    solution: SolutionInfo
    config: ConfigSummary
    validation_passed: bool | None
    cases_validated: int
    measurements: list[SizeMeasurement]
    scaling: list[ScalingResult]
    diagnostics: list[DiagnosticWarning]
    diagnostics_note: str
    profile: ProfileResult
    conclusions: list[str]
    opcode_scaling: list[ScalingResult] = field(default_factory=list)
    opcode_note: str = ""


@dataclass(slots=True)
class CompareResult:
    solution_a: SolutionInfo
    solution_b: SolutionInfo
    config: ConfigSummary
    differential: DifferentialCheckResult
    comparisons: list[ComparisonEntry]
    scaling_a: list[ScalingResult]
    scaling_b: list[ScalingResult]
    diagnostics_a: list[DiagnosticWarning]
    diagnostics_b: list[DiagnosticWarning]
    diagnostics_note: str
    profile_a: ProfileResult
    profile_b: ProfileResult
    overall_winner: str
    overall_speedup: float | None
    conclusions: list[str]
    aa_noise_floor: float | None = None
    opcode_scaling_a: list[ScalingResult] = field(default_factory=list)
    opcode_scaling_b: list[ScalingResult] = field(default_factory=list)
    opcode_note: str = ""
