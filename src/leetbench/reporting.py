from __future__ import annotations

import dataclasses
import math
from typing import Any

from leetbench.models import (
    CompareResult,
    ComparisonEntry,
    DiagnosticWarning,
    MemoryStats,
    ModelFit,
    ProfileResult,
    RunResult,
    ScalingResult,
    SizeMeasurement,
    SolutionInfo,
    TimingStats,
)

_DEFAULT_MEMORY_NOTE = (
    "Measured via Python tracemalloc (traced Python heap allocations only; "
    "not total process RSS or LeetCode judge memory)."
)
_DEFAULT_SCALING_DISCLAIMER = (
    "Empirical scaling reflects observed runtimes over the tested input sizes "
    "and strata; it is not a formal mathematical proof of asymptotic complexity."
)
_DEFAULT_DIAGNOSTICS_NOTE = (
    "Static diagnostics detect common Python performance pitfalls heuristically. "
    "Zero warnings does not imply that an implementation is algorithmically optimal."
)


def _format_ns(ns: float) -> str:
    if not math.isfinite(ns):
        return str(ns)
    abs_ns = abs(ns)
    if abs_ns < 1_000.0:
        return f"{ns:.1f} ns"
    if abs_ns < 1_000_000.0:
        return f"{ns / 1_000.0:.2f} µs"
    if abs_ns < 1_000_000_000.0:
        return f"{ns / 1_000_000.0:.2f} ms"
    return f"{ns / 1_000_000_000.0:.3f} s"


def _format_bytes(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024.0:.2f} KiB ({num_bytes} B)"
    return f"{num_bytes / (1024.0 * 1024.0):.2f} MiB ({num_bytes} B)"


def _format_signature(sol: SolutionInfo) -> str:
    params = ", ".join(sol.param_names)
    ret = f" -> {sol.annotations['return']}" if "return" in sol.annotations else ""
    return f"{sol.class_name}.{sol.method_name}({params}){ret}"


def _format_memory_summary(mem: MemoryStats) -> str:
    if not mem.measured:
        return "not measured"
    return f"current={_format_bytes(mem.current_bytes)}, peak={_format_bytes(mem.peak_bytes)}"


def _format_timing_line(timing: TimingStats) -> str:
    return (
        f"median={_format_ns(timing.median_ns)}, "
        f"IQR={_format_ns(timing.iqr_ns)} "
        f"[{_format_ns(timing.q25_ns)}..{_format_ns(timing.q75_ns)}], "
        f"min={_format_ns(timing.min_ns)}, "
        f"p95={_format_ns(timing.p95_ns)}, "
        f"max={_format_ns(timing.max_ns)} "
        f"(n={timing.samples})"
    )


def _format_fit_metrics(fit: ModelFit) -> str:
    r2_str = "N/A" if fit.r2 is None else f"{fit.r2:.4f}"
    return (
        f"{fit.complexity} (R²={r2_str}, NRMSE={fit.nrmse:.4f}, "
        f"BIC={fit.bic:.2f}, a={fit.a_coeff:.3e}, b={fit.b_coeff:.3e})"
    )


def _format_scaling_section(
    lines: list[str],
    scaling_list: list[ScalingResult],
    *,
    label: str | None = None,
) -> None:
    prefix = f"[{label}] " if label else ""
    if not scaling_list:
        lines.append(f"  {prefix}No scaling data available.")
        return

    disclaimers: list[str] = []
    for sr in scaling_list:
        status = "inconclusive" if sr.is_inconclusive else sr.classification
        lines.append(f"  {prefix}Stratum '{sr.stratum}': classification = {status}")
        if sr.reason:
            lines.append(f"    Reason: {sr.reason}")
        if sr.best_fit is not None:
            lines.append(f"    Best fit: {_format_fit_metrics(sr.best_fit)}")
        if sr.runner_up is not None:
            lines.append(f"    Runner-up: {_format_fit_metrics(sr.runner_up)}")
        if sr.sizes_used and sr.medians_ns:
            pairs = ", ".join(
                f"N={sz}: {_format_ns(med)}"
                for sz, med in zip(sr.sizes_used, sr.medians_ns)
            )
            lines.append(f"    Underlying size/median points: {pairs}")
        if sr.disclaimer and sr.disclaimer not in disclaimers:
            disclaimers.append(sr.disclaimer)

    for d in (disclaimers or [_DEFAULT_SCALING_DISCLAIMER]):
        lines.append(f"  Note: {d}")


def _format_diagnostics_list(
    lines: list[str],
    warnings: list[DiagnosticWarning],
    *,
    label: str | None = None,
) -> None:
    prefix = f"[{label}] " if label else ""
    if not warnings:
        lines.append(f"  {prefix}No heuristic AST warnings detected.")
        return
    for w in warnings:
        loc = f"line {w.line}, col {w.col}"
        sym = f" ({w.symbol})" if w.symbol else ""
        lines.append(f"  {prefix}[{w.severity.upper()}] {w.code} at {loc}{sym}: {w.message}")
        if w.explanation:
            lines.append(f"    Explanation: {w.explanation}")


def _format_profile_block(
    lines: list[str],
    profile: ProfileResult,
    *,
    label: str | None = None,
) -> None:
    prefix = f"[{label}] " if label else ""
    if not profile.enabled:
        lines.append(f"  {prefix}cProfile: disabled (--no-profile).")
        return
    if profile.error:
        lines.append(
            f"  {prefix}cProfile (size={profile.size}, stratum={profile.stratum!r}): "
            f"error: {profile.error}"
        )
        return
    lines.append(
        f"  {prefix}cProfile (size={profile.size}, stratum={profile.stratum!r}, "
        f"total={profile.total_time_s:.6f} s):"
    )
    if not profile.hotspots:
        lines.append("    No hotspots recorded.")
        return
    for idx, hs in enumerate(profile.hotspots, start=1):
        lines.append(
            f"    {idx}. {hs.function} ({hs.filename}:{hs.line}) — "
            f"calls={hs.ncalls}, tottime={hs.tottime_s:.6f} s, cumtime={hs.cumtime_s:.6f} s"
        )


def format_run_report(result: RunResult) -> str:
    """Format a single-solution RunResult into a 5-section human-readable report."""
    lines: list[str] = []

    # 1. Overview
    lines.append("1. Overview")
    lines.append(f"  Solution: {_format_signature(result.solution)}")
    lines.append(f"  Solution file: {result.solution.file_path}")
    lines.append(f"  Config file: {result.config.file_path}")
    if result.config.input_type:
        lines.append(f"  Input type: {result.config.input_type}")
    lines.append(f"  Sizes: {result.config.sizes}")
    lines.append(f"  Strata: {result.config.strata}")
    lines.append(
        f"  Sampling: samples={result.config.samples}, warmup={result.config.warmup}, "
        f"seed={result.config.seed}, timeout={result.config.timeout_s:.3g}s"
    )
    if result.validation_passed is None:
        lines.append("  Validation: skipped (no validate() function in config)")
    elif result.validation_passed:
        lines.append(
            f"  Validation: PASSED ({result.cases_validated} case(s) checked against config.validate)"
        )
    else:
        lines.append(
            f"  Validation: FAILED ({result.cases_validated} case(s) checked)"
        )

    # 2. Performance measurements
    lines.append("")
    lines.append("2. Performance measurements")
    memory_notes: list[str] = []
    if not result.measurements:
        lines.append("  No measurements recorded.")
    else:
        for m in result.measurements:
            lines.append(f"  Size N={m.size}, Stratum='{m.stratum}':")
            lines.append(f"    Timing: {_format_timing_line(m.timing)}")
            lines.append(f"    Memory (tracemalloc): {_format_memory_summary(m.memory)}")
            if m.memory.note and m.memory.note not in memory_notes:
                memory_notes.append(m.memory.note)
    lines.append(
        f"  Memory note: {memory_notes[0] if memory_notes else _DEFAULT_MEMORY_NOTE}"
    )

    # 3. Scaling analysis
    lines.append("")
    lines.append("3. Scaling analysis")
    _format_scaling_section(lines, result.scaling)

    # 4. Code diagnostics
    lines.append("")
    lines.append("4. Code diagnostics")
    _format_diagnostics_list(lines, result.diagnostics)
    lines.append(
        f"  Note: {result.diagnostics_note or _DEFAULT_DIAGNOSTICS_NOTE}"
    )
    _format_profile_block(lines, result.profile)

    # 5. Conclusions
    lines.append("")
    lines.append("5. Conclusions")
    if result.conclusions:
        for c in result.conclusions:
            lines.append(f"  - {c}")
    else:
        lines.append("  - Benchmark completed.")
        for sr in result.scaling:
            if sr.is_inconclusive:
                lines.append(
                    f"  - Stratum '{sr.stratum}': empirical scaling was inconclusive ({sr.reason})."
                )
            else:
                lines.append(
                    f"  - Stratum '{sr.stratum}': observed runtime scaled closest to "
                    f"{sr.classification} over the tested sizes (not a formal proof)."
                )

    return "\n".join(lines) + "\n"


def format_compare_report(result: CompareResult) -> str:
    """Format a head-to-head CompareResult into a 5-section human-readable report."""
    lines: list[str] = []

    # 1. Overview
    lines.append("1. Overview")
    lines.append(f"  Solution A: {_format_signature(result.solution_a)}")
    lines.append(f"    File: {result.solution_a.file_path}")
    lines.append(f"  Solution B: {_format_signature(result.solution_b)}")
    lines.append(f"    File: {result.solution_b.file_path}")
    lines.append(f"  Config file: {result.config.file_path}")
    if result.config.input_type:
        lines.append(f"  Input type: {result.config.input_type}")
    lines.append(f"  Sizes: {result.config.sizes}")
    lines.append(f"  Strata: {result.config.strata}")
    lines.append(
        f"  Sampling: samples={result.config.samples}, warmup={result.config.warmup}, "
        f"seed={result.config.seed}, timeout={result.config.timeout_s:.3g}s"
    )
    diff = result.differential
    diff_status = "PASSED" if diff.passed else "FAILED"
    modes: list[str] = []
    if diff.used_validator:
        modes.append("config.validate")
    if diff.used_custom_comparator:
        modes.append("config.compare_outputs")
    if not modes:
        modes.append("structural equality (values_equal)")
    lines.append(
        f"  Differential correctness: {diff_status} "
        f"({diff.cases_checked} case(s) checked via {', '.join(modes)})"
    )
    if diff.mismatch is not None:
        mm = diff.mismatch
        lines.append(
            f"    Mismatch at N={mm.size}, stratum='{mm.stratum}', case={mm.case_index}: "
            f"{mm.reason}"
        )
    if result.overall_speedup is not None:
        lines.append(
            f"  Overall outcome: winner={result.overall_winner} "
            f"(geometric mean speedup A/B={result.overall_speedup:.2f}x)"
        )
    else:
        lines.append(f"  Overall outcome: {result.overall_winner}")

    # 2. Performance measurements
    lines.append("")
    lines.append("2. Performance measurements")
    memory_notes: list[str] = []
    if not result.comparisons:
        lines.append("  No comparison measurements recorded.")
    else:
        for entry in result.comparisons:
            lines.append(f"  Size N={entry.size}, Stratum='{entry.stratum}':")
            lines.append(f"    A timing: {_format_timing_line(entry.stats_a)}")
            lines.append(f"    B timing: {_format_timing_line(entry.stats_b)}")
            lines.append(
                f"    A memory (tracemalloc): {_format_memory_summary(entry.memory_a)}"
            )
            lines.append(
                f"    B memory (tracemalloc): {_format_memory_summary(entry.memory_b)}"
            )
            if entry.faster == "A":
                speed_desc = f"A is {entry.speedup_a_over_b:.2f}x faster than B"
            elif entry.faster == "B":
                inv = 1.0 / max(entry.speedup_a_over_b, 1e-12)
                speed_desc = f"B is {inv:.2f}x faster than A (A/B={entry.speedup_a_over_b:.2f}x)"
            else:
                speed_desc = (
                    f"inconclusive / statistically indistinguishable "
                    f"(ratio A/B={entry.speedup_a_over_b:.2f}x)"
                )
            lines.append(
                f"    Comparison: {speed_desc}; "
                f"statistically_meaningful={entry.statistically_meaningful}"
                + (f" — {entry.note}" if entry.note else "")
            )
            for mem in (entry.memory_a, entry.memory_b):
                if mem.note and mem.note not in memory_notes:
                    memory_notes.append(mem.note)
    lines.append(
        f"  Memory note: {memory_notes[0] if memory_notes else _DEFAULT_MEMORY_NOTE}"
    )

    # 3. Scaling analysis
    lines.append("")
    lines.append("3. Scaling analysis")
    _format_scaling_section(lines, result.scaling_a, label="Solution A")
    _format_scaling_section(lines, result.scaling_b, label="Solution B")

    # 4. Code diagnostics
    lines.append("")
    lines.append("4. Code diagnostics")
    _format_diagnostics_list(lines, result.diagnostics_a, label="Solution A")
    _format_diagnostics_list(lines, result.diagnostics_b, label="Solution B")
    lines.append(
        f"  Note: {result.diagnostics_note or _DEFAULT_DIAGNOSTICS_NOTE}"
    )
    _format_profile_block(lines, result.profile_a, label="Solution A")
    _format_profile_block(lines, result.profile_b, label="Solution B")

    # 5. Conclusions
    lines.append("")
    lines.append("5. Conclusions")
    if result.conclusions:
        for c in result.conclusions:
            lines.append(f"  - {c}")
    else:
        if result.overall_winner == "A" and result.overall_speedup is not None:
            lines.append(
                f"  - Solution A outperformed Solution B across statistically meaningful "
                f"cases (geometric mean speedup {result.overall_speedup:.2f}x)."
            )
        elif result.overall_winner == "B" and result.overall_speedup is not None:
            inv = 1.0 / max(result.overall_speedup, 1e-12)
            lines.append(
                f"  - Solution B outperformed Solution A across statistically meaningful "
                f"cases (geometric mean speedup {inv:.2f}x)."
            )
        elif result.overall_winner == "mixed":
            lines.append(
                "  - Neither solution won across all tested sizes and strata (mixed results)."
            )
        else:
            lines.append(
                "  - Overall timing difference between Solution A and Solution B was inconclusive."
            )

    return "\n".join(lines) + "\n"


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            f.name: _json_safe(getattr(value, f.name))
            for f in dataclasses.fields(value)
        }
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return str(value)


def to_json_dict(result: RunResult | CompareResult) -> dict[str, Any]:
    """Serialize a RunResult or CompareResult into a JSON-safe dictionary."""
    if isinstance(result, RunResult):
        report_type = "run"
    elif isinstance(result, CompareResult):
        report_type = "compare"
    else:
        raise TypeError(
            f"Expected RunResult or CompareResult, got {type(result).__name__}"
        )

    payload = _json_safe(result)
    assert isinstance(payload, dict)
    return {
        "schema_version": "1.0",
        "report_type": report_type,
        **payload,
    }
