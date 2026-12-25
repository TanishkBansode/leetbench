from __future__ import annotations

import dataclasses
import math
import os
import sys
from typing import Any

from leetbench.models import (
    CompareResult,
    ComparisonEntry,
    DiagnosticWarning,
    MemoryStats,
    ModelFit,
    OpcodeStats,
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
_DEFAULT_OPCODE_NOTE = (
    "Python opcode counts measure bytecode instructions executed inside solution-file "
    "frames only (excluding C built-ins and C extensions such as sum(), sorted(), or "
    "list.sort()). Opcode counts are supplementary and never override wall-clock scaling."
)


def resolve_color(*, no_color: bool = False, stream: Any = None) -> bool:
    """Return True if ANSI color output should be enabled for the given stream."""
    if no_color:
        return False
    if os.environ.get("NO_COLOR", "") != "":
        return False
    if os.environ.get("TERM") == "dumb":
        return False
    if not (stream and hasattr(stream, "isatty") and stream.isatty()):
        return False
    return True


def _style(text: str, code: str, *, use_color: bool) -> str:
    if not use_color or not code:
        return text
    return f"\x1b[{code}m{text}\x1b[0m"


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


def _format_bytes_compact(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024.0:.2f} KiB"
    return f"{num_bytes / (1024.0 * 1024.0):.2f} MiB"


def _format_signature(sol: SolutionInfo) -> str:
    params = ", ".join(sol.param_names)
    ret = f" -> {sol.annotations['return']}" if "return" in sol.annotations else ""
    return f"{sol.class_name}.{sol.method_name}({params}){ret}"


def _format_memory_summary(mem: MemoryStats) -> str:
    if not mem.measured:
        return "not measured"
    return f"current={_format_bytes(mem.current_bytes)}, peak={_format_bytes(mem.peak_bytes)}"


def _format_timing_line(timing: TimingStats) -> str:
    reps_part = f", reps={timing.inner_reps}" if timing.inner_reps > 1 else ""
    return (
        f"median={_format_ns(timing.median_ns)}, "
        f"IQR={_format_ns(timing.iqr_ns)} "
        f"[{_format_ns(timing.q25_ns)}..{_format_ns(timing.q75_ns)}], "
        f"min={_format_ns(timing.min_ns)}, "
        f"p95={_format_ns(timing.p95_ns)}, "
        f"max={_format_ns(timing.max_ns)} "
        f"(n={timing.samples}{reps_part})"
    )


def _format_opcode_cell(opcodes: OpcodeStats | None) -> str:
    if opcodes is None:
        return "-"
    if not opcodes.measured:
        return "skipped"
    if opcodes.agreed and opcodes.opcodes is not None:
        return f"{opcodes.opcodes:,}"
    return "disagreed"


def _format_opcode_detail(opcodes: OpcodeStats | None) -> str:
    if opcodes is None:
        return "not measured"
    if not opcodes.measured:
        return opcodes.note or "skipped"
    if opcodes.agreed and opcodes.opcodes is not None:
        return f"{opcodes.opcodes:,} (2 agreeing runs)"
    return (
        f"disagreed (run1={opcodes.run1_opcodes}, run2={opcodes.run2_opcodes})"
    )


def _format_fit_metrics(fit: ModelFit) -> str:
    r2_str = "N/A" if fit.r2 is None else f"{fit.r2:.4f}"
    return (
        f"{fit.complexity} (R²={r2_str}, NRMSE={fit.nrmse:.4f}, "
        f"BIC={fit.bic:.2f}, a={fit.a_coeff:.3e}, b={fit.b_coeff:.3e})"
    )


def _render_table(
    headers: list[str],
    rows: list[list[str | tuple[str, str | None]]],
    *,
    right_align: set[int] | None = None,
    indent: str = "  ",
    use_color: bool = False,
) -> list[str]:
    right_cols = right_align or set()
    num_cols = len(headers)
    plain_rows: list[list[str]] = []
    style_rows: list[list[str | None]] = []
    for row in rows:
        p_row: list[str] = []
        s_row: list[str | None] = []
        for cell in row:
            if isinstance(cell, tuple):
                p_row.append(cell[0])
                s_row.append(cell[1])
            else:
                p_row.append(cell)
                s_row.append(None)
        plain_rows.append(p_row)
        style_rows.append(s_row)

    widths = [len(h) for h in headers]
    for p_row in plain_rows:
        for idx in range(num_cols):
            widths[idx] = max(widths[idx], len(p_row[idx]))

    def _align(text: str, idx: int) -> str:
        if idx in right_cols:
            return text.rjust(widths[idx])
        return text.ljust(widths[idx])

    header_line = indent + "  ".join(
        _style(_align(h, idx), "1", use_color=use_color)
        for idx, h in enumerate(headers)
    )
    sep_line = indent + "  ".join("-" * widths[idx] for idx in range(num_cols))
    out = [header_line, sep_line]
    for p_row, s_row in zip(plain_rows, style_rows):
        cells = []
        for idx in range(num_cols):
            aligned = _align(p_row[idx], idx)
            code = s_row[idx]
            cells.append(_style(aligned, code, use_color=use_color) if code else aligned)
        out.append(indent + "  ".join(cells))
    return out


def _format_bootstrap_summary(sr: ScalingResult) -> str | None:
    if sr.bootstrap_support is None and not sr.bootstrap_distribution:
        return None
    parts: list[str] = []
    if sr.bootstrap_support is not None:
        target = sr.classification if not sr.is_inconclusive else "top fit"
        parts.append(f"{sr.bootstrap_support:.0%} support ({target})")
    if sr.bootstrap_distribution:
        dist_items = [
            f"{cls}: {frac:.0%}"
            for cls, frac in sr.bootstrap_distribution.items()
            if frac >= 0.01
        ]
        if dist_items:
            parts.append("distribution: " + ", ".join(dist_items))
    return "; ".join(parts) if parts else None


def _format_scaling_section(
    lines: list[str],
    scaling_list: list[ScalingResult],
    *,
    label: str | None = None,
    use_color: bool = False,
    default_disclaimer: str = _DEFAULT_SCALING_DISCLAIMER,
) -> None:
    prefix = f"[{label}] " if label else ""
    if not scaling_list:
        lines.append(f"  {prefix}No scaling data available.")
        return

    disclaimers: list[str] = []
    for sr in scaling_list:
        status = "inconclusive" if sr.is_inconclusive else sr.classification
        status_code = "1;33" if sr.is_inconclusive else "1;32"
        styled_status = _style(status, status_code, use_color=use_color)
        lines.append(f"  {prefix}Stratum '{sr.stratum}': classification = {styled_status}")
        if sr.reason:
            lines.append(f"    Reason: {sr.reason}")
        boot_line = _format_bootstrap_summary(sr)
        if boot_line is not None:
            lines.append(f"    Bootstrap: {boot_line}")
        if sr.best_fit is not None:
            lines.append(f"    Best fit: {_format_fit_metrics(sr.best_fit)}")
        if sr.runner_up is not None:
            lines.append(f"    Runner-up: {_format_fit_metrics(sr.runner_up)}")
        if sr.sizes_used and sr.medians_ns:
            is_opcode = sr.disclaimer == _DEFAULT_OPCODE_NOTE
            pairs = ", ".join(
                f"N={sz}: {int(round(med)):,} opcodes" if is_opcode else f"N={sz}: {_format_ns(med)}"
                for sz, med in zip(sr.sizes_used, sr.medians_ns)
            )
            points_label = "Underlying size/opcode points" if is_opcode else "Underlying size/median points"
            lines.append(f"    {points_label}: {pairs}")
        if sr.disclaimer and sr.disclaimer not in disclaimers:
            disclaimers.append(sr.disclaimer)

    for d in (disclaimers or [default_disclaimer]):
        lines.append(f"  Note: {d}")


def _format_diagnostics_list(
    lines: list[str],
    warnings: list[DiagnosticWarning],
    *,
    label: str | None = None,
    use_color: bool = False,
) -> None:
    prefix = f"[{label}] " if label else ""
    if not warnings:
        lines.append(
            f"  {prefix}"
            + _style("No heuristic AST warnings detected.", "32", use_color=use_color)
        )
        return
    for w in warnings:
        loc = f"line {w.line}, col {w.col}"
        sym = f" ({w.symbol})" if w.symbol else ""
        sev_code = "1;33" if w.severity.lower() == "warning" else "36"
        sev_badge = _style(f"[{w.severity.upper()}]", sev_code, use_color=use_color)
        lines.append(f"  {prefix}{sev_badge} {w.code} at {loc}{sym}: {w.message}")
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


def format_run_report(result: RunResult, *, color: bool | None = None) -> str:
    """Format a single-solution RunResult into a 5-section human-readable report."""
    use_color = resolve_color(stream=sys.stdout) if color is None else bool(color)
    lines: list[str] = []

    # 1. Overview
    lines.append(_style("1. Overview", "1;36", use_color=use_color))
    lines.append(f"  Solution: {_format_signature(result.solution)}")
    lines.append(f"  Solution file: {result.solution.file_path}")
    lines.append(f"  Config file: {result.config.file_path}")
    if result.config.input_type:
        lines.append(f"  Input type: {result.config.input_type}")
    sizes_note = "" if result.config.sizes_explicit else " (auto (adaptive ladder))"
    lines.append(f"  Sizes: {result.config.sizes}{sizes_note}")
    lines.append(f"  Strata: {result.config.strata}")
    lines.append(
        f"  Sampling: samples={result.config.samples}, warmup={result.config.warmup}, "
        f"seed={result.config.seed}, timeout={result.config.timeout_s:.3g}s"
    )
    if result.validation_passed is None:
        lines.append(
            "  Validation: "
            + _style("skipped", "33", use_color=use_color)
            + " (no validate() function in config)"
        )
    elif result.validation_passed:
        lines.append(
            "  Validation: "
            + _style("PASSED", "1;32", use_color=use_color)
            + f" ({result.cases_validated} case(s) checked against config.validate)"
        )
    else:
        lines.append(
            "  Validation: "
            + _style("FAILED", "1;31", use_color=use_color)
            + f" ({result.cases_validated} case(s) checked)"
        )
    if result.scaling:
        primary_sr = result.scaling[0]
        if primary_sr.is_inconclusive:
            verdict_text = f"Empirical scaling ({primary_sr.stratum}): inconclusive"
            verdict_code = "1;33"
        else:
            verdict_text = (
                f"Empirical scaling ({primary_sr.stratum}): {primary_sr.classification}"
            )
            verdict_code = "1;32"
        lines.append(
            f"  Summary verdict: {_style(verdict_text, verdict_code, use_color=use_color)}"
        )

    # 2. Performance measurements
    lines.append("")
    lines.append(_style("2. Performance measurements", "1;36", use_color=use_color))
    memory_notes: list[str] = []
    if not result.measurements:
        lines.append("  No measurements recorded.")
    else:
        table_rows: list[list[str | tuple[str, str | None]]] = []
        skipped_opcodes: list[str] = []
        for m in result.measurements:
            peak_str = (
                _format_bytes_compact(m.memory.peak_bytes)
                if m.memory.measured
                else "not measured"
            )
            op_cell = _format_opcode_cell(m.opcodes)
            if m.opcodes is not None and (not m.opcodes.measured or not m.opcodes.agreed):
                skipped_opcodes.append(
                    f"N={m.size} ({m.stratum}): {_format_opcode_detail(m.opcodes)}"
                )
            table_rows.append(
                [
                    str(m.size),
                    m.stratum,
                    _format_ns(m.timing.median_ns),
                    _format_ns(m.timing.iqr_ns),
                    _format_ns(m.timing.p95_ns),
                    f"{_format_ns(m.timing.min_ns)}..{_format_ns(m.timing.max_ns)}",
                    peak_str,
                    f"{m.timing.inner_reps}x",
                    op_cell,
                ]
            )
            if m.memory.note and m.memory.note not in memory_notes:
                memory_notes.append(m.memory.note)

        lines.extend(
            _render_table(
                [
                    "Size",
                    "Stratum",
                    "Median",
                    "IQR",
                    "p95",
                    "Min..Max",
                    "Peak Mem",
                    "Reps",
                    "Opcodes",
                ],
                table_rows,
                right_align={0, 2, 3, 4, 6, 7, 8},
                use_color=use_color,
            )
        )
        if skipped_opcodes:
            lines.append("  Opcode details:")
            for detail in skipped_opcodes:
                lines.append(f"    - {detail}")

    lines.append(
        f"  Memory note: {memory_notes[0] if memory_notes else _DEFAULT_MEMORY_NOTE}"
    )
    lines.append(
        f"  Opcode note: {result.opcode_note or _DEFAULT_OPCODE_NOTE}"
    )

    # 3. Scaling analysis
    lines.append("")
    lines.append(_style("3. Scaling analysis", "1;36", use_color=use_color))
    _format_scaling_section(lines, result.scaling, use_color=use_color)
    if result.opcode_scaling:
        lines.append("")
        lines.append("  Supplementary Python opcode scaling:")
        _format_scaling_section(
            lines,
            result.opcode_scaling,
            label="Opcodes",
            use_color=use_color,
            default_disclaimer=_DEFAULT_OPCODE_NOTE,
        )

    # 4. Code diagnostics
    lines.append("")
    lines.append(_style("4. Code diagnostics", "1;36", use_color=use_color))
    _format_diagnostics_list(lines, result.diagnostics, use_color=use_color)
    lines.append(
        f"  Note: {result.diagnostics_note or _DEFAULT_DIAGNOSTICS_NOTE}"
    )
    _format_profile_block(lines, result.profile)

    # 5. Conclusions
    lines.append("")
    lines.append(_style("5. Conclusions", "1;36", use_color=use_color))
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


def format_compare_report(result: CompareResult, *, color: bool | None = None) -> str:
    """Format a head-to-head CompareResult into a 5-section human-readable report."""
    use_color = resolve_color(stream=sys.stdout) if color is None else bool(color)
    lines: list[str] = []

    # 1. Overview
    lines.append(_style("1. Overview", "1;36", use_color=use_color))
    lines.append(f"  Solution A: {_format_signature(result.solution_a)}")
    lines.append(f"    File: {result.solution_a.file_path}")
    lines.append(f"  Solution B: {_format_signature(result.solution_b)}")
    lines.append(f"    File: {result.solution_b.file_path}")
    lines.append(f"  Config file: {result.config.file_path}")
    if result.config.input_type:
        lines.append(f"  Input type: {result.config.input_type}")
    sizes_note = "" if result.config.sizes_explicit else " (auto (adaptive ladder))"
    lines.append(f"  Sizes: {result.config.sizes}{sizes_note}")
    lines.append(f"  Strata: {result.config.strata}")
    lines.append(
        f"  Sampling: samples={result.config.samples}, warmup={result.config.warmup}, "
        f"seed={result.config.seed}, timeout={result.config.timeout_s:.3g}s"
    )
    diff = result.differential
    diff_status = _style(
        "PASSED" if diff.passed else "FAILED",
        "1;32" if diff.passed else "1;31",
        use_color=use_color,
    )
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
    if result.aa_noise_floor is not None:
        lines.append(
            f"  Measured A/A noise floor: {result.aa_noise_floor * 100:.1f}%"
        )

    if result.overall_winner == "A" and result.overall_speedup is not None:
        outcome_text = (
            f"winner=A — Solution A is {result.overall_speedup:.2f}x faster overall "
            f"(geometric mean)"
        )
        outcome_code = "1;32"
    elif result.overall_winner == "B" and result.overall_speedup is not None:
        inv = 1.0 / max(result.overall_speedup, 1e-12)
        outcome_text = (
            f"winner=B — Solution B is {inv:.2f}x faster overall "
            f"(geometric mean, A/B={inv:.2f}x)"
        )
        outcome_code = "1;32"
    elif result.overall_winner == "mixed":
        outcome_text = "mixed — neither solution won consistently across sizes/strata"
        outcome_code = "1;33"
    else:
        outcome_text = "inconclusive — no statistically meaningful overall difference"
        outcome_code = "1;33"
    lines.append(
        f"  Overall outcome: {_style(outcome_text, outcome_code, use_color=use_color)}"
    )

    # 2. Performance measurements
    lines.append("")
    lines.append(_style("2. Performance measurements", "1;36", use_color=use_color))
    memory_notes: list[str] = []
    if not result.comparisons:
        lines.append("  No comparison measurements recorded.")
    else:
        table_rows: list[list[str | tuple[str, str | None]]] = []
        for entry in result.comparisons:
            ratio = (
                entry.ratio_a_over_b
                if entry.ratio_a_over_b is not None
                else entry.stats_a.median_ns / max(entry.stats_b.median_ns, 1e-12)
            )
            if (
                entry.ci_low_a_over_b is not None
                and entry.ci_high_a_over_b is not None
            ):
                ci_str = (
                    f"[{entry.ci_low_a_over_b:.3f}x..{entry.ci_high_a_over_b:.3f}x]"
                )
            else:
                ci_str = "n/a"

            if entry.faster == "A":
                verdict_cell: tuple[str, str | None] = (
                    f"A faster ({entry.speedup_a_over_b:.2f}x)",
                    "1;32",
                )
            elif entry.faster == "B":
                inv = 1.0 / max(entry.speedup_a_over_b, 1e-12)
                verdict_cell = (f"B faster ({inv:.2f}x)", "1;36")
            else:
                verdict_cell = ("inconclusive", "1;33")

            table_rows.append(
                [
                    str(entry.size),
                    entry.stratum,
                    _format_ns(entry.stats_a.median_ns),
                    _format_ns(entry.stats_b.median_ns),
                    f"{ratio:.3f}x",
                    ci_str,
                    verdict_cell,
                ]
            )

        lines.extend(
            _render_table(
                [
                    "Size",
                    "Stratum",
                    "A Median",
                    "B Median",
                    "A/B Ratio",
                    "95% CI (A/B)",
                    "Verdict",
                ],
                table_rows,
                right_align={0, 2, 3, 4},
                use_color=use_color,
            )
        )
        lines.append("")
        lines.append("  Detailed per-cell metrics:")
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
            if entry.opcodes_a is not None or entry.opcodes_b is not None:
                lines.append(
                    f"    Opcodes: A={_format_opcode_detail(entry.opcodes_a)}; "
                    f"B={_format_opcode_detail(entry.opcodes_b)}"
                )
            floor_part = (
                f", A/A floor={entry.noise_floor * 100:.1f}%"
                if entry.noise_floor is not None
                else ""
            )
            ratio = (
                entry.ratio_a_over_b
                if entry.ratio_a_over_b is not None
                else entry.stats_a.median_ns / max(entry.stats_b.median_ns, 1e-12)
            )
            if entry.faster == "A":
                speed_desc = f"A is {entry.speedup_a_over_b:.2f}x faster than B"
            elif entry.faster == "B":
                inv = 1.0 / max(entry.speedup_a_over_b, 1e-12)
                speed_desc = (
                    f"B is {inv:.2f}x faster than A "
                    f"(A/B={ratio:.2f}x)"
                )
            else:
                speed_desc = (
                    f"inconclusive / statistically indistinguishable "
                    f"(A/B={ratio:.2f}x)"
                )
            lines.append(
                f"    Comparison: {speed_desc}; "
                f"statistically_meaningful={entry.statistically_meaningful}"
                f"{floor_part}"
                + (f" — {entry.note}" if entry.note else "")
            )
            for mem in (entry.memory_a, entry.memory_b):
                if mem.note and mem.note not in memory_notes:
                    memory_notes.append(mem.note)

    lines.append(
        f"  Memory note: {memory_notes[0] if memory_notes else _DEFAULT_MEMORY_NOTE}"
    )
    lines.append(
        f"  Opcode note: {result.opcode_note or _DEFAULT_OPCODE_NOTE}"
    )

    # 3. Scaling analysis
    lines.append("")
    lines.append(_style("3. Scaling analysis", "1;36", use_color=use_color))
    _format_scaling_section(
        lines, result.scaling_a, label="Solution A", use_color=use_color
    )
    _format_scaling_section(
        lines, result.scaling_b, label="Solution B", use_color=use_color
    )
    if result.opcode_scaling_a or result.opcode_scaling_b:
        lines.append("")
        lines.append("  Supplementary Python opcode scaling:")
        if result.opcode_scaling_a:
            _format_scaling_section(
                lines,
                result.opcode_scaling_a,
                label="Solution A Opcodes",
                use_color=use_color,
                default_disclaimer=_DEFAULT_OPCODE_NOTE,
            )
        if result.opcode_scaling_b:
            _format_scaling_section(
                lines,
                result.opcode_scaling_b,
                label="Solution B Opcodes",
                use_color=use_color,
                default_disclaimer=_DEFAULT_OPCODE_NOTE,
            )

    # 4. Code diagnostics
    lines.append("")
    lines.append(_style("4. Code diagnostics", "1;36", use_color=use_color))
    _format_diagnostics_list(
        lines, result.diagnostics_a, label="Solution A", use_color=use_color
    )
    _format_diagnostics_list(
        lines, result.diagnostics_b, label="Solution B", use_color=use_color
    )
    lines.append(
        f"  Note: {result.diagnostics_note or _DEFAULT_DIAGNOSTICS_NOTE}"
    )
    _format_profile_block(lines, result.profile_a, label="Solution A")
    _format_profile_block(lines, result.profile_b, label="Solution B")

    # 5. Conclusions
    lines.append("")
    lines.append(_style("5. Conclusions", "1;36", use_color=use_color))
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
    if not payload.get("opcode_note"):
        payload["opcode_note"] = _DEFAULT_OPCODE_NOTE
    return {
        "schema_version": "1.0",
        "report_type": report_type,
        **payload,
    }
