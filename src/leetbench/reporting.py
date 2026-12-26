from __future__ import annotations

import dataclasses
import math
import os
import shutil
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
    if result.config.problem_id is not None and result.config.problem_slug is not None:
        lines.append(
            f"  Problem: #{result.config.problem_id} {result.config.problem_slug}"
        )
    elif result.config.problem_slug is not None:
        lines.append(f"  Problem: {result.config.problem_slug}")
    elif result.config.problem_id is not None:
        lines.append(f"  Problem: #{result.config.problem_id}")
    lines.append(f"  Config file: {result.config.file_path}")
    if result.config.tier is not None:
        src_part = f" (source: {result.config.source})" if result.config.source else ""
        lines.append(f"  Tier: {result.config.tier}{src_part}")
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
        if result.config.tier == "dataset":
            skip_reason = " (in-place '-> None' or no static cases; see Conclusions)"
        else:
            skip_reason = " (no validate() function in config)"
        lines.append(
            "  Validation: "
            + _style("skipped", "33", use_color=use_color)
            + skip_reason
        )
    elif result.validation_passed:
        val_target = (
            "static dataset cases"
            if result.config.tier == "dataset"
            else "config.validate"
        )
        lines.append(
            "  Validation: "
            + _style("PASSED", "1;32", use_color=use_color)
            + f" ({result.cases_validated} case(s) checked against {val_target})"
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
    if result.config.problem_id is not None and result.config.problem_slug is not None:
        lines.append(
            f"  Problem: #{result.config.problem_id} {result.config.problem_slug}"
        )
    elif result.config.problem_slug is not None:
        lines.append(f"  Problem: {result.config.problem_slug}")
    elif result.config.problem_id is not None:
        lines.append(f"  Problem: #{result.config.problem_id}")
    lines.append(f"  Config file: {result.config.file_path}")
    if result.config.tier is not None:
        src_part = f" (source: {result.config.source})" if result.config.source else ""
        lines.append(f"  Tier: {result.config.tier}{src_part}")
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
    ds_skipped = False
    if result.config.tier == "dataset":
        ds_skipped = any(
            "Validation skipped for in-place" in c
            or "No static dataset assertions" in c
            for c in result.conclusions
        )
        if not ds_skipped:
            modes.append("static dataset cases")
    skip_suffix = (
        "; static dataset validation skipped ('-> None' or no static cases)"
        if ds_skipped
        else ""
    )
    lines.append(
        f"  Differential correctness: {diff_status} "
        f"({diff.cases_checked} case(s) checked via {', '.join(modes)}{skip_suffix})"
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


def _format_scaling_compact(sr: ScalingResult | None) -> str:
    if sr is None or sr.is_inconclusive:
        return "Inconclusive"
    if sr.bootstrap_support is not None:
        return f"{sr.classification} · {sr.bootstrap_support:.0%} support"
    return sr.classification


def _compact_rule_width(natural_width: int, width: int | None) -> int:
    if width is None:
        cols = shutil.get_terminal_size(fallback=(80, 24)).columns
    else:
        cols = width
    if cols <= 0:
        return max(40, natural_width)
    return max(32, min(cols - 2, max(53, natural_width)))


def _compare_memory_verdict(comparisons: list[ComparisonEntry]) -> str:
    pairs: list[tuple[int, int]] = [
        (c.memory_a.peak_bytes, c.memory_b.peak_bytes)
        for c in comparisons
        if c.memory_a.measured and c.memory_b.measured
    ]
    if not pairs:
        return "Not available"

    max_diff = max(abs(a - b) for a, b in pairs)
    if max_diff < 1024:
        return "Similar"

    # Positive byte floor: never emit 0.0/inf ratios (a=0 or b=0 would make
    # an even-count geometric mean sqrt(0 * inf) = nan, misreporting Similar).
    ratios: list[float] = []
    for a, b in pairs:
        if a <= 0 and b <= 0:
            continue
        ratio = max(b, 1) / max(a, 1)
        if math.isfinite(ratio) and ratio > 0:
            ratios.append(ratio)
    if not ratios:
        return "Similar"

    # Geometric median in log space, so no nan/inf (or overflow) can reach the
    # comparison even if a ratio somehow slipped past the finite guard above.
    log_ratios = sorted(math.log(r) for r in ratios)
    mid = len(log_ratios) // 2
    median_log_ratio = (
        log_ratios[mid]
        if len(log_ratios) % 2 == 1
        else (log_ratios[mid - 1] + log_ratios[mid]) / 2.0
    )
    if not math.isfinite(median_log_ratio):
        return "Similar"
    if median_log_ratio >= math.log(1.15):
        return "A uses less"
    if median_log_ratio <= -math.log(1.15):
        return "B uses less"
    return "Similar"


def _format_stratum_result(
    ratios: list[float],
    *,
    wins_a: int,
    wins_b: int,
    overall_winner: str,
) -> str:
    if not ratios:
        return "n/a"
    min_r = min(ratios)
    max_r = max(ratios)
    single = len(ratios) == 1

    def _fmt_range(lo: float, hi: float) -> str:
        if single or abs(hi - lo) < 0.005:
            return f"{lo:.2f}x"
        return f"{lo:.2f}–{hi:.2f}x"

    if wins_a > 0 and wins_b == 0:
        if min_r >= 1.0:
            label = f"{_fmt_range(min_r, max_r)} faster"
            return label if overall_winner == "A" else f"A {label}"
        return f"{1.0 / min_r:.2f}x B – {max_r:.2f}x A"

    if wins_b > 0 and wins_a == 0:
        if max_r <= 1.0:
            b_lo = 1.0 / max_r
            b_hi = 1.0 / min_r
            label = f"{_fmt_range(b_lo, b_hi)} faster"
            return label if overall_winner == "B" else f"B {label}"
        return f"{1.0 / min_r:.2f}x B – {max_r:.2f}x A"

    if wins_a > 0 and wins_b > 0:
        return f"{1.0 / min_r:.2f}x B – {max_r:.2f}x A"

    if min_r >= 1.0:
        if max_r < 1.01:
            return "~1.00x (no clear edge)"
        return f"{_fmt_range(min_r, max_r)} (no stat. edge; raw A)"
    if max_r <= 1.0:
        b_lo = 1.0 / max_r
        b_hi = 1.0 / min_r
        if b_hi < 1.01:
            return "~1.00x (no clear edge)"
        return f"{_fmt_range(b_lo, b_hi)} (no stat. edge; raw B)"
    return f"{1.0 / min_r:.2f}x B – {max_r:.2f}x A"


def format_run_compact(
    result: RunResult,
    *,
    color: bool | None = None,
    width: int | None = None,
) -> str:
    """Format a RunResult as a concise, at-a-glance terminal summary."""
    use_color = resolve_color(stream=sys.stdout) if color is None else bool(color)
    lines: list[str] = []
    label_w = 13

    if result.validation_passed is True:
        corr = _style(
            f"PASS ({result.cases_validated}/{result.cases_validated} cases)",
            "1;32",
            use_color=use_color,
        )
    elif result.validation_passed is False:
        corr = _style(
            f"FAIL ({result.cases_validated} case(s) checked)",
            "1;31",
            use_color=use_color,
        )
    else:
        skip_reason = (
            "in-place '-> None' or no static cases"
            if result.config.tier == "dataset"
            else "no validate() in config"
        )
        corr = _style(f"Skipped ({skip_reason})", "33", use_color=use_color)
    lines.append(f"  {'CORRECTNESS':<{label_w}}{corr}")

    if result.validation_passed is False:
        scaling_summary = _style(
            "Withheld (correctness failed)", "1;31", use_color=use_color
        )
    elif result.scaling:
        primary = result.scaling[0]
        text = _format_scaling_compact(primary)
        code = "1;33" if primary.is_inconclusive else "1;32"
        scaling_summary = _style(text, code, use_color=use_color)
    else:
        scaling_summary = _style("Not available", "33", use_color=use_color)
    lines.append(f"  {'SCALING':<{label_w}}{scaling_summary}")

    measured_peaks = [
        m.memory.peak_bytes for m in result.measurements if m.memory.measured
    ]
    mem_text = (
        f"Peak {_format_bytes_compact(max(measured_peaks))}"
        if measured_peaks
        else "Not available"
    )
    lines.append(f"  {'MEMORY':<{label_w}}{mem_text}")

    if result.scaling:
        rows = [
            (sr.stratum, _format_scaling_compact(sr), sr.is_inconclusive)
            for sr in result.scaling
        ]
        col1_w = max(len("Input type"), *(len(r[0]) for r in rows))
        col2_w = max(len("Scaling"), *(len(r[1]) for r in rows))
        natural_w = col1_w + 4 + col2_w
        rule = "─" * _compact_rule_width(natural_w, width)
        lines.append("")
        lines.append("  " + _style("Scaling by input type", "1", use_color=use_color))
        lines.append(f"  {_style(rule, '2', use_color=use_color)}")
        lines.append(
            f"  {_style('Input type'.ljust(col1_w), '1', use_color=use_color)}    "
            f"{_style('Scaling', '1', use_color=use_color)}"
        )
        for stratum, text, is_inc in rows:
            code = "33" if is_inc else "32"
            lines.append(
                f"  {stratum.ljust(col1_w)}    {_style(text, code, use_color=use_color)}"
            )
        lines.append(f"  {_style(rule, '2', use_color=use_color)}")

    warn_n = sum(1 for d in result.diagnostics if d.severity == "warning")
    info_n = sum(1 for d in result.diagnostics if d.severity == "info")
    lines.append("")
    lines.append(
        f"  {'STATIC HINTS':<{label_w}}{warn_n} warning(s), {info_n} info"
    )
    lines.append(
        "  "
        + _style(
            "Note: scaling is empirical (not a proof); memory is Python tracemalloc only.",
            "2",
            use_color=use_color,
        )
    )
    lines.append(
        "  " + _style("Run without --compact for the full report.", "2", use_color=use_color)
    )
    return "\n".join(lines) + "\n"


def format_compare_compact(
    result: CompareResult,
    *,
    color: bool | None = None,
    width: int | None = None,
) -> str:
    """Format a CompareResult as a concise, at-a-glance terminal summary."""
    use_color = resolve_color(stream=sys.stdout) if color is None else bool(color)
    lines: list[str] = []
    label_w = 14
    diff = result.differential

    # A. Correctness
    if diff.passed:
        count_text = (
            f"({diff.cases_checked}/{diff.cases_checked} cases)"
            if diff.cases_checked > 0
            else "(0 cases)"
        )
        corr_str = _style(f"PASS {count_text}", "1;32", use_color=use_color)
    else:
        corr_str = _style(
            f"FAIL ({diff.cases_checked} case(s) checked)",
            "1;31",
            use_color=use_color,
        )
    lines.append(f"  {'CORRECTNESS':<{label_w}}{corr_str}")

    # B. Winner & Noise floor
    if not diff.passed:
        winner_str = _style(
            "Withheld (correctness failed)", "1;31", use_color=use_color
        )
    elif result.overall_winner == "A" and result.overall_speedup is not None:
        winner_str = _style(
            f"A — {result.overall_speedup:.2f}x faster overall",
            "1;32",
            use_color=use_color,
        )
    elif result.overall_winner == "B" and result.overall_speedup is not None:
        inv = 1.0 / max(result.overall_speedup, 1e-12)
        winner_str = _style(
            f"B — {inv:.2f}x faster overall",
            "1;36",
            use_color=use_color,
        )
    elif result.overall_winner == "mixed":
        winner_str = _style(
            "Mixed (no consistent winner)", "1;33", use_color=use_color
        )
    else:
        winner_str = _style("Inconclusive", "1;33", use_color=use_color)
    lines.append(f"  {'WINNER':<{label_w}}{winner_str}")

    if result.aa_noise_floor is not None and math.isfinite(result.aa_noise_floor):
        floor_str = f"{result.aa_noise_floor * 100:.1f}%"
    else:
        floor_str = "n/a"
    lines.append(f"  {'NOISE FLOOR':<{label_w}}{floor_str}")

    # C. Performance by input type
    ordered_strata: list[str] = []
    seen_strata: set[str] = set()
    for st in result.config.strata:
        if st not in seen_strata:
            ordered_strata.append(st)
            seen_strata.add(st)
    for entry in result.comparisons:
        if entry.stratum not in seen_strata:
            ordered_strata.append(entry.stratum)
            seen_strata.add(entry.stratum)

    grouped: dict[str, list[ComparisonEntry]] = {st: [] for st in ordered_strata}
    for entry in result.comparisons:
        grouped[entry.stratum].append(entry)

    perf_rows: list[tuple[str, str, str, str | None]] = []
    for st in ordered_strata:
        entries = grouped[st]
        if not entries:
            continue
        if not diff.passed:
            perf_rows.append((st, "withheld", "Withheld", "1;31"))
            continue
        ratios = [
            e.speedup_a_over_b
            for e in entries
            if math.isfinite(e.speedup_a_over_b) and e.speedup_a_over_b > 0.0
        ]
        wins_a = sum(
            1 for e in entries if e.statistically_meaningful and e.faster == "A"
        )
        wins_b = sum(
            1 for e in entries if e.statistically_meaningful and e.faster == "B"
        )
        total = len(entries)
        result_text = _format_stratum_result(
            ratios,
            wins_a=wins_a,
            wins_b=wins_b,
            overall_winner=result.overall_winner,
        )
        if wins_a > 0 and wins_b == 0:
            verdict_text = f"A wins {wins_a}/{total}"
            verdict_code: str | None = "1;32"
        elif wins_b > 0 and wins_a == 0:
            verdict_text = f"B wins {wins_b}/{total}"
            verdict_code = "1;36"
        elif wins_a > 0 and wins_b > 0:
            verdict_text = f"Mixed ({wins_a}A/{wins_b}B of {total})"
            verdict_code = "1;33"
        else:
            verdict_text = "Inconclusive"
            verdict_code = "33"
        perf_rows.append((st, result_text, verdict_text, verdict_code))

    if perf_rows:
        col1_w = max(len("Input type"), *(len(r[0]) for r in perf_rows))
        col2_w = max(len("Result"), *(len(r[1]) for r in perf_rows))
        col3_w = max(len("Verdict"), *(len(r[2]) for r in perf_rows))
        gap = "    "
        natural_w = col1_w + len(gap) + col2_w + len(gap) + col3_w
        rule = "─" * _compact_rule_width(natural_w, width)
        lines.append("")
        lines.append(
            "  " + _style("Performance by input type", "1", use_color=use_color)
        )
        lines.append(f"  {_style(rule, '2', use_color=use_color)}")
        lines.append(
            f"  {_style('Input type'.ljust(col1_w), '1', use_color=use_color)}{gap}"
            f"{_style('Result'.ljust(col2_w), '1', use_color=use_color)}{gap}"
            f"{_style('Verdict', '1', use_color=use_color)}"
        )
        for st, res_txt, v_txt, v_code in perf_rows:
            styled_v = _style(v_txt, v_code, use_color=use_color) if v_code else v_txt
            lines.append(
                f"  {st.ljust(col1_w)}{gap}{res_txt.ljust(col2_w)}{gap}{styled_v}"
            )
        lines.append(f"  {_style(rule, '2', use_color=use_color)}")

    # D. Scaling
    map_a = {sr.stratum: sr for sr in result.scaling_a}
    map_b = {sr.stratum: sr for sr in result.scaling_b}
    scaling_strata: list[str] = []
    for st in ordered_strata:
        if st in map_a or st in map_b:
            scaling_strata.append(st)
    for st in [*map_a.keys(), *map_b.keys()]:
        if st not in scaling_strata:
            scaling_strata.append(st)

    lines.append("")
    lines.append("  " + _style("SCALING", "1", use_color=use_color))
    if not scaling_strata:
        lines.append(f"  {'Not available':<{label_w}}")
    else:
        sc_col_w = max(len("Input type"), *(len(st) for st in scaling_strata))
        if perf_rows:
            sc_col_w = max(sc_col_w, *(len(r[0]) for r in perf_rows))
        for st in scaling_strata:
            sr_a = map_a.get(st)
            sr_b = map_b.get(st)
            txt_a = _format_scaling_compact(sr_a)
            txt_b = _format_scaling_compact(sr_b)
            if sr_a is not None and sr_b is not None:
                if txt_a == txt_b:
                    sc_text = txt_a
                    sc_code = "33" if sc_text == "Inconclusive" else "32"
                else:
                    sc_text = f"A: {txt_a}  |  B: {txt_b}"
                    sc_code = ""
            elif sr_a is not None:
                sc_text = txt_a
                sc_code = "33" if sc_text == "Inconclusive" else "32"
            else:
                sc_text = txt_b
                sc_code = "33" if sc_text == "Inconclusive" else "32"
            styled_sc = _style(sc_text, sc_code, use_color=use_color) if sc_code else sc_text
            lines.append(f"  {st.ljust(sc_col_w)}    {styled_sc}")

    # E. Memory
    mem_verdict = (
        "Withheld"
        if not diff.passed
        else _compare_memory_verdict(result.comparisons)
    )
    lines.append("")
    lines.append(f"  {'MEMORY':<{label_w}}{mem_verdict}")
    warn_a = sum(1 for d in result.diagnostics_a if d.severity == "warning")
    warn_b = sum(1 for d in result.diagnostics_b if d.severity == "warning")
    lines.append(
        f"  {'STATIC HINTS':<{label_w}}A: {warn_a} warning(s), B: {warn_b} warning(s)"
    )

    lines.append("")
    lines.append(
        "  "
        + _style(
            "Note: scaling is empirical (not a proof); memory is Python tracemalloc only.",
            "2",
            use_color=use_color,
        )
    )
    lines.append(
        "  " + _style("Run without --compact for the full report.", "2", use_color=use_color)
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
