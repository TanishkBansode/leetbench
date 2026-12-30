from __future__ import annotations

import math
import random
import statistics
from typing import Any, Final, Sequence

from leetbench.analysis import fit_complexity, fit_opcode_scaling
from leetbench.models import (
    CompareResult,
    ComparisonEntry,
    ConfigSummary,
    LoadedConfig,
    MemoryStats,
    OpcodeStats,
    ProfileHotspot,
    ProfileResult,
    RunResult,
    ScalingResult,
    TimingStats,
)

MEMORY_NOTE: Final[str] = (
    "Measured via Python tracemalloc (tracks Python-level allocations only; "
    "not equivalent to total process RSS or LeetCode judge memory)."
)

_DEFAULT_CASES_PER_STRATUM: Final[int] = 3

_COMPLEXITY_RANK: Final[tuple[str, ...]] = (
    "O(1)",
    "O(log N)",
    "O(sqrt N)",
    "O(N)",
    "O(N log N)",
    "O(N log^2 N)",
    "O(N sqrt N)",
    "O(N^2)",
    "O(N^3)",
    "O(2^N)",
    "O(N*2^N)",
)


def linear_percentile(sorted_vals: list[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def compute_timing_stats(
    raw_ns: Sequence[float], *, inner_reps: int = 1
) -> TimingStats:
    vals = [float(x) for x in raw_ns]
    if not vals:
        raise ValueError("Cannot compute TimingStats from empty samples")
    sorted_vals = sorted(vals)
    q25 = linear_percentile(sorted_vals, 0.25)
    median = linear_percentile(sorted_vals, 0.50)
    q75 = linear_percentile(sorted_vals, 0.75)
    p95 = linear_percentile(sorted_vals, 0.95)
    return TimingStats(
        samples=len(vals),
        median_ns=median,
        iqr_ns=q75 - q25,
        q25_ns=q25,
        q75_ns=q75,
        min_ns=sorted_vals[0],
        max_ns=sorted_vals[-1],
        p95_ns=p95,
        raw_ns=vals,
        inner_reps=max(1, int(inner_reps)),
    )


def bootstrap_ratio_ci(
    raw_a: Sequence[float],
    raw_b: Sequence[float],
    *,
    iterations: int = 1000,
    seed: int = 42,
    floor_a_ns: float = 1e-12,
    floor_b_ns: float = 1e-12,
) -> tuple[float | None, float | None]:
    if len(raw_a) < 5 or len(raw_b) < 5 or iterations < 1:
        return (None, None)
    vals_a = [float(x) for x in raw_a]
    vals_b = [float(x) for x in raw_b]
    rng = random.Random(seed)
    ratios: list[float] = []
    n_a = len(vals_a)
    n_b = len(vals_b)
    if n_a == n_b:
        idx_range = range(n_a)
        for _ in range(iterations):
            idxs = rng.choices(idx_range, k=n_a)
            med_a = max(float(statistics.median([vals_a[i] for i in idxs])), floor_a_ns, 1e-12)
            med_b = max(float(statistics.median([vals_b[i] for i in idxs])), floor_b_ns, 1e-12)
            ratios.append(med_a / med_b)
    else:
        for _ in range(iterations):
            boot_a = rng.choices(vals_a, k=n_a)
            boot_b = rng.choices(vals_b, k=n_b)
            med_a = max(float(statistics.median(boot_a)), floor_a_ns, 1e-12)
            med_b = max(float(statistics.median(boot_b)), floor_b_ns, 1e-12)
            ratios.append(med_a / med_b)
    ratios.sort()
    return (
        linear_percentile(ratios, 0.025),
        linear_percentile(ratios, 0.975),
    )


def format_ns_human(ns: float) -> str:
    if ns < 1_000.0:
        return f"{ns:.1f} ns"
    if ns < 1_000_000.0:
        return f"{ns / 1_000.0:.2f} us"
    if ns < 1_000_000_000.0:
        return f"{ns / 1_000_000.0:.2f} ms"
    return f"{ns / 1_000_000_000.0:.3f} s"


def exceeded_adaptive_budget(
    *,
    worker_elapsed: float,
    max_med: float,
    samples: int,
    warmup: int,
    timeout: float,
    target_batch_ns: float = 1_000_000.0,
    completed_sizes: int = 1,
    min_completed_sizes: int = 1,
    per_size_worker_budget_s: float | None = None,
) -> bool:
    per_call_budget_ns = 25_000_000.0
    timeout_f = float(timeout)
    if completed_sizes < min_completed_sizes:
        return max_med > per_call_budget_ns or worker_elapsed > timeout_f * 0.6

    if per_size_worker_budget_s is None:
        eff_worker_budget_s = min(0.75, timeout_f * 0.25)
    else:
        eff_worker_budget_s = per_size_worker_budget_s

    est_compute_s = (samples + warmup) * max_med / 1e9
    est_compute_budget_s = (
        timeout_f * 0.05
        if min_completed_sizes <= 1 and target_batch_ns <= 1_000_000.0
        else max(timeout_f * 0.05, eff_worker_budget_s * 0.5)
    )
    return (
        worker_elapsed > eff_worker_budget_s
        or max_med > per_call_budget_ns
        or est_compute_s > est_compute_budget_s
    )


def build_comparison_entry(
    *,
    size: int,
    stratum: str,
    stats_a: TimingStats,
    stats_b: TimingStats,
    memory_a: MemoryStats,
    memory_b: MemoryStats,
    noise_floor: float | None = None,
    bootstrap_seed: int = 42,
    opcodes_a: OpcodeStats | None = None,
    opcodes_b: OpcodeStats | None = None,
    min_resolvable_ns: float = 85.0,
    floor_a_ns: float = 1e-12,
    floor_b_ns: float = 1e-12,
) -> ComparisonEntry:
    med_a = stats_a.median_ns
    med_b = stats_b.median_ns
    eff_med_a = max(med_a, floor_a_ns, 1e-12)
    eff_med_b = max(med_b, floor_b_ns, 1e-12)
    ratio_a_over_b = eff_med_a / eff_med_b
    speedup_a_over_b = eff_med_b / eff_med_a
    ci_low, ci_high = bootstrap_ratio_ci(
        stats_a.raw_ns,
        stats_b.raw_ns,
        seed=bootstrap_seed,
        floor_a_ns=floor_a_ns,
        floor_b_ns=floor_b_ns,
    )
    eff_floor = noise_floor if noise_floor is not None else 0.05
    rel_effect = (max(eff_med_a, eff_med_b) / min(eff_med_a, eff_med_b)) - 1.0

    unbatched_sub_tick = (
        stats_a.inner_reps == 1
        and stats_b.inner_reps == 1
        and abs(med_a - med_b) < min_resolvable_ns
    )
    eff_sub_tick = (
        min_resolvable_ns > 85.0 and abs(med_a - med_b) < min_resolvable_ns
    )

    if unbatched_sub_tick:
        faster = "inconclusive"
        meaningful = False
        note = (
            "Difference is within unbatched timer tick resolution (< 85 ns)."
            if min_resolvable_ns == 85.0
            else f"Difference is within unbatched timer tick resolution (< {min_resolvable_ns:.1f} ns)."
        )
    elif eff_sub_tick:
        faster = "inconclusive"
        meaningful = False
        note = (
            f"Difference ({abs(med_a - med_b):.1f} ns) is within effective timer tick "
            f"resolution (< {min_resolvable_ns:.1f} ns)."
        )
    elif ci_low is None or ci_high is None:
        faster = "inconclusive"
        meaningful = False
        note = "Insufficient samples (n < 5) for bootstrap 95% CI."
    elif ci_low <= 1.0 <= ci_high:
        faster = "inconclusive"
        meaningful = False
        note = (
            f"95% bootstrap CI on A/B [{ci_low:.3f}x..{ci_high:.3f}x] includes 1.0x."
        )
    elif rel_effect <= eff_floor:
        faster = "inconclusive"
        meaningful = False
        note = (
            f"Relative effect ({rel_effect * 100:.1f}%) does not exceed "
            f"measured A/A noise floor ({eff_floor * 100:.1f}%)."
        )
    elif ci_high < 1.0:
        faster = "A"
        meaningful = True
        note = (
            f"Solution A is {speedup_a_over_b:.2f}x faster "
            f"(95% CI [{ci_low:.3f}x..{ci_high:.3f}x] excludes 1.0x; "
            f"effect {rel_effect * 100:.1f}% > {eff_floor * 100:.1f}% A/A floor)."
        )
    else:
        faster = "B"
        meaningful = True
        note = (
            f"Solution B is {ratio_a_over_b:.2f}x faster "
            f"(95% CI [{ci_low:.3f}x..{ci_high:.3f}x] excludes 1.0x; "
            f"effect {rel_effect * 100:.1f}% > {eff_floor * 100:.1f}% A/A floor)."
        )

    return ComparisonEntry(
        size=size,
        stratum=stratum,
        stats_a=stats_a,
        stats_b=stats_b,
        memory_a=memory_a,
        memory_b=memory_b,
        speedup_a_over_b=speedup_a_over_b,
        faster=faster,
        statistically_meaningful=meaningful,
        note=note,
        ratio_a_over_b=ratio_a_over_b,
        ci_low_a_over_b=ci_low,
        ci_high_a_over_b=ci_high,
        noise_floor=eff_floor,
        opcodes_a=opcodes_a,
        opcodes_b=opcodes_b,
    )


def compute_overall_verdict(
    comparisons: Sequence[ComparisonEntry],
    noise_floor: float,
) -> tuple[str, float | None]:
    total = len(comparisons)
    if total == 0:
        return ("inconclusive", None)

    wins_a = sum(
        1 for c in comparisons if c.statistically_meaningful and c.faster == "A"
    )
    wins_b = sum(
        1 for c in comparisons if c.statistically_meaningful and c.faster == "B"
    )
    min_majority = 2 if total == 2 else (total // 2) + 1

    if wins_a > 0 and wins_b > 0:
        if (wins_a + wins_b) >= min_majority:
            return ("mixed", None)
        return ("inconclusive", None)

    geomean_a_over_b = math.exp(
        sum(math.log(max(c.speedup_a_over_b, 1e-12)) for c in comparisons) / total
    )

    if wins_a >= min_majority and wins_b == 0:
        if geomean_a_over_b > (1.0 + noise_floor):
            return ("A", geomean_a_over_b)
        return ("inconclusive", None)

    if wins_b >= min_majority and wins_a == 0:
        inv = 1.0 / max(geomean_a_over_b, 1e-12)
        if inv > (1.0 + noise_floor):
            return ("B", geomean_a_over_b)
        return ("inconclusive", None)

    return ("inconclusive", None)


def space_scaling_conclusions(result: RunResult) -> list[str]:
    """Empirical auxiliary-space notes from per-cell tracemalloc peaks."""
    notes: list[str] = []
    strata: dict[str, list[tuple[int, float]]] = {}
    for m in result.measurements:
        if m.memory.measured:
            strata.setdefault(m.stratum, []).append((m.size, float(m.memory.peak_bytes)))
    for stratum, points in strata.items():
        points.sort(key=lambda p: p[0])
        if len(points) < 3:
            continue
        peaks = [p[1] for p in points]
        delta = max(peaks) - min(peaks)
        if delta < 1024:
            notes.append(
                f"Auxiliary space ({stratum}): peak traced allocation stayed within "
                f"{delta:,.0f} bytes across tested sizes (empirical O(1)-like; "
                "tracemalloc heap bytes only, not process RSS)."
            )
            continue
        fit = fit_complexity(points, stratum=stratum, bootstrap_iterations=0)
        if not fit.is_inconclusive:
            notes.append(
                f"Auxiliary space ({stratum}): peak traced allocation scaled closest "
                f"to {fit.classification} over tested sizes (empirical fit, "
                "tracemalloc only, not process RSS)."
            )
    return notes


def opcode_divergence_conclusions(result: RunResult) -> list[str]:
    """Flag strata where bytecode and wall-clock growth orders disagree."""
    notes: list[str] = []
    opcode_by_stratum = {sr.stratum: sr for sr in result.opcode_scaling}
    for sc in result.scaling:
        op = opcode_by_stratum.get(sc.stratum)
        if op is None or sc.is_inconclusive or op.is_inconclusive:
            continue
        if sc.classification == op.classification:
            continue
        try:
            wall_rank = _COMPLEXITY_RANK.index(sc.classification)
            op_rank = _COMPLEXITY_RANK.index(op.classification)
        except ValueError:
            continue
        if wall_rank > op_rank:
            hint = (
                "wall-clock growth exceeds Python bytecode growth, consistent with "
                "C-speed delegation or C-level work invisible to bytecode counting"
            )
        else:
            hint = (
                "bytecode growth exceeds wall-clock growth, consistent with "
                "interpreter overhead dominating measured time"
            )
        notes.append(
            f"Opcode/wall-clock divergence ({sc.stratum}): bytecode scaled as "
            f"{op.classification} while wall-clock scaled as {sc.classification} ({hint})."
        )
    return notes


def generate_run_conclusions(
    result: RunResult,
    *,
    validation_note: str | None = None,
) -> list[str]:
    conclusions: list[str] = []
    if result.validation_passed is True:
        if result.config.tier == "dataset":
            conclusions.append(
                f"Correctness validation passed across {result.cases_validated} static "
                "dataset test cases."
            )
        else:
            conclusions.append(
                f"Correctness validation passed across {result.cases_validated} deterministic "
                "test cases using config.validate."
            )
    elif result.validation_passed is None:
        if validation_note:
            conclusions.append(validation_note)
        else:
            conclusions.append(
                "No config.validate function was provided; correctness was not checked automatically."
            )

    if result.measurements:
        fastest = min(result.measurements, key=lambda m: m.timing.median_ns)
        slowest = max(result.measurements, key=lambda m: m.timing.median_ns)
        max_peak = max(m.memory.peak_bytes for m in result.measurements)
        conclusions.append(
            f"Measured median runtime ranged from {format_ns_human(fastest.timing.median_ns)} "
            f"(N={fastest.size}, {fastest.stratum}) to {format_ns_human(slowest.timing.median_ns)} "
            f"(N={slowest.size}, {slowest.stratum}); peak Python-traced allocation reached "
            f"{max_peak:,} bytes (tracemalloc only, not process RSS)."
        )

    for sc in result.scaling:
        if sc.is_inconclusive:
            conclusions.append(
                f"Scaling ({sc.stratum}): empirical fit was inconclusive ({sc.reason})."
            )
        else:
            r2_part = (
                f", R^2={sc.best_fit.r2:.3f}"
                if sc.best_fit and sc.best_fit.r2 is not None
                else ""
            )
            nrmse_part = (
                f", NRMSE={sc.best_fit.nrmse:.3f}" if sc.best_fit else ""
            )
            conclusions.append(
                f"Scaling ({sc.stratum}): observed runtimes align best with {sc.classification} "
                f"over tested sizes {sc.sizes_used[0]}..{sc.sizes_used[-1]}"
                f"{r2_part}{nrmse_part}. Empirical fit is not a formal proof."
            )

    conclusions.extend(space_scaling_conclusions(result))
    conclusions.extend(opcode_divergence_conclusions(result))

    warn_count = sum(1 for d in result.diagnostics if d.severity == "warning")
    info_count = sum(1 for d in result.diagnostics if d.severity == "info")
    if warn_count == 0 and info_count == 0:
        conclusions.append(
            "Static AST analysis found no common Python performance anti-patterns "
            "(heuristic check only; zero warnings does not prove optimality)."
        )
    else:
        conclusions.append(
            f"Static AST analysis flagged {warn_count} warning(s) and {info_count} informational "
            "note(s); inspect Section 4 for potential algorithmic or Python-overhead bottlenecks."
        )

    if result.profile.enabled:
        if result.profile.error:
            conclusions.append(
                f"Profiling did not complete ({result.profile.error}); timing measurements remain valid."
            )
        elif result.profile.hotspots:
            top = result.profile.hotspots[0]
            conclusions.append(
                f"Top profiler hotspot at N={result.profile.size} ({result.profile.stratum}): "
                f"{top.function} ({top.tottime_s:.4f}s self time, {top.ncalls} calls)."
            )

    return conclusions


def generate_compare_conclusions(
    result: CompareResult,
    *,
    dataset_note: str | None = None,
) -> list[str]:
    conclusions: list[str] = []
    diff = result.differential
    if diff.passed:
        checks: list[str] = []
        if diff.used_validator:
            checks.append("config.validate")
        if diff.used_custom_comparator:
            checks.append("config.compare_outputs")
        if result.config.tier == "dataset" and dataset_note is None:
            checks.append("static dataset cases")
        if not checks:
            checks.append("structural equality")
        conclusions.append(
            f"Differential testing passed across {diff.cases_checked} deterministic cases "
            f"({', '.join(checks)})."
        )
    if dataset_note:
        conclusions.append(dataset_note)

    meaningful_a = sum(
        1 for c in result.comparisons if c.statistically_meaningful and c.faster == "A"
    )
    meaningful_b = sum(
        1 for c in result.comparisons if c.statistically_meaningful and c.faster == "B"
    )
    inconclusive_n = sum(1 for c in result.comparisons if not c.statistically_meaningful)

    if result.overall_winner == "A" and result.overall_speedup is not None:
        conclusions.append(
            f"Overall winner: Solution A ({result.solution_a.method_name}), averaging "
            f"{result.overall_speedup:.2f}x faster (geometric mean) across {len(result.comparisons)} "
            f"size/stratum pairs ({meaningful_a} decisive, {inconclusive_n} inconclusive)."
        )
    elif result.overall_winner == "B" and result.overall_speedup is not None:
        inv = 1.0 / max(result.overall_speedup, 1e-9)
        conclusions.append(
            f"Overall winner: Solution B ({result.solution_b.method_name}), averaging "
            f"{inv:.2f}x faster (geometric mean) across {len(result.comparisons)} "
            f"size/stratum pairs ({meaningful_b} decisive, {inconclusive_n} inconclusive)."
        )
    elif result.overall_winner == "mixed":
        conclusions.append(
            f"Results are mixed across strata/sizes: Solution A led in {meaningful_a} case(s), "
            f"Solution B led in {meaningful_b} case(s), and {inconclusive_n} were statistically inconclusive."
        )
    else:
        conclusions.append(
            f"Overall comparison is statistically inconclusive across {len(result.comparisons)} "
            "size/stratum pairs (differences fell below the A/A noise floor or 95% bootstrap CIs included 1.0x)."
        )

    primary_stratum = result.config.strata[0] if result.config.strata else "default"
    sc_a = next((s for s in result.scaling_a if s.stratum == primary_stratum), None)
    sc_b = next((s for s in result.scaling_b if s.stratum == primary_stratum), None)
    if sc_a is not None and sc_b is not None:
        conclusions.append(
            f"Primary-stratum ({primary_stratum}) empirical scaling: Solution A={sc_a.classification}, "
            f"Solution B={sc_b.classification} (empirical observation only, not a mathematical proof)."
        )

    warn_a = sum(1 for d in result.diagnostics_a if d.severity == "warning")
    warn_b = sum(1 for d in result.diagnostics_b if d.severity == "warning")
    conclusions.append(
        f"Static AST diagnostics found {warn_a} warning(s) in Solution A and "
        f"{warn_b} warning(s) in Solution B (heuristic only)."
    )
    return conclusions


def append_opcode_scaling(
    target: list[ScalingResult],
    op_pts: list[tuple[int, int]],
    *,
    stratum: str,
) -> None:
    if len(op_pts) < 4:
        return
    min_op_n = min(n for n, _ in op_pts)
    max_op_n = max(n for n, _ in op_pts)
    if min_op_n > 0 and (max_op_n / min_op_n) >= 4.0:
        target.append(fit_opcode_scaling(op_pts, stratum=stratum))


def build_config_summary(
    *,
    config: LoadedConfig,
    summary_file_path: str,
    summary_config_ref: dict[str, Any] | None,
    measured_sizes: list[int],
    samples: int,
    warmup: int,
    seed: int,
    timeout: float,
) -> ConfigSummary:
    return ConfigSummary(
        file_path=summary_file_path,
        sizes=measured_sizes,
        strata=list(config.strata),
        samples=samples,
        warmup=warmup,
        seed=seed,
        timeout_s=float(timeout),
        has_validate=config.has_validate,
        has_compare_outputs=config.has_compare_outputs,
        input_type=config.input_type,
        sizes_explicit=config.sizes_explicit,
        config_ref=summary_config_ref,
        problem_id=config.problem_id,
        problem_slug=config.problem_slug,
        official_constraints=config.official_constraints,
        tier=config.tier,
        source=config.source,
    )


def build_profile_result(
    *,
    enabled: bool,
    size: int | None,
    stratum: str | None,
    data: dict[str, Any] | None = None,
    error: str | None = None,
) -> ProfileResult:
    if not enabled:
        return ProfileResult(
            enabled=False,
            size=None,
            stratum=None,
            total_time_s=0.0,
            hotspots=[],
            error=None,
        )
    if error is not None or data is None:
        return ProfileResult(
            enabled=True,
            size=size,
            stratum=stratum,
            total_time_s=0.0,
            hotspots=[],
            error=error or "Profiling failed.",
        )
    hotspots = [
        ProfileHotspot(
            function=str(h["function"]),
            filename=str(h["filename"]),
            line=int(h["line"]),
            ncalls=str(h["ncalls"]),
            tottime_s=float(h["tottime_s"]),
            cumtime_s=float(h["cumtime_s"]),
        )
        for h in data.get("hotspots", [])
    ]
    return ProfileResult(
        enabled=True,
        size=size,
        stratum=stratum,
        total_time_s=float(data.get("total_time_s", 0.0)),
        hotspots=hotspots,
        error=None,
    )
