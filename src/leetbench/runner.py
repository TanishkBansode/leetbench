from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Final, Sequence

from leetbench.analysis import DIAGNOSTICS_NOTE, analyze_ast, fit_complexity
from leetbench.discovery import (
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
    DifferentialCheckResult,
    DifferentialMismatchError,
    LeetBenchError,
    MemoryStats,
    ProfileHotspot,
    ProfileResult,
    RunResult,
    ScalingResult,
    SizeMeasurement,
    SolutionDiscoveryError,
    TimingStats,
)

MEMORY_NOTE: Final[str] = (
    "Measured via Python tracemalloc (tracks Python-level allocations only; "
    "not equivalent to total process RSS or LeetCode judge memory)."
)

_DEFAULT_CASES_PER_STRATUM: Final[int] = 3
_SRC_ROOT: Final[str] = str(Path(__file__).resolve().parent.parent)


def _validate_run_params(
    *,
    samples: int,
    warmup: int,
    seed: int,
    timeout: float,
) -> None:
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 1:
        raise ValueError(f"samples must be an integer >= 1, got {samples!r}")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError(f"warmup must be an integer >= 0, got {warmup!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(float(timeout))
        or float(timeout) <= 0.0
    ):
        raise ValueError(f"timeout must be a finite number > 0, got {timeout!r}")


def _linear_percentile(sorted_vals: list[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def _compute_timing_stats(raw_ns: Sequence[float]) -> TimingStats:
    vals = [float(x) for x in raw_ns]
    if not vals:
        raise ValueError("Cannot compute TimingStats from empty samples")
    sorted_vals = sorted(vals)
    q25 = _linear_percentile(sorted_vals, 0.25)
    median = _linear_percentile(sorted_vals, 0.50)
    q75 = _linear_percentile(sorted_vals, 0.75)
    p95 = _linear_percentile(sorted_vals, 0.95)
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
    )


def _format_ns_human(ns: float) -> str:
    if ns < 1_000.0:
        return f"{ns:.1f} ns"
    if ns < 1_000_000.0:
        return f"{ns / 1_000.0:.2f} us"
    if ns < 1_000_000_000.0:
        return f"{ns / 1_000_000.0:.2f} ms"
    return f"{ns / 1_000_000_000.0:.3f} s"


def _read_status(status_path: Path) -> dict[str, Any]:
    try:
        if status_path.exists():
            return json.loads(status_path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}


def _invoke_worker(
    req: dict[str, Any],
    *,
    work_dir: Path,
    seq_id: int,
    timeout: float,
    default_label: str,
) -> dict[str, Any]:
    req_path = work_dir / f"req_{seq_id}.json"
    res_path = work_dir / f"res_{seq_id}.json"
    status_path = work_dir / f"status_{seq_id}.json"

    req_path.write_text(json.dumps(req), encoding="utf-8")

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    pp_parts = [p for p in existing_pp.split(os.pathsep) if p]
    if _SRC_ROOT not in pp_parts:
        env["PYTHONPATH"] = (
            f"{_SRC_ROOT}{os.pathsep}{existing_pp}" if existing_pp else _SRC_ROOT
        )

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "leetbench._worker",
            str(req_path),
            str(res_path),
            str(status_path),
        ],
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )

    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            proc.communicate(timeout=2.0)
        except Exception:
            proc.wait()

        status = _read_status(status_path)
        stage = str(status.get("stage", "")).strip()
        if not stage or stage == "init":
            attributed_label = default_label
        else:
            attributed_label = stage
        attributed_size = int(status.get("size", req.get("size", 0)))
        attributed_stratum = str(status.get("stratum", req.get("stratum", "")))
        raise BenchmarkTimeoutError(
            solution_label=attributed_label,
            size=attributed_size,
            stratum=attributed_stratum,
            timeout_s=timeout,
        ) from exc

    if not res_path.exists():
        detail = (stderr or stdout or "").strip()
        if not detail:
            detail = f"Worker exited with return code {proc.returncode} without producing output."
        raise BenchmarkRuntimeError(
            solution_label=default_label,
            size=int(req.get("size", 0)),
            stratum=str(req.get("stratum", "")),
            traceback_text=detail,
        )

    try:
        data = json.loads(res_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise BenchmarkRuntimeError(
            solution_label=default_label,
            size=int(req.get("size", 0)),
            stratum=str(req.get("stratum", "")),
            traceback_text=f"Corrupt worker result JSON: {exc}",
        ) from exc

    if not data.get("ok", False):
        err_type = data.get("error_type", "BenchmarkRuntimeError")
        msg = str(data.get("message", "Unknown worker error"))
        if err_type == "ConfigValidationError":
            raise ConfigValidationError(msg)
        if err_type == "SolutionDiscoveryError":
            raise SolutionDiscoveryError(msg)
        if err_type == "DifferentialMismatchError":
            m = data.get("mismatch") or {}
            detail_lines = [msg]
            if m:
                detail_lines.append(
                    f"  case={m.get('case_index')} seed={m.get('seed')} "
                    f"inputs={m.get('inputs_repr')}"
                )
                if m.get("output_a_repr") != "":
                    detail_lines.append(f"  output_a={m.get('output_a_repr')}")
                if m.get("output_b_repr") != "":
                    detail_lines.append(f"  output_b={m.get('output_b_repr')}")
            raise DifferentialMismatchError("\n".join(detail_lines))
        raise BenchmarkRuntimeError(
            solution_label=str(data.get("solution_label", default_label)),
            size=int(data.get("size", req.get("size", 0))),
            stratum=str(data.get("stratum", req.get("stratum", ""))),
            traceback_text=str(data.get("traceback_text", "")),
        )

    return data


def _build_profile_result(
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


def _run_profiling_nonfatal(
    *,
    solution_path: str,
    method: str | None,
    config_path: str,
    size: int,
    stratum: str,
    seed: int,
    timeout: float,
    work_dir: Path,
    seq_id: int,
    solution_label: str,
) -> ProfileResult:
    try:
        data = _invoke_worker(
            {
                "mode": "profile_single",
                "solution_path": solution_path,
                "method": method,
                "config_path": config_path,
                "size": size,
                "stratum": stratum,
                "seed": seed,
                "solution_label": solution_label,
            },
            work_dir=work_dir,
            seq_id=seq_id,
            timeout=timeout,
            default_label=solution_label,
        )
        return _build_profile_result(
            enabled=True,
            size=size,
            stratum=stratum,
            data=data,
        )
    except LeetBenchError as exc:
        return _build_profile_result(
            enabled=True,
            size=size,
            stratum=stratum,
            error=str(exc),
        )


def _build_comparison_entry(
    *,
    size: int,
    stratum: str,
    stats_a: TimingStats,
    stats_b: TimingStats,
    memory_a: MemoryStats,
    memory_b: MemoryStats,
) -> ComparisonEntry:
    med_a = stats_a.median_ns
    med_b = stats_b.median_ns
    speedup_a_over_b = med_b / max(med_a, 1e-9)

    abs_diff = abs(med_a - med_b)
    min_med = min(med_a, med_b)
    if min_med > 0.0:
        rel_diff = abs_diff / min_med
    else:
        rel_diff = 0.0 if abs_diff == 0.0 else float("inf")

    iqrs_overlap = min(stats_a.q75_ns, stats_b.q75_ns) >= max(
        stats_a.q25_ns, stats_b.q25_ns
    )

    if abs_diff < 500.0:
        faster = "inconclusive"
        meaningful = False
        note = (
            f"Difference ({abs_diff:.1f} ns) is below the 500 ns sub-microsecond "
            "timer-quantization noise floor."
        )
    elif rel_diff < 0.05:
        faster = "inconclusive"
        meaningful = False
        note = (
            f"Relative median difference ({rel_diff * 100:.1f}%) is under 5%; "
            "treated as statistically inconclusive."
        )
    elif iqrs_overlap:
        faster = "inconclusive"
        meaningful = False
        note = (
            "Interquartile ranges (Q25..Q75) of A and B overlap; "
            "difference is within run-to-run variability."
        )
    elif abs_diff < 1000.0 and rel_diff < 0.15:
        faster = "inconclusive"
        meaningful = False
        note = (
            f"Sub-microsecond difference ({abs_diff:.1f} ns, {rel_diff * 100:.1f}%) "
            "does not meet the >= 15% threshold."
        )
    else:
        meaningful = True
        if med_a < med_b:
            faster = "A"
            note = (
                f"Solution A is {speedup_a_over_b:.2f}x faster "
                f"(non-overlapping IQRs, {rel_diff * 100:.1f}% difference)."
            )
        else:
            faster = "B"
            b_over_a = med_a / max(med_b, 1e-9)
            note = (
                f"Solution B is {b_over_a:.2f}x faster "
                f"(non-overlapping IQRs, {rel_diff * 100:.1f}% difference)."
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
    )


def _generate_run_conclusions(result: RunResult) -> list[str]:
    conclusions: list[str] = []
    if result.validation_passed is True:
        conclusions.append(
            f"Correctness validation passed across {result.cases_validated} deterministic "
            "test cases using config.validate."
        )
    elif result.validation_passed is None:
        conclusions.append(
            "No config.validate function was provided; correctness was not checked automatically."
        )

    if result.measurements:
        fastest = min(result.measurements, key=lambda m: m.timing.median_ns)
        slowest = max(result.measurements, key=lambda m: m.timing.median_ns)
        max_peak = max(m.memory.peak_bytes for m in result.measurements)
        conclusions.append(
            f"Measured median runtime ranged from {_format_ns_human(fastest.timing.median_ns)} "
            f"(N={fastest.size}, {fastest.stratum}) to {_format_ns_human(slowest.timing.median_ns)} "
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


def _generate_compare_conclusions(result: CompareResult) -> list[str]:
    conclusions: list[str] = []
    diff = result.differential
    if diff.passed:
        checks: list[str] = []
        if diff.used_validator:
            checks.append("config.validate")
        if diff.used_custom_comparator:
            checks.append("config.compare_outputs")
        if not checks:
            checks.append("structural equality")
        conclusions.append(
            f"Differential testing passed across {diff.cases_checked} deterministic cases "
            f"({', '.join(checks)})."
        )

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
            "size/stratum pairs (differences fell below noise thresholds or IQRs overlapped)."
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


def run_benchmark(
    solution_path: str | Path,
    config_path: str | Path,
    *,
    method: str | None = None,
    samples: int = 15,
    warmup: int = 3,
    seed: int = 42,
    timeout: float = 10.0,
    strata: Sequence[str] | None = None,
    profile: bool = True,
) -> RunResult:
    """Run correctness validation, timing, memory, scaling, AST diagnostics, and profiling."""
    _validate_run_params(samples=samples, warmup=warmup, seed=seed, timeout=timeout)

    sol = load_solution(solution_path, method=method)
    config = load_config(config_path, strata=strata)
    validate_generator_compatibility(sol.info, config, seed=seed)

    measurements: list[SizeMeasurement] = []
    cases_validated = 0
    validation_passed: bool | None = None

    with tempfile.TemporaryDirectory(prefix="leetbench_run_") as tmp_dir_str:
        work_dir = Path(tmp_dir_str)
        seq_id = 0

        if config.has_validate:
            for stratum in config.strata:
                for size in config.sizes:
                    seq_id += 1
                    res = _invoke_worker(
                        {
                            "mode": "validate_single",
                            "solution_path": sol.info.file_path,
                            "method": sol.info.method_name,
                            "config_path": config.file_path,
                            "size": size,
                            "stratum": stratum,
                            "seed": seed,
                            "cases_per_stratum": _DEFAULT_CASES_PER_STRATUM,
                            "solution_label": "solution",
                        },
                        work_dir=work_dir,
                        seq_id=seq_id,
                        timeout=float(timeout),
                        default_label="solution",
                    )
                    cases_validated += int(res.get("cases_validated", 0))
            validation_passed = True

        for stratum in config.strata:
            for size in config.sizes:
                seq_id += 1
                res = _invoke_worker(
                    {
                        "mode": "measure_single",
                        "solution_path": sol.info.file_path,
                        "method": sol.info.method_name,
                        "config_path": config.file_path,
                        "size": size,
                        "stratum": stratum,
                        "samples": samples,
                        "warmup": warmup,
                        "seed": seed,
                        "solution_label": "solution",
                    },
                    work_dir=work_dir,
                    seq_id=seq_id,
                    timeout=float(timeout),
                    default_label="solution",
                )
                timing = _compute_timing_stats(res["raw_ns"])
                memory = MemoryStats(
                    measured=True,
                    current_bytes=int(res["current_bytes"]),
                    peak_bytes=int(res["peak_bytes"]),
                    note=MEMORY_NOTE,
                )
                measurements.append(
                    SizeMeasurement(
                        size=size,
                        stratum=stratum,
                        timing=timing,
                        memory=memory,
                    )
                )

        if profile:
            seq_id += 1
            profile_result = _run_profiling_nonfatal(
                solution_path=sol.info.file_path,
                method=sol.info.method_name,
                config_path=config.file_path,
                size=config.sizes[-1],
                stratum=config.strata[0],
                seed=seed,
                timeout=float(timeout),
                work_dir=work_dir,
                seq_id=seq_id,
                solution_label="solution",
            )
        else:
            profile_result = _build_profile_result(
                enabled=False, size=None, stratum=None
            )

    scaling: list[ScalingResult] = []
    for stratum in config.strata:
        stratum_rows = [m for m in measurements if m.stratum == stratum]
        pts = [(m.size, m.timing.median_ns) for m in stratum_rows]
        iqrs = [m.timing.iqr_ns for m in stratum_rows]
        scaling.append(fit_complexity(pts, stratum=stratum, iqrs_ns=iqrs))

    diagnostics = analyze_ast(sol.info.file_path)

    cfg_summary = ConfigSummary(
        file_path=config.file_path,
        sizes=list(config.sizes),
        strata=list(config.strata),
        samples=samples,
        warmup=warmup,
        seed=seed,
        timeout_s=float(timeout),
        has_validate=config.has_validate,
        has_compare_outputs=config.has_compare_outputs,
        input_type=config.input_type,
    )

    result = RunResult(
        solution=sol.info,
        config=cfg_summary,
        validation_passed=validation_passed,
        cases_validated=cases_validated,
        measurements=measurements,
        scaling=scaling,
        diagnostics=diagnostics,
        diagnostics_note=DIAGNOSTICS_NOTE,
        profile=profile_result,
        conclusions=[],
    )
    result.conclusions = _generate_run_conclusions(result)
    return result


def compare_solutions(
    solution_a_path: str | Path,
    solution_b_path: str | Path,
    config_path: str | Path,
    *,
    method: str | None = None,
    method_a: str | None = None,
    method_b: str | None = None,
    samples: int = 15,
    warmup: int = 3,
    seed: int = 42,
    timeout: float = 10.0,
    strata: Sequence[str] | None = None,
    profile: bool = True,
) -> CompareResult:
    """Differential-test and benchmark two LeetCode solutions head-to-head."""
    _validate_run_params(samples=samples, warmup=warmup, seed=seed, timeout=timeout)

    eff_method_a = method_a if method_a is not None else method
    eff_method_b = method_b if method_b is not None else method

    sol_a = load_solution(solution_a_path, method=eff_method_a)
    sol_b = load_solution(solution_b_path, method=eff_method_b)
    config = load_config(config_path, strata=strata)
    validate_generator_compatibility(sol_a.info, config, seed=seed)
    validate_generator_compatibility(sol_b.info, config, seed=seed)

    cases_checked = 0
    comparisons: list[ComparisonEntry] = []

    with tempfile.TemporaryDirectory(prefix="leetbench_cmp_") as tmp_dir_str:
        work_dir = Path(tmp_dir_str)
        seq_id = 0

        for stratum in config.strata:
            for size in config.sizes:
                seq_id += 1
                diff_res = _invoke_worker(
                    {
                        "mode": "differential_pair",
                        "solution_a_path": sol_a.info.file_path,
                        "solution_b_path": sol_b.info.file_path,
                        "method_a": sol_a.info.method_name,
                        "method_b": sol_b.info.method_name,
                        "config_path": config.file_path,
                        "size": size,
                        "stratum": stratum,
                        "seed": seed,
                        "cases_per_stratum": _DEFAULT_CASES_PER_STRATUM,
                    },
                    work_dir=work_dir,
                    seq_id=seq_id,
                    timeout=float(timeout),
                    default_label="solution_a",
                )
                cases_checked += int(diff_res.get("cases_checked", 0))

        for stratum in config.strata:
            for size in config.sizes:
                seq_id += 1
                cmp_res = _invoke_worker(
                    {
                        "mode": "compare_pair",
                        "solution_a_path": sol_a.info.file_path,
                        "solution_b_path": sol_b.info.file_path,
                        "method_a": sol_a.info.method_name,
                        "method_b": sol_b.info.method_name,
                        "config_path": config.file_path,
                        "size": size,
                        "stratum": stratum,
                        "samples": samples,
                        "warmup": warmup,
                        "seed": seed,
                    },
                    work_dir=work_dir,
                    seq_id=seq_id,
                    timeout=float(timeout),
                    default_label="solution_a",
                )
                stats_a = _compute_timing_stats(cmp_res["raw_a_ns"])
                stats_b = _compute_timing_stats(cmp_res["raw_b_ns"])
                mem_a_raw = cmp_res["mem_a"]
                mem_b_raw = cmp_res["mem_b"]
                memory_a = MemoryStats(
                    measured=True,
                    current_bytes=int(mem_a_raw["current_bytes"]),
                    peak_bytes=int(mem_a_raw["peak_bytes"]),
                    note=MEMORY_NOTE,
                )
                memory_b = MemoryStats(
                    measured=True,
                    current_bytes=int(mem_b_raw["current_bytes"]),
                    peak_bytes=int(mem_b_raw["peak_bytes"]),
                    note=MEMORY_NOTE,
                )
                comparisons.append(
                    _build_comparison_entry(
                        size=size,
                        stratum=stratum,
                        stats_a=stats_a,
                        stats_b=stats_b,
                        memory_a=memory_a,
                        memory_b=memory_b,
                    )
                )

        if profile:
            prof_size = config.sizes[-1]
            prof_stratum = config.strata[0]
            seq_id += 1
            profile_a = _run_profiling_nonfatal(
                solution_path=sol_a.info.file_path,
                method=sol_a.info.method_name,
                config_path=config.file_path,
                size=prof_size,
                stratum=prof_stratum,
                seed=seed,
                timeout=float(timeout),
                work_dir=work_dir,
                seq_id=seq_id,
                solution_label="solution_a",
            )
            seq_id += 1
            profile_b = _run_profiling_nonfatal(
                solution_path=sol_b.info.file_path,
                method=sol_b.info.method_name,
                config_path=config.file_path,
                size=prof_size,
                stratum=prof_stratum,
                seed=seed,
                timeout=float(timeout),
                work_dir=work_dir,
                seq_id=seq_id,
                solution_label="solution_b",
            )
        else:
            profile_a = _build_profile_result(
                enabled=False, size=None, stratum=None
            )
            profile_b = _build_profile_result(
                enabled=False, size=None, stratum=None
            )

    scaling_a: list[ScalingResult] = []
    scaling_b: list[ScalingResult] = []
    for stratum in config.strata:
        rows = [c for c in comparisons if c.stratum == stratum]
        pts_a = [(c.size, c.stats_a.median_ns) for c in rows]
        iqrs_a = [c.stats_a.iqr_ns for c in rows]
        pts_b = [(c.size, c.stats_b.median_ns) for c in rows]
        iqrs_b = [c.stats_b.iqr_ns for c in rows]
        scaling_a.append(fit_complexity(pts_a, stratum=stratum, iqrs_ns=iqrs_a))
        scaling_b.append(fit_complexity(pts_b, stratum=stratum, iqrs_ns=iqrs_b))

    diagnostics_a = analyze_ast(sol_a.info.file_path)
    diagnostics_b = analyze_ast(sol_b.info.file_path)

    meaningful_sides = {
        c.faster
        for c in comparisons
        if c.statistically_meaningful and c.faster in ("A", "B")
    }
    if not meaningful_sides:
        overall_winner = "inconclusive"
    elif meaningful_sides == {"A"}:
        overall_winner = "A"
    elif meaningful_sides == {"B"}:
        overall_winner = "B"
    else:
        overall_winner = "mixed"

    overall_speedup: float | None
    if overall_winner in ("A", "B") and comparisons:
        log_sum = sum(
            math.log(max(c.speedup_a_over_b, 1e-12)) for c in comparisons
        )
        overall_speedup = math.exp(log_sum / len(comparisons))
    else:
        overall_speedup = None

    differential = DifferentialCheckResult(
        passed=True,
        cases_checked=cases_checked,
        used_custom_comparator=config.has_compare_outputs,
        used_validator=config.has_validate,
        mismatch=None,
    )

    cfg_summary = ConfigSummary(
        file_path=config.file_path,
        sizes=list(config.sizes),
        strata=list(config.strata),
        samples=samples,
        warmup=warmup,
        seed=seed,
        timeout_s=float(timeout),
        has_validate=config.has_validate,
        has_compare_outputs=config.has_compare_outputs,
        input_type=config.input_type,
    )

    result = CompareResult(
        solution_a=sol_a.info,
        solution_b=sol_b.info,
        config=cfg_summary,
        differential=differential,
        comparisons=comparisons,
        scaling_a=scaling_a,
        scaling_b=scaling_b,
        diagnostics_a=diagnostics_a,
        diagnostics_b=diagnostics_b,
        diagnostics_note=DIAGNOSTICS_NOTE,
        profile_a=profile_a,
        profile_b=profile_b,
        overall_winner=overall_winner,
        overall_speedup=overall_speedup,
        conclusions=[],
    )
    result.conclusions = _generate_compare_conclusions(result)
    return result
