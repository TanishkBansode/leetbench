from __future__ import annotations

import contextlib
import gc
import io
import json
import math
import os
import random
import shutil
import statistics
import sys
import tempfile
import time
import traceback
import tracemalloc
from pathlib import Path
from typing import Any, Callable, Sequence

from leetbench.analysis import (
    DIAGNOSTICS_NOTE,
    OPCODE_NOTE,
    analyze_ast_source,
    fit_complexity,
)
from leetbench.bench_core import (
    WorkerMismatchError,
    WorkerRuntimeError,
    measure_memory_single,
    measure_timer_resolution_ns,
    run_compare_pair_core,
    run_differential_pair_core,
    run_measure_single_core,
    run_opcodes_single_core,
    run_profile_single_core,
    run_validate_dataset_core,
    run_validate_single_core,
)
from leetbench.discovery import (
    _apply_unordered_to_loaded,
    _validate_sizes_seq,
    _validate_strata_override,
    clear_loaded_module_cache,
    load_config,
    load_config_ref,
    load_solution,
    validate_generator_compatibility,
)
from leetbench.generators import DEFAULT_STRATA
from leetbench.models import (
    CompareResult,
    ComparisonEntry,
    ConfigValidationError,
    DifferentialCheckResult,
    LoadedConfig,
    MemoryStats,
    OpcodeStats,
    ProfileResult,
    RunResult,
    ScalingResult,
    SizeMeasurement,
    SolutionDiscoveryError,
)
from leetbench.problems import resolve_problem_ref
from leetbench.problems.spec import _select_unordered_comparator
from leetbench.reporting import (
    format_compare_report,
    format_run_report,
    to_json_dict,
)
from leetbench.stats import (
    _DEFAULT_CASES_PER_STRATUM,
    MEMORY_NOTE,
    append_opcode_scaling,
    bootstrap_ratio_ci,
    build_comparison_entry,
    build_config_summary,
    build_profile_result,
    compute_overall_verdict,
    compute_timing_stats,
    exceeded_adaptive_budget,
    generate_compare_conclusions,
    generate_run_conclusions,
)

ProgressCB = Callable[[dict[str, Any]], None]

_MAX_ERROR_TEXT_BYTES = 65_536
_TRUNCATION_SUFFIX = "\n... [truncated]"
_BROWSER_MAX_REPS = 8192
_BROWSER_MAX_PREP_NS_PER_SAMPLE = 40_000_000.0


class _DiscardingWriter(io.TextIOBase):
    """O(1)-memory sink for captured user stdout/stderr."""

    def write(self, s: str) -> int:
        return len(s)

    def flush(self) -> None:
        return None


def _truncate_error_text(text: str, limit: int = _MAX_ERROR_TEXT_BYTES) -> str:
    if len(text) * 4 <= limit:
        return text
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= limit:
        return text
    return encoded[:limit].decode("utf-8", errors="ignore") + _TRUNCATION_SUFFIX


def _truncate_mismatch(mismatch: dict[str, Any] | None) -> dict[str, Any] | None:
    if mismatch is None:
        return None
    out = dict(mismatch)
    for key in (
        "reason",
        "inputs_repr",
        "output_a_repr",
        "output_b_repr",
        "expected_repr",
        "actual_repr",
    ):
        val = out.get(key)
        if isinstance(val, str):
            out[key] = _truncate_error_text(val)
    return out


def _emit_progress(
    progress_cb: ProgressCB | None,
    *,
    stage: str,
    message: str,
    size: int | None = None,
    stratum: str | None = None,
    percent: float | None = None,
) -> None:
    if progress_cb is None:
        return
    event: dict[str, Any] = {"stage": stage, "message": message}
    if size is not None:
        event["size"] = int(size)
    if stratum is not None:
        event["stratum"] = str(stratum)
    if percent is not None:
        event["percent"] = round(float(percent), 2)
    progress_cb(event)


def _get_browser_env_telemetry() -> tuple[bool, int]:
    """Read crossOriginIsolated and WASM linear heap size when running in Pyodide."""
    cross_origin_isolated = False
    wasm_heap_bytes = 0
    try:
        import js  # type: ignore[import-not-found]

        cross_origin_isolated = bool(getattr(js, "crossOriginIsolated", False))
        heap = getattr(js, "HEAP8", None)
        if heap is not None and hasattr(heap, "byteLength"):
            wasm_heap_bytes = int(heap.byteLength)
    except Exception:
        pass
    if wasm_heap_bytes == 0:
        try:
            import pyodide_js  # type: ignore[import-not-found]

            mod = getattr(pyodide_js, "_module", None)
            heap = getattr(mod, "HEAP8", None) if mod is not None else None
            if heap is not None and hasattr(heap, "byteLength"):
                wasm_heap_bytes = int(heap.byteLength)
        except Exception:
            pass
    return cross_origin_isolated, wasm_heap_bytes


def _validate_browser_run_params(
    *,
    samples: Any,
    warmup: Any,
    seed: Any,
    timeout_s: Any,
    recursion_limit: Any,
) -> tuple[int, int, int, float, int | None]:
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 1:
        raise ConfigValidationError(f"samples must be an integer >= 1, got {samples!r}")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ConfigValidationError(f"warmup must be an integer >= 0, got {warmup!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ConfigValidationError(f"seed must be an integer, got {seed!r}")
    if (
        isinstance(timeout_s, bool)
        or not isinstance(timeout_s, (int, float))
        or not math.isfinite(float(timeout_s))
        or float(timeout_s) <= 0.0
    ):
        raise ConfigValidationError(f"timeoutS must be a finite number > 0, got {timeout_s!r}")
    if recursion_limit is not None and (
        isinstance(recursion_limit, bool)
        or not isinstance(recursion_limit, int)
        or recursion_limit < 50
    ):
        raise ConfigValidationError(
            f"recursionLimit must be an integer >= 50, got {recursion_limit!r}"
        )
    return int(samples), int(warmup), int(seed), float(timeout_s), recursion_limit


def _validate_browser_sizes(config: LoadedConfig) -> None:
    seen: set[int] = set()
    for s in config.sizes:
        if isinstance(s, bool) or not isinstance(s, int) or s <= 0:
            raise ConfigValidationError(
                f"Invalid size {s!r}: all sizes must be strictly positive integers"
            )
        if s in seen:
            raise ConfigValidationError(
                f"Duplicate size {s}: sizes must be unique"
            )
        if s < config.min_n:
            raise ConfigValidationError(
                f"Size {s} is below minimum problem size min_n={config.min_n}"
            )
        seen.add(s)


@contextlib.contextmanager
def _guard_tier2_runtime_fetch():
    """Raise a clear ConfigValidationError if custom config.py tries to fetch Tier-2 presets."""
    import leetbench.problems._index as prob_index

    orig_load_ds = prob_index._load_dataset_spec
    orig_ensure_cat = prob_index._ensure_dataset_catalog

    def _blocked_load_dataset_spec(meta: Any, **kwargs: Any) -> Any:
        raise ConfigValidationError(
            f"Tier-2 dataset preset {getattr(meta, 'slug', '<dataset>')!r} cannot be "
            "fetched at runtime inside custom config.py in browser mode. Select the "
            "problem from the Tier-2 Problem Browser or export it via 'Customize in config.py'."
        )

    def _guarded_ensure_catalog() -> Any:
        try:
            return orig_ensure_cat()
        except FileNotFoundError as exc:
            raise ConfigValidationError(
                "Tier-2 dataset catalog is not bundled in browser runtime. Select Tier-2 "
                "problems from the Tier-2 Problem Browser or export via 'Customize in config.py'."
            ) from exc

    prob_index._load_dataset_spec = _blocked_load_dataset_spec  # type: ignore[assignment]
    prob_index._ensure_dataset_catalog = _guarded_ensure_catalog  # type: ignore[assignment]
    try:
        yield
    finally:
        prob_index._load_dataset_spec = orig_load_ds  # type: ignore[assignment]
        prob_index._ensure_dataset_catalog = orig_ensure_cat  # type: ignore[assignment]


def _build_tier2_loaded_config(
    chunk: dict[str, Any],
    *,
    sizes: Sequence[int] | None,
    strata: Sequence[str] | None,
    unordered: bool,
) -> LoadedConfig:
    if not isinstance(chunk, dict):
        raise ConfigValidationError("Tier-2 source requires a 'chunk' dictionary")
    slug = str(chunk.get("slug") or "").strip()
    if not slug:
        raise ConfigValidationError("Tier-2 chunk is missing 'slug'")
    if not chunk.get("supported", True) or chunk.get("schema") is None:
        reason = chunk.get("unsupported_reason") or (
            f"Problem {slug!r} is not supported by DatasetGenerator. "
            "Use a Tier-3 template or custom config.py."
        )
        raise ConfigValidationError(str(reason))

    from leetbench.datasets.spec import DatasetGenerator

    schema = chunk["schema"]
    if not isinstance(schema, dict):
        raise ConfigValidationError(f"Invalid schema in Tier-2 chunk for {slug!r}")
    generator = DatasetGenerator(schema=schema)

    param_specs = schema.get("param_specs", [])
    norm_types = tuple(str(sp.get("type", "")) for sp in param_specs) or tuple(
        str(x) for x in chunk.get("param_types", ())
    )
    min_n = int(schema.get("min_n", 1))
    default_sizes = [int(x) for x in schema.get("default_sizes", (25, 65, 160, 400))]
    declared_strata = [str(s) for s in (chunk.get("strata") or DEFAULT_STRATA)]

    if sizes is not None:
        final_sizes = _validate_sizes_seq(
            sizes, min_n=min_n, label=f"sizes ({slug!r})"
        )
    else:
        final_sizes = _validate_sizes_seq(
            default_sizes, min_n=min_n, label=f"default_sizes ({slug!r})"
        )

    if strata is not None:
        final_strata = _validate_strata_override(
            strata,
            declared_strata=declared_strata,
            generate_arity=3,
            source_desc=f"tier2:{slug}",
        )
    else:
        final_strata = declared_strata

    return_type = str(chunk.get("return_type") or "Any")
    input_type = ", ".join(norm_types) if norm_types else "dataset"
    cmp_fn = (
        _select_unordered_comparator(
            return_type, input_type=input_type, slug=slug
        )
        if unordered
        else None
    )

    raw_cases = chunk.get("cases")
    dataset_cases: tuple[dict[str, Any], ...] | None = None
    if isinstance(raw_cases, list) and raw_cases:
        dataset_cases = tuple(raw_cases)
    elif chunk.get("has_cases"):
        dataset_cases = ()

    pid_raw = chunk.get("id")
    problem_id = int(pid_raw) if isinstance(pid_raw, int) and not isinstance(pid_raw, bool) else None

    cfg_ref: dict[str, Any] = {
        "kind": "preset",
        "problem": slug,
        "sizes": list(final_sizes),
        "strata": list(final_strata),
    }
    if unordered:
        cfg_ref["unordered"] = True

    return LoadedConfig(
        file_path=f"<preset:{slug}>",
        sizes=final_sizes,
        strata=final_strata,
        generate_arity=3,
        has_validate=False,
        has_compare_outputs=cmp_fn is not None,
        input_type=input_type,
        generate_fn=generator,
        validate_fn=None,
        compare_outputs_fn=cmp_fn,
        sizes_explicit=True,
        config_ref=cfg_ref,
        problem_id=problem_id,
        problem_slug=slug,
        official_constraints={
            "source": "newfacade/LeetCodeDataset",
            "split": chunk.get("split"),
            "case_count": chunk.get("total_case_count"),
        },
        min_n=min_n,
        official_max_n=None,
        dataset_cases=dataset_cases,
        unordered=bool(unordered),
        tier="dataset",
        source="newfacade/LeetCodeDataset",
        param_types=norm_types,
        return_type=return_type,
    )


def _resolve_browser_config(
    source: dict[str, Any],
    *,
    work_dir: Path,
    sizes: Sequence[int] | None,
    strata: Sequence[str] | None,
    unordered: bool,
) -> tuple[LoadedConfig, str, dict[str, Any] | None]:
    if not isinstance(source, dict):
        raise ConfigValidationError("Payload 'source' must be an object")
    kind = source.get("kind")

    if kind == "tier1":
        slug = source.get("slug")
        if not isinstance(slug, str) or not slug.strip():
            raise ConfigValidationError("Tier-1 source requires a non-empty 'slug'")
        meta = resolve_problem_ref(slug)
        if meta.tier != "curated":
            raise ConfigValidationError(
                f"Problem {slug!r} is not a Tier-1 curated preset; use Tier-2 source."
            )
        loaded = load_config_ref(
            {"kind": "preset", "problem": meta.slug},
            sizes=sizes,
            strata=strata,
            include_cases=False,
            unordered=True if unordered else None,
            offline=True,
        )
        return loaded, loaded.file_path, loaded.config_ref

    if kind == "tier2":
        chunk = source.get("chunk")
        loaded = _build_tier2_loaded_config(
            chunk,  # type: ignore[arg-type]
            sizes=sizes,
            strata=strata,
            unordered=unordered,
        )
        return loaded, loaded.file_path, loaded.config_ref

    if kind == "template":
        name = source.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ConfigValidationError("Template source requires a non-empty 'name'")
        loaded = load_config_ref(
            {"kind": "template", "template": name, "unordered": bool(unordered)},
            sizes=sizes,
            strata=strata,
        )
        return loaded, loaded.file_path, loaded.config_ref

    if kind == "custom":
        config_code = (
            source.get("configCode")
            if "configCode" in source
            else source.get("config_code")
        )
        if not isinstance(config_code, str) or not config_code.strip():
            raise ConfigValidationError(
                "Custom source requires non-empty 'configCode'"
            )
        cfg_path = work_dir / "config.py"
        cfg_path.write_text(config_code, encoding="utf-8")
        loaded = load_config(cfg_path, sizes=sizes, strata=strata)
        if unordered:
            loaded = _apply_unordered_to_loaded(loaded, True)
            if loaded.config_ref is not None:
                loaded.config_ref = {**loaded.config_ref, "unordered": True}
        return loaded, loaded.file_path, loaded.config_ref

    raise ConfigValidationError(
        f"Unsupported source kind {kind!r}; expected 'tier1', 'tier2', 'template', or 'custom'"
    )


def _measure_memory_nonfatal(
    sol: Any,
    config: LoadedConfig,
    *,
    size: int,
    stratum: str,
    seed: int,
    label: str,
    status_cb: Callable[[str, int, str], None],
) -> MemoryStats:
    from leetbench.bench_core import derive_case_seed, generate_case_args

    try:
        case_seed_0 = derive_case_seed(seed, size, stratum, 0)
        base_args_0 = generate_case_args(
            config, size, stratum, case_seed_0, [sol.info], status_cb=status_cb
        )
        cur_b, peak_b = measure_memory_single(
            sol,
            base_args_0,
            label=label,
            size=size,
            stratum=stratum,
            status_cb=status_cb,
        )
        return MemoryStats(
            measured=True,
            current_bytes=cur_b,
            peak_bytes=peak_b,
            note=MEMORY_NOTE,
        )
    except Exception as exc:
        if tracemalloc.is_tracing():
            with contextlib.suppress(Exception):
                tracemalloc.stop()
        return MemoryStats(
            measured=False,
            current_bytes=0,
            peak_bytes=0,
            note=f"tracemalloc unavailable/skipped in browser runtime: {type(exc).__name__}: {exc}",
        )


def _run_opcodes_nonfatal_browser(
    sol: Any,
    config: LoadedConfig,
    *,
    size: int,
    stratum: str,
    seed: int,
    timeout_s: float,
    median_ns: float,
    label: str,
    status_cb: Callable[[str, int, str], None],
) -> OpcodeStats:
    max_opcode_ns = min(5_000_000.0, (timeout_s * 0.25 / 360.0) * 1e9)
    if median_ns > max_opcode_ns:
        return OpcodeStats(
            measured=False,
            opcodes=None,
            agreed=False,
            note="Skipped opcode pass: runtime exceeded safe WASM opcode budget.",
        )
    try:
        res = run_opcodes_single_core(
            sol,
            config,
            size=size,
            stratum=stratum,
            seed=seed,
            label=label,
            status_cb=status_cb,
        )
    except Exception as exc:
        return OpcodeStats(
            measured=False,
            opcodes=None,
            agreed=False,
            note=f"Skipped opcode pass ({type(exc).__name__}): {exc}",
        )

    agreed = bool(res.get("agreed", False))
    run1 = res.get("run1_opcodes")
    run2 = res.get("run2_opcodes")
    raw_opcodes = res.get("opcodes")
    opcodes = int(raw_opcodes) if (agreed and raw_opcodes is not None) else None
    note = (
        OPCODE_NOTE
        if agreed
        else "Opcode counts disagreed across two traced runs; omitted from scaling."
    )
    return OpcodeStats(
        measured=True,
        opcodes=opcodes,
        run1_opcodes=int(run1) if run1 is not None else None,
        run2_opcodes=int(run2) if run2 is not None else None,
        agreed=agreed,
        note=note,
    )


def _run_profile_nonfatal_browser(
    sol: Any,
    config: LoadedConfig,
    *,
    size: int,
    stratum: str,
    seed: int,
    label: str,
    status_cb: Callable[[str, int, str], None],
) -> ProfileResult:
    try:
        data = run_profile_single_core(
            sol,
            config,
            size=size,
            stratum=stratum,
            seed=seed,
            label=label,
            status_cb=status_cb,
        )
        return build_profile_result(
            enabled=True,
            size=size,
            stratum=stratum,
            data=data,
        )
    except Exception as exc:
        return build_profile_result(
            enabled=True,
            size=size,
            stratum=stratum,
            error=str(exc),
        )


def _measure_aa_noise_floor_browser(
    sol_a: Any,
    config: LoadedConfig,
    *,
    size: int,
    stratum: str,
    samples: int,
    warmup: int,
    seed: int,
    target_batch_ns: float,
    early_exit_ns: float,
    tick_ns: float,
    status_cb: Callable[[str, int, str], None],
) -> float:
    try:
        aa_res = run_compare_pair_core(
            sol_a,
            sol_a,
            config,
            size=size,
            stratum=stratum,
            samples=max(samples, 10),
            warmup=warmup,
            seed=seed + 1009,
            status_cb=status_cb,
            target_batch_ns=target_batch_ns,
            early_exit_ns=early_exit_ns,
            max_reps=_BROWSER_MAX_REPS,
            max_prep_ns_per_sample=_BROWSER_MAX_PREP_NS_PER_SAMPLE,
            tick_ns=tick_ns,
            measure_memory=False,
        )
        raw_aa1 = [float(x) for x in aa_res["raw_a_ns"]]
        raw_aa2 = [float(x) for x in aa_res["raw_b_ns"]]
        if not raw_aa1 or not raw_aa2:
            return 0.05
        eff_tick_a = tick_ns / max(int(aa_res.get("inner_reps_a") or 1), 1)
        eff_tick_b = tick_ns / max(int(aa_res.get("inner_reps_b") or 1), 1)
        aa_floor_ns = max(eff_tick_a, eff_tick_b, 1e-12) if tick_ns > 0 else 1e-12
        eff_med_aa1 = max(float(statistics.median(raw_aa1)), aa_floor_ns)
        eff_med_aa2 = max(float(statistics.median(raw_aa2)), aa_floor_ns)
        aa_ratio = eff_med_aa1 / eff_med_aa2
        aa_ci_low, aa_ci_high = bootstrap_ratio_ci(
            raw_aa1,
            raw_aa2,
            seed=seed + 1009,
            floor_a_ns=aa_floor_ns,
            floor_b_ns=aa_floor_ns,
        )
        obs_dev = abs(aa_ratio - 1.0)
        if aa_ci_low is not None and aa_ci_high is not None:
            ci_dev = max(abs(1.0 - aa_ci_low), abs(aa_ci_high - 1.0))
        else:
            ci_dev = 0.0
        floor = max(0.05, obs_dev, ci_dev)
        return floor if math.isfinite(floor) else 0.05
    except Exception:
        return 0.05


def _error_response(
    req_id: str,
    *,
    error_type: str,
    message: str,
    traceback_text: str | None = None,
    mismatch: dict[str, Any] | None = None,
) -> str:
    _, wasm_heap_bytes = _get_browser_env_telemetry()
    payload: dict[str, Any] = {
        "id": req_id,
        "kind": "error",
        "errorType": error_type,
        "message": _truncate_error_text(message),
        "wasmHeapBytes": wasm_heap_bytes,
    }
    if traceback_text is not None:
        payload["tracebackText"] = _truncate_error_text(traceback_text)
    if mismatch is not None:
        payload["mismatch"] = _truncate_mismatch(mismatch)
    return json.dumps(payload, allow_nan=False)


def _snapshot_browser_state() -> dict[str, Any]:
    return {
        "sys_modules_keys": frozenset(sys.modules.keys()),
        "sys_path": list(sys.path),
        "cwd": os.getcwd(),
        "recursion_limit": sys.getrecursionlimit(),
        "gc_enabled": gc.isenabled(),
        "gc_threshold": gc.get_threshold(),
        "trace": sys.gettrace(),
        "profile": sys.getprofile(),
        "random_state": random.getstate(),
        "stderr": sys.stderr,
    }


def _restore_browser_state(base: dict[str, Any], work_dir: Path) -> None:
    with contextlib.suppress(Exception):
        clear_loaded_module_cache()

    if tracemalloc.is_tracing():
        with contextlib.suppress(Exception):
            tracemalloc.stop()
            tracemalloc.clear_traces()

    base_keys: frozenset[str] = base["sys_modules_keys"]
    stdlib_names = getattr(sys, "stdlib_module_names", frozenset())
    for mod_name in list(sys.modules.keys() - base_keys):
        if mod_name == "leetbench" or mod_name.startswith(("leetbench.", "pyodide", "_pyodide", "js")):
            continue
        root = mod_name.split(".", 1)[0]
        if mod_name.startswith("_leetbench_") or root not in stdlib_names:
            sys.modules.pop(mod_name, None)

    sys.path[:] = base["sys_path"]

    with contextlib.suppress(Exception):
        os.chdir(base["cwd"])

    with contextlib.suppress(Exception):
        sys.setrecursionlimit(base["recursion_limit"])

    with contextlib.suppress(Exception):
        if base["gc_enabled"]:
            gc.enable()
        else:
            gc.disable()

    with contextlib.suppress(Exception):
        gc.set_threshold(*base["gc_threshold"])

    with contextlib.suppress(Exception):
        sys.settrace(base["trace"])
    with contextlib.suppress(Exception):
        sys.setprofile(base["profile"])
    with contextlib.suppress(Exception):
        random.setstate(base["random_state"])

    sys.stderr = base["stderr"]

    shutil.rmtree(work_dir, ignore_errors=True)
    with contextlib.suppress(Exception):
        gc.collect()


def _execute_browser_request(
    payload: dict[str, Any],
    *,
    expected_type: str,
    progress_cb: ProgressCB | None,
) -> str:
    req_id = str(payload.get("id") or "")
    req_type = payload.get("type") or expected_type
    if req_type != expected_type:
        raise ConfigValidationError(
            f"Expected request type {expected_type!r}, got {req_type!r}"
        )

    options = payload.get("options") or {}
    if not isinstance(options, dict):
        raise ConfigValidationError("Payload 'options' must be an object")

    raw_samples = options.get("samples", 15)
    raw_warmup = options.get("warmup", 3)
    raw_seed = options.get("seed", 42)
    raw_timeout = (
        options.get("timeoutS") if "timeoutS" in options else options.get("timeout_s", 10.0)
    )
    if raw_timeout is None:
        raw_timeout = 10.0
    raw_rec = (
        options.get("recursionLimit")
        if "recursionLimit" in options
        else options.get("recursion_limit")
    )
    samples, warmup, seed, timeout_s, recursion_limit = _validate_browser_run_params(
        samples=raw_samples,
        warmup=raw_warmup,
        seed=raw_seed,
        timeout_s=raw_timeout,
        recursion_limit=raw_rec,
    )

    method = options.get("method")
    method_a = options.get("methodA") if "methodA" in options else options.get("method_a")
    method_b = options.get("methodB") if "methodB" in options else options.get("method_b")
    sizes = options.get("sizes")
    strata = options.get("strata")
    profile = bool(options.get("profile", True))
    unordered = bool(options.get("unordered", False))

    sol_a_code = (
        payload.get("solutionACode")
        if "solutionACode" in payload
        else payload.get("solution_a_code")
    )
    if not isinstance(sol_a_code, str) or not sol_a_code.strip():
        raise SolutionDiscoveryError("Solution A code must be a non-empty string")

    sol_b_code: str | None = None
    if expected_type == "compare":
        sol_b_code = (
            payload.get("solutionBCode")
            if "solutionBCode" in payload
            else payload.get("solution_b_code")
        )
        if not isinstance(sol_b_code, str) or not sol_b_code.strip():
            raise SolutionDiscoveryError("Solution B code must be a non-empty string")

    source = payload.get("source")
    if not isinstance(source, dict):
        raise ConfigValidationError("Payload 'source' must be an object")

    base_state = _snapshot_browser_state()
    work_dir = Path(tempfile.mkdtemp(prefix="leetbench_web_"))

    try:
        # Emit init progress BEFORE loading solution/config so watchdogs catch
        # top-level infinite loops with full stage attribution.
        _emit_progress(
            progress_cb,
            stage="init",
            message="Initializing benchmark and loading solution/config...",
            percent=2.0,
        )

        with (
            _guard_tier2_runtime_fetch(),
            contextlib.redirect_stdout(_DiscardingWriter()),
            contextlib.redirect_stderr(_DiscardingWriter()),
        ):
            if recursion_limit is not None:
                sys.setrecursionlimit(recursion_limit)

            config, summary_file_path, summary_config_ref = _resolve_browser_config(
                source,
                work_dir=work_dir,
                sizes=sizes,
                strata=strata,
                unordered=unordered,
            )
            _validate_browser_sizes(config)

            if expected_type == "run":
                sol_a_path = work_dir / "solution.py"
                sol_a_path.write_text(sol_a_code, encoding="utf-8")
                eff_method = method if method is not None else method_a
                sol = load_solution(sol_a_path, method=eff_method)
                validate_generator_compatibility(sol.info, config, seed=seed)
            else:
                sol_a_path = work_dir / "solution_a.py"
                sol_b_path = work_dir / "solution_b.py"
                sol_a_path.write_text(sol_a_code, encoding="utf-8")
                sol_b_path.write_text(sol_b_code or "", encoding="utf-8")
                eff_method_a = method_a if method_a is not None else method
                eff_method_b = method_b if method_b is not None else method
                sol_a = load_solution(sol_a_path, method=eff_method_a)
                sol_b = load_solution(sol_b_path, method=eff_method_b)
                validate_generator_compatibility(sol_a.info, config, seed=seed)
                validate_generator_compatibility(sol_b.info, config, seed=seed)

            tick_ns = measure_timer_resolution_ns()
            target_batch_ns = min(20_000_000.0, max(1_000_000.0, 50.0 * tick_ns))
            early_exit_ns = 4.0 * target_batch_ns
            batch_overhead_s = (samples + max(warmup, 1)) * (target_batch_ns / 1e9)
            per_size_worker_budget_s = max(
                min(timeout_s * 0.4, 4.0), batch_overhead_s * 3.0
            )

            def _status_cb(stage: str, sz: int, st: str) -> None:
                _emit_progress(
                    progress_cb,
                    stage=stage,
                    size=sz,
                    stratum=st,
                    message=f"Running {stage} (size={sz}, stratum={st})...",
                )

            ordered_sizes = (
                list(config.sizes) if config.sizes_explicit else sorted(config.sizes)
            )
            total_cells = max(1, len(config.strata) * len(ordered_sizes))

            if expected_type == "run":
                measurements: list[SizeMeasurement] = []
                cases_validated = 0
                validation_note: str | None = None
                validation_passed: bool | None = True if config.has_validate else None

                if config.tier == "dataset":
                    _emit_progress(
                        progress_cb,
                        stage="validate_dataset",
                        size=0,
                        stratum="dataset",
                        message=f"Validating against static dataset cases ({config.problem_slug})...",
                        percent=5.0,
                    )
                    ds_res = run_validate_dataset_core(
                        sol,
                        config.dataset_cases,
                        param_types=config.param_types,
                        return_type=config.return_type or "Any",
                        unordered=bool(config.unordered or unordered),
                        input_type=config.input_type,
                        problem_slug=config.problem_slug,
                        label="solution",
                        status_cb=_status_cb,
                    )
                    validation_passed = ds_res.get("validation_passed")
                    cases_validated = int(ds_res.get("cases_validated", 0))
                    raw_note = ds_res.get("note")
                    if isinstance(raw_note, str) and raw_note.strip():
                        validation_note = raw_note.strip()

                if config.sizes_explicit and config.has_validate:
                    for stratum in config.strata:
                        for size in config.sizes:
                            _emit_progress(
                                progress_cb,
                                stage="validate",
                                size=size,
                                stratum=stratum,
                                message=f"Validating correctness (size={size}, stratum={stratum})...",
                                percent=8.0,
                            )
                            val_res = run_validate_single_core(
                                sol,
                                config,
                                size=size,
                                stratum=stratum,
                                seed=seed,
                                cases_per_stratum=_DEFAULT_CASES_PER_STRATUM,
                                label="solution",
                                status_cb=_status_cb,
                            )
                            cases_validated += int(val_res.get("cases_validated", 0))

                cell_idx = 0
                for stratum in config.strata:
                    for completed_in_stratum, size in enumerate(ordered_sizes, start=1):
                        cell_idx += 1
                        pct_base = 12.0 + 70.0 * ((cell_idx - 1) / total_cells)

                        if (not config.sizes_explicit) and config.has_validate:
                            _emit_progress(
                                progress_cb,
                                stage="validate",
                                size=size,
                                stratum=stratum,
                                message=f"Validating correctness (size={size}, stratum={stratum})...",
                                percent=pct_base,
                            )
                            val_res = run_validate_single_core(
                                sol,
                                config,
                                size=size,
                                stratum=stratum,
                                seed=seed,
                                cases_per_stratum=_DEFAULT_CASES_PER_STRATUM,
                                label="solution",
                                status_cb=_status_cb,
                            )
                            cases_validated += int(val_res.get("cases_validated", 0))

                        _emit_progress(
                            progress_cb,
                            stage="measure",
                            size=size,
                            stratum=stratum,
                            message=f"Measuring runtime & memory (size={size}, stratum={stratum})...",
                            percent=pct_base + (35.0 / total_cells),
                        )
                        t_start = time.monotonic()
                        meas_res = run_measure_single_core(
                            sol,
                            config,
                            size=size,
                            stratum=stratum,
                            samples=samples,
                            warmup=warmup,
                            seed=seed,
                            label="solution",
                            status_cb=_status_cb,
                            target_batch_ns=target_batch_ns,
                            early_exit_ns=early_exit_ns,
                            max_reps=_BROWSER_MAX_REPS,
                            max_prep_ns_per_sample=_BROWSER_MAX_PREP_NS_PER_SAMPLE,
                            tick_ns=tick_ns,
                            measure_memory=False,
                        )
                        worker_elapsed = max(0.0, time.monotonic() - t_start)

                        timing = compute_timing_stats(
                            meas_res["raw_ns"],
                            inner_reps=int(meas_res.get("inner_reps", 1)),
                        )
                        memory = _measure_memory_nonfatal(
                            sol,
                            config,
                            size=size,
                            stratum=stratum,
                            seed=seed,
                            label="solution",
                            status_cb=_status_cb,
                        )
                        op_stats = _run_opcodes_nonfatal_browser(
                            sol,
                            config,
                            size=size,
                            stratum=stratum,
                            seed=seed,
                            timeout_s=timeout_s,
                            median_ns=timing.median_ns,
                            label="solution",
                            status_cb=_status_cb,
                        )
                        measurements.append(
                            SizeMeasurement(
                                size=size,
                                stratum=stratum,
                                timing=timing,
                                memory=memory,
                                opcodes=op_stats,
                            )
                        )

                        if (
                            not config.sizes_explicit
                            and exceeded_adaptive_budget(
                                worker_elapsed=worker_elapsed,
                                max_med=timing.median_ns,
                                samples=samples,
                                warmup=warmup,
                                timeout=timeout_s,
                                target_batch_ns=target_batch_ns,
                                completed_sizes=completed_in_stratum,
                                min_completed_sizes=4,
                                per_size_worker_budget_s=per_size_worker_budget_s,
                            )
                        ):
                            _emit_progress(
                                progress_cb,
                                stage="measure",
                                size=size,
                                stratum=stratum,
                                message=f"Stopping adaptive ladder after size={size} (stratum={stratum}) within budget",
                                percent=pct_base + (50.0 / total_cells),
                            )
                            break

                measured_sizes = (
                    sorted({m.size for m in measurements})
                    if measurements
                    else list(config.sizes)
                )

                if profile:
                    prof_stratum = config.strata[0]
                    stratum0_sizes = [
                        m.size for m in measurements if m.stratum == prof_stratum
                    ]
                    prof_size = max(stratum0_sizes) if stratum0_sizes else measured_sizes[-1]
                    _emit_progress(
                        progress_cb,
                        stage="profile",
                        size=prof_size,
                        stratum=prof_stratum,
                        message=f"Profiling hotspots (size={prof_size}, stratum={prof_stratum})...",
                        percent=86.0,
                    )
                    profile_result = _run_profile_nonfatal_browser(
                        sol,
                        config,
                        size=prof_size,
                        stratum=prof_stratum,
                        seed=seed,
                        label="solution",
                        status_cb=_status_cb,
                    )
                else:
                    profile_result = build_profile_result(
                        enabled=False, size=None, stratum=None
                    )

                _emit_progress(
                    progress_cb,
                    stage="analyze",
                    message="Analyzing scaling and AST diagnostics...",
                    percent=94.0,
                )
                scaling: list[ScalingResult] = []
                opcode_scaling: list[ScalingResult] = []
                for stratum in config.strata:
                    stratum_rows = [m for m in measurements if m.stratum == stratum]
                    pts = [(m.size, m.timing.median_ns) for m in stratum_rows]
                    iqrs = [m.timing.iqr_ns for m in stratum_rows]
                    raw_seqs = [m.timing.raw_ns for m in stratum_rows]
                    min_reps = min(
                        (m.timing.inner_reps for m in stratum_rows), default=1
                    )
                    min_span_ns = max(200.0, 2.0 * tick_ns / max(min_reps, 1))
                    scaling.append(
                        fit_complexity(
                            pts,
                            stratum=stratum,
                            iqrs_ns=iqrs,
                            raw_samples_ns=raw_seqs,
                            bootstrap_seed=seed,
                            min_span_ns=min_span_ns,
                        )
                    )
                    op_pts = [
                        (m.size, m.opcodes.opcodes)
                        for m in stratum_rows
                        if m.opcodes is not None
                        and m.opcodes.measured
                        and m.opcodes.agreed
                        and m.opcodes.opcodes is not None
                    ]
                    append_opcode_scaling(opcode_scaling, op_pts, stratum=stratum)

                diagnostics = analyze_ast_source(sol_a_code, filename=sol.info.file_path)
                cfg_summary = build_config_summary(
                    config=config,
                    summary_file_path=summary_file_path,
                    summary_config_ref=summary_config_ref,
                    measured_sizes=measured_sizes,
                    samples=samples,
                    warmup=warmup,
                    seed=seed,
                    timeout=timeout_s,
                )
                result_obj = RunResult(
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
                    opcode_scaling=opcode_scaling,
                    opcode_note=OPCODE_NOTE,
                )
                result_obj.conclusions = generate_run_conclusions(
                    result_obj, validation_note=validation_note
                )
                report_dict = to_json_dict(result_obj)
                text_report = format_run_report(result_obj, color=False)

            else:
                cases_checked = 0
                dataset_note: str | None = None
                measured_rows: list[dict[str, Any]] = []

                if config.tier == "dataset":
                    static_counts: list[int] = []
                    for sol_obj, lbl in ((sol_a, "solution_a"), (sol_b, "solution_b")):
                        _emit_progress(
                            progress_cb,
                            stage="validate_dataset",
                            size=0,
                            stratum="dataset",
                            message=f"Validating {lbl} against static dataset cases ({config.problem_slug})...",
                            percent=5.0,
                        )
                        ds_res = run_validate_dataset_core(
                            sol_obj,
                            config.dataset_cases,
                            param_types=config.param_types,
                            return_type=config.return_type or "Any",
                            unordered=bool(config.unordered or unordered),
                            input_type=config.input_type,
                            problem_slug=config.problem_slug,
                            label=lbl,
                            status_cb=_status_cb,
                        )
                        if ds_res.get("validation_passed") is True:
                            static_counts.append(int(ds_res.get("cases_validated", 0)))
                        raw_note = ds_res.get("note")
                        if dataset_note is None and isinstance(raw_note, str) and raw_note.strip():
                            dataset_note = raw_note.strip()
                    if len(static_counts) == 2:
                        cases_checked += static_counts[0]

                if config.sizes_explicit:
                    for stratum in config.strata:
                        for size in config.sizes:
                            _emit_progress(
                                progress_cb,
                                stage="differential",
                                size=size,
                                stratum=stratum,
                                message=f"Differential check (size={size}, stratum={stratum})...",
                                percent=8.0,
                            )
                            diff_res = run_differential_pair_core(
                                sol_a,
                                sol_b,
                                config,
                                size=size,
                                stratum=stratum,
                                seed=seed,
                                cases_per_stratum=_DEFAULT_CASES_PER_STRATUM,
                                status_cb=_status_cb,
                            )
                            cases_checked += int(diff_res.get("cases_checked", 0))

                cell_idx = 0
                for stratum in config.strata:
                    for completed_in_stratum, size in enumerate(ordered_sizes, start=1):
                        cell_idx += 1
                        pct_base = 12.0 + 62.0 * ((cell_idx - 1) / total_cells)

                        if not config.sizes_explicit:
                            _emit_progress(
                                progress_cb,
                                stage="differential",
                                size=size,
                                stratum=stratum,
                                message=f"Differential check (size={size}, stratum={stratum})...",
                                percent=pct_base,
                            )
                            diff_res = run_differential_pair_core(
                                sol_a,
                                sol_b,
                                config,
                                size=size,
                                stratum=stratum,
                                seed=seed,
                                cases_per_stratum=_DEFAULT_CASES_PER_STRATUM,
                                status_cb=_status_cb,
                            )
                            cases_checked += int(diff_res.get("cases_checked", 0))

                        _emit_progress(
                            progress_cb,
                            stage="measure",
                            size=size,
                            stratum=stratum,
                            message=f"Measuring A/B pair (size={size}, stratum={stratum})...",
                            percent=pct_base + (30.0 / total_cells),
                        )
                        t_start = time.monotonic()
                        cmp_res = run_compare_pair_core(
                            sol_a,
                            sol_b,
                            config,
                            size=size,
                            stratum=stratum,
                            samples=samples,
                            warmup=warmup,
                            seed=seed,
                            status_cb=_status_cb,
                            target_batch_ns=target_batch_ns,
                            early_exit_ns=early_exit_ns,
                            max_reps=_BROWSER_MAX_REPS,
                            max_prep_ns_per_sample=_BROWSER_MAX_PREP_NS_PER_SAMPLE,
                            tick_ns=tick_ns,
                            measure_memory=False,
                        )
                        worker_elapsed = max(0.0, time.monotonic() - t_start)

                        stats_a = compute_timing_stats(
                            cmp_res["raw_a_ns"],
                            inner_reps=int(cmp_res.get("inner_reps_a", 1)),
                        )
                        stats_b = compute_timing_stats(
                            cmp_res["raw_b_ns"],
                            inner_reps=int(cmp_res.get("inner_reps_b", 1)),
                        )
                        memory_a = _measure_memory_nonfatal(
                            sol_a,
                            config,
                            size=size,
                            stratum=stratum,
                            seed=seed,
                            label="solution_a",
                            status_cb=_status_cb,
                        )
                        memory_b = _measure_memory_nonfatal(
                            sol_b,
                            config,
                            size=size,
                            stratum=stratum,
                            seed=seed,
                            label="solution_b",
                            status_cb=_status_cb,
                        )
                        op_a = _run_opcodes_nonfatal_browser(
                            sol_a,
                            config,
                            size=size,
                            stratum=stratum,
                            seed=seed,
                            timeout_s=timeout_s,
                            median_ns=stats_a.median_ns,
                            label="solution_a",
                            status_cb=_status_cb,
                        )
                        op_b = _run_opcodes_nonfatal_browser(
                            sol_b,
                            config,
                            size=size,
                            stratum=stratum,
                            seed=seed,
                            timeout_s=timeout_s,
                            median_ns=stats_b.median_ns,
                            label="solution_b",
                            status_cb=_status_cb,
                        )

                        measured_rows.append(
                            {
                                "size": size,
                                "stratum": stratum,
                                "stats_a": stats_a,
                                "stats_b": stats_b,
                                "memory_a": memory_a,
                                "memory_b": memory_b,
                                "opcodes_a": op_a,
                                "opcodes_b": op_b,
                            }
                        )

                        max_med = max(stats_a.median_ns, stats_b.median_ns)
                        if (
                            not config.sizes_explicit
                            and exceeded_adaptive_budget(
                                worker_elapsed=worker_elapsed,
                                max_med=max_med,
                                samples=samples,
                                warmup=warmup,
                                timeout=timeout_s,
                                target_batch_ns=target_batch_ns,
                                completed_sizes=completed_in_stratum,
                                min_completed_sizes=4,
                                per_size_worker_budget_s=per_size_worker_budget_s,
                            )
                        ):
                            _emit_progress(
                                progress_cb,
                                stage="measure",
                                size=size,
                                stratum=stratum,
                                message=f"Stopping adaptive ladder after size={size} (stratum={stratum}) within budget",
                                percent=pct_base + (45.0 / total_cells),
                            )
                            break

                measured_sizes = (
                    sorted({int(r["size"]) for r in measured_rows})
                    if measured_rows
                    else list(config.sizes)
                )

                aa_stratum = config.strata[0]
                aa_stratum_sizes = sorted(
                    {int(r["size"]) for r in measured_rows if r["stratum"] == aa_stratum}
                )
                aa_pool = aa_stratum_sizes if aa_stratum_sizes else measured_sizes
                aa_size = aa_pool[min(len(aa_pool) // 2, len(aa_pool) - 1)]

                _emit_progress(
                    progress_cb,
                    stage="aa_noise_floor",
                    size=aa_size,
                    stratum=aa_stratum,
                    message=f"Measuring A/A noise floor (size={aa_size}, stratum={aa_stratum})...",
                    percent=78.0,
                )
                aa_noise_floor = _measure_aa_noise_floor_browser(
                    sol_a,
                    config,
                    size=aa_size,
                    stratum=aa_stratum,
                    samples=samples,
                    warmup=warmup,
                    seed=seed,
                    target_batch_ns=target_batch_ns,
                    early_exit_ns=early_exit_ns,
                    tick_ns=tick_ns,
                    status_cb=_status_cb,
                )

                if profile:
                    prof_stratum = config.strata[0]
                    prof_sizes = [
                        int(r["size"]) for r in measured_rows if r["stratum"] == prof_stratum
                    ]
                    prof_size = max(prof_sizes) if prof_sizes else measured_sizes[-1]
                    _emit_progress(
                        progress_cb,
                        stage="profile",
                        size=prof_size,
                        stratum=prof_stratum,
                        message=f"Profiling hotspots (size={prof_size}, stratum={prof_stratum})...",
                        percent=86.0,
                    )
                    profile_a = _run_profile_nonfatal_browser(
                        sol_a,
                        config,
                        size=prof_size,
                        stratum=prof_stratum,
                        seed=seed,
                        label="solution_a",
                        status_cb=_status_cb,
                    )
                    profile_b = _run_profile_nonfatal_browser(
                        sol_b,
                        config,
                        size=prof_size,
                        stratum=prof_stratum,
                        seed=seed,
                        label="solution_b",
                        status_cb=_status_cb,
                    )
                else:
                    profile_a = build_profile_result(
                        enabled=False, size=None, stratum=None
                    )
                    profile_b = build_profile_result(
                        enabled=False, size=None, stratum=None
                    )

                _emit_progress(
                    progress_cb,
                    stage="analyze",
                    message="Computing bootstrap verdicts, scaling, and AST diagnostics...",
                    percent=94.0,
                )
                comparisons: list[ComparisonEntry] = []
                for idx, row in enumerate(measured_rows):
                    st_a = row["stats_a"]
                    st_b = row["stats_b"]
                    eff_tick_a = tick_ns / max(st_a.inner_reps, 1)
                    eff_tick_b = tick_ns / max(st_b.inner_reps, 1)
                    min_resolvable_ns = max(85.0, 2.0 * max(eff_tick_a, eff_tick_b))
                    comparisons.append(
                        build_comparison_entry(
                            size=int(row["size"]),
                            stratum=str(row["stratum"]),
                            stats_a=st_a,
                            stats_b=st_b,
                            memory_a=row["memory_a"],
                            memory_b=row["memory_b"],
                            noise_floor=aa_noise_floor,
                            bootstrap_seed=seed + idx,
                            opcodes_a=row["opcodes_a"],
                            opcodes_b=row["opcodes_b"],
                            min_resolvable_ns=min_resolvable_ns,
                            floor_a_ns=max(eff_tick_a, 1e-12),
                            floor_b_ns=max(eff_tick_b, 1e-12),
                        )
                    )

                overall_winner, overall_speedup = compute_overall_verdict(
                    comparisons, aa_noise_floor
                )

                scaling_a: list[ScalingResult] = []
                scaling_b: list[ScalingResult] = []
                opcode_scaling_a: list[ScalingResult] = []
                opcode_scaling_b: list[ScalingResult] = []
                for stratum in config.strata:
                    rows = [c for c in comparisons if c.stratum == stratum]
                    pts_a = [(c.size, c.stats_a.median_ns) for c in rows]
                    iqrs_a = [c.stats_a.iqr_ns for c in rows]
                    raw_a = [c.stats_a.raw_ns for c in rows]
                    min_reps_a = min((c.stats_a.inner_reps for c in rows), default=1)
                    min_span_a = max(200.0, 2.0 * tick_ns / max(min_reps_a, 1))

                    pts_b = [(c.size, c.stats_b.median_ns) for c in rows]
                    iqrs_b = [c.stats_b.iqr_ns for c in rows]
                    raw_b = [c.stats_b.raw_ns for c in rows]
                    min_reps_b = min((c.stats_b.inner_reps for c in rows), default=1)
                    min_span_b = max(200.0, 2.0 * tick_ns / max(min_reps_b, 1))

                    scaling_a.append(
                        fit_complexity(
                            pts_a,
                            stratum=stratum,
                            iqrs_ns=iqrs_a,
                            raw_samples_ns=raw_a,
                            bootstrap_seed=seed,
                            min_span_ns=min_span_a,
                        )
                    )
                    scaling_b.append(
                        fit_complexity(
                            pts_b,
                            stratum=stratum,
                            iqrs_ns=iqrs_b,
                            raw_samples_ns=raw_b,
                            bootstrap_seed=seed,
                            min_span_ns=min_span_b,
                        )
                    )

                    op_pts_a = [
                        (c.size, c.opcodes_a.opcodes)
                        for c in rows
                        if c.opcodes_a is not None
                        and c.opcodes_a.measured
                        and c.opcodes_a.agreed
                        and c.opcodes_a.opcodes is not None
                    ]
                    append_opcode_scaling(opcode_scaling_a, op_pts_a, stratum=stratum)

                    op_pts_b = [
                        (c.size, c.opcodes_b.opcodes)
                        for c in rows
                        if c.opcodes_b is not None
                        and c.opcodes_b.measured
                        and c.opcodes_b.agreed
                        and c.opcodes_b.opcodes is not None
                    ]
                    append_opcode_scaling(opcode_scaling_b, op_pts_b, stratum=stratum)

                diagnostics_a = analyze_ast_source(sol_a_code, filename=sol_a.info.file_path)
                diagnostics_b = analyze_ast_source(sol_b_code or "", filename=sol_b.info.file_path)
                differential = DifferentialCheckResult(
                    passed=True,
                    cases_checked=cases_checked,
                    used_custom_comparator=config.has_compare_outputs,
                    used_validator=config.has_validate,
                    mismatch=None,
                )
                cfg_summary = build_config_summary(
                    config=config,
                    summary_file_path=summary_file_path,
                    summary_config_ref=summary_config_ref,
                    measured_sizes=measured_sizes,
                    samples=samples,
                    warmup=warmup,
                    seed=seed,
                    timeout=timeout_s,
                )
                compare_obj = CompareResult(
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
                    aa_noise_floor=aa_noise_floor,
                    opcode_scaling_a=opcode_scaling_a,
                    opcode_scaling_b=opcode_scaling_b,
                    opcode_note=OPCODE_NOTE,
                )
                compare_obj.conclusions = generate_compare_conclusions(
                    compare_obj, dataset_note=dataset_note
                )
                report_dict = to_json_dict(compare_obj)
                text_report = format_compare_report(compare_obj, color=False)

        cross_origin_isolated, wasm_heap_bytes = _get_browser_env_telemetry()
        _emit_progress(
            progress_cb,
            stage="done",
            message="Benchmark completed.",
            percent=100.0,
        )
        return json.dumps(
            {
                "id": req_id,
                "kind": "result",
                "report": report_dict,
                "textReport": text_report,
                "browserRuntime": {
                    "tickNs": float(tick_ns),
                    "targetBatchNs": float(target_batch_ns),
                    "crossOriginIsolated": cross_origin_isolated,
                    "wasmHeapBytes": wasm_heap_bytes,
                },
            },
            allow_nan=False,
        )
    finally:
        _restore_browser_state(base_state, work_dir)


def _run_entry(
    payload_json: str,
    *,
    expected_type: str,
    progress_cb: ProgressCB | None = None,
) -> str:
    req_id = ""
    try:
        payload = json.loads(payload_json)
        if not isinstance(payload, dict):
            raise ConfigValidationError("Request payload must be a JSON object")
        req_id = str(payload.get("id") or "")
        return _execute_browser_request(
            payload,
            expected_type=expected_type,
            progress_cb=progress_cb,
        )
    except json.JSONDecodeError as exc:
        return _error_response(
            req_id,
            error_type="ConfigValidationError",
            message=f"Invalid request JSON: {exc}",
        )
    except ConfigValidationError as exc:
        return _error_response(
            req_id,
            error_type="ConfigValidationError",
            message=str(exc),
        )
    except SolutionDiscoveryError as exc:
        return _error_response(
            req_id,
            error_type="SolutionDiscoveryError",
            message=str(exc),
        )
    except WorkerMismatchError as exc:
        return _error_response(
            req_id,
            error_type="DifferentialMismatchError",
            message=str(exc),
            mismatch=exc.mismatch,
        )
    except WorkerRuntimeError as exc:
        return _error_response(
            req_id,
            error_type="BenchmarkRuntimeError",
            message=str(exc),
            traceback_text=exc.traceback_text,
        )
    except Exception as exc:
        return _error_response(
            req_id,
            error_type="BenchmarkRuntimeError",
            message=f"Unexpected browser runner error: {type(exc).__name__}: {exc}",
            traceback_text=traceback.format_exc(),
        )


def run_browser_benchmark(
    payload_json: str,
    progress_cb: ProgressCB | None = None,
) -> str:
    """Execute a single-solution benchmark in-process from a RunWorkerRequest JSON payload."""
    return _run_entry(
        payload_json,
        expected_type="run",
        progress_cb=progress_cb,
    )


def compare_browser_solutions(
    payload_json: str,
    progress_cb: ProgressCB | None = None,
) -> str:
    """Execute a head-to-head comparison in-process from a RunWorkerRequest JSON payload."""
    return _run_entry(
        payload_json,
        expected_type="compare",
        progress_cb=progress_cb,
    )


__all__ = [
    "compare_browser_solutions",
    "run_browser_benchmark",
]
