from __future__ import annotations

import contextlib
import cProfile
import gc
import hashlib
import inspect
import io
import json
import math
import os
import pstats
import random
import statistics
import sys
import time
import traceback
import tracemalloc
from pathlib import Path
from typing import Any, Final

from leetbench.discovery import (
    _apply_unordered_to_loaded,
    load_config,
    load_config_ref,
    load_solution,
)
from leetbench.models import (
    ConfigValidationError,
    LoadedConfig,
    LoadedSolution,
    SolutionDiscoveryError,
    SolutionInfo,
)
from leetbench.structures import clone_value, safe_repr, values_equal

_TARGET_BATCH_NS: Final[float] = 1_000_000.0
_MAX_REPS: Final[int] = 512
_MAX_PREP_NS_PER_SAMPLE: Final[float] = 25_000_000.0


def derive_case_seed(
    base_seed: int,
    size: int,
    stratum: str,
    case_index: int = 0,
) -> int:
    """Derive a cross-process deterministic seed using SHA-256."""
    payload = f"{base_seed}:{size}:{stratum}:{case_index}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big")


def _write_status(status_path: Path, stage: str, size: int, stratum: str) -> None:
    payload = json.dumps({"stage": stage, "size": size, "stratum": stratum})
    tmp_path = status_path.with_name(f".{status_path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        fh.write(payload)
        fh.flush()
    os.replace(tmp_path, status_path)


def _write_result(result_path: Path, payload: dict[str, Any]) -> None:
    tmp_path = result_path.with_name(f".{result_path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh)
        fh.flush()
    os.replace(tmp_path, result_path)


def _validate_args_for_solution(
    args: Any,
    info: SolutionInfo,
    config_path: str,
    size: int,
    stratum: str,
) -> None:
    if not isinstance(args, tuple):
        raise ConfigValidationError(
            f"Config generate() in {config_path} must return a tuple of positional "
            f"arguments for (size={size}, stratum={stratum!r}), got {type(args).__name__}"
        )
    argc = len(args)
    too_few = argc < info.min_args
    too_many = (
        not info.has_varargs
        and info.max_args is not None
        and argc > info.max_args
    )
    if too_few or too_many:
        max_desc = "*" if info.has_varargs else str(info.max_args)
        raise ConfigValidationError(
            f"Generator arity mismatch for {info.class_name}.{info.method_name}"
            f"({', '.join(info.param_names)}) at (size={size}, stratum={stratum!r}): "
            f"method accepts {info.min_args}..{max_desc} positional arguments, "
            f"but generate() returned a {argc}-tuple"
        )


def _generate_case_args(
    config: LoadedConfig,
    size: int,
    stratum: str,
    case_seed: int,
    solutions: list[SolutionInfo],
    status_path: Path,
) -> tuple[Any, ...]:
    _write_status(status_path, "generate", size, stratum)
    rng = random.Random(case_seed)
    try:
        if config.generate_arity == 3:
            args = config.generate_fn(size, rng, stratum)
        else:
            args = config.generate_fn(size, rng)
    except Exception as exc:
        raise _WorkerRuntimeError(
            solution_label="generate",
            size=size,
            stratum=stratum,
            message=f"Config generate() failed at size={size}, stratum={stratum!r}: {type(exc).__name__}: {exc}",
            traceback_text=traceback.format_exc(),
        ) from exc

    for info in solutions:
        _validate_args_for_solution(args, info, config.file_path, size, stratum)
    return args


def _positional_arity_info(fn: Any) -> tuple[int, int | None]:
    sig = inspect.signature(fn)
    min_pos = 0
    total_pos = 0
    has_varargs = False
    for param in sig.parameters.values():
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            total_pos += 1
            if param.default is inspect.Parameter.empty:
                min_pos += 1
        elif param.kind == inspect.Parameter.VAR_POSITIONAL:
            has_varargs = True
    return min_pos, (None if has_varargs else total_pos)


def _accepts_arity(min_pos: int, max_pos: int | None, n: int) -> bool:
    return min_pos <= n and (max_pos is None or max_pos >= n)


def _call_validate(
    validate_fn: Any,
    orig_inputs: tuple[Any, ...],
    output: Any,
    final_inputs: tuple[Any, ...],
) -> bool:
    min_pos, max_pos = _positional_arity_info(validate_fn)
    if _accepts_arity(min_pos, max_pos, 3):
        return bool(validate_fn(orig_inputs, output, final_inputs))
    if _accepts_arity(min_pos, max_pos, 2):
        inputs_arg = final_inputs if output is None else orig_inputs
        return bool(validate_fn(inputs_arg, output))
    raise ConfigValidationError(
        "'validate' must accept 2 args (inputs, output) or 3 args (orig_inputs, output, final_inputs)"
    )


def _call_compare_outputs(
    compare_fn: Any,
    orig_inputs: tuple[Any, ...],
    out_a: Any,
    final_a: tuple[Any, ...],
    out_b: Any,
    final_b: tuple[Any, ...],
) -> bool:
    min_pos, max_pos = _positional_arity_info(compare_fn)
    if _accepts_arity(min_pos, max_pos, 5):
        return bool(compare_fn(orig_inputs, out_a, final_a, out_b, final_b))
    if _accepts_arity(min_pos, max_pos, 3):
        return bool(compare_fn(orig_inputs, out_a, out_b))
    raise ConfigValidationError(
        "'compare_outputs' must accept 3 args (orig_inputs, out_a, out_b) or 5 args (orig_inputs, out_a, final_a, out_b, final_b)"
    )


def _load_worker_config(
    req: dict[str, Any],
    stratum: str | None = None,
    *,
    include_cases: bool = False,
) -> LoadedConfig:
    strata_arg = [stratum] if stratum is not None else None
    unordered = bool(req.get("unordered", False))
    offline = bool(req.get("offline", False))
    config_ref = req.get("config_ref")
    if config_ref is not None:
        return load_config_ref(
            config_ref,
            strata=strata_arg,
            include_cases=include_cases,
            unordered=True if unordered else None,
            offline=True if offline else None,
        )
    config_path = req.get("config_path")
    if config_path is None:
        raise ConfigValidationError(
            "Worker request must include 'config_ref' or 'config_path'"
        )
    loaded = load_config(config_path, strata=strata_arg)
    return _apply_unordered_to_loaded(loaded, unordered)


class _WorkerRuntimeError(Exception):
    def __init__(
        self,
        *,
        solution_label: str,
        size: int,
        stratum: str,
        message: str,
        traceback_text: str,
    ) -> None:
        super().__init__(message)
        self.solution_label = solution_label
        self.size = size
        self.stratum = stratum
        self.traceback_text = traceback_text


class _WorkerMismatchError(Exception):
    def __init__(self, mismatch: dict[str, Any], message: str) -> None:
        super().__init__(message)
        self.mismatch = mismatch


def _invoke_solution(
    sol: LoadedSolution,
    call_args: tuple[Any, ...],
    *,
    label: str,
    size: int,
    stratum: str,
    status_path: Path,
) -> Any:
    _write_status(status_path, label, size, stratum)
    try:
        instance = sol.solution_cls()
        fn = getattr(instance, sol.info.method_name)
        return fn(*call_args)
    except Exception as exc:
        raise _WorkerRuntimeError(
            solution_label=label,
            size=size,
            stratum=stratum,
            message=f"Runtime error in {label} (size={size}, stratum={stratum!r}): {type(exc).__name__}: {exc}",
            traceback_text=traceback.format_exc(),
        ) from exc


def _measure_memory_single(
    sol: LoadedSolution,
    base_args: tuple[Any, ...],
    *,
    label: str,
    size: int,
    stratum: str,
    status_path: Path,
) -> tuple[int, int]:
    _write_status(status_path, label, size, stratum)
    try:
        instance = sol.solution_cls()
        fn = getattr(instance, sol.info.method_name)
        call_args = clone_value(base_args)
        gc.collect()
        tracemalloc.start()
        try:
            before_cur, _ = tracemalloc.get_traced_memory()
            tracemalloc.reset_peak()
            out = fn(*call_args)
            after_cur, peak = tracemalloc.get_traced_memory()
            del out
        finally:
            tracemalloc.stop()
        current_bytes = max(0, int(after_cur - before_cur))
        peak_bytes = max(0, int(peak - before_cur))
        return current_bytes, peak_bytes
    except Exception as exc:
        raise _WorkerRuntimeError(
            solution_label=label,
            size=size,
            stratum=stratum,
            message=f"Memory pass failed in {label} (size={size}, stratum={stratum!r}): {type(exc).__name__}: {exc}",
            traceback_text=traceback.format_exc(),
        ) from exc


def _run_validate_single(req: dict[str, Any], status_path: Path) -> dict[str, Any]:
    size = int(req["size"])
    stratum = str(req["stratum"])
    seed = int(req["seed"])
    cases_per_stratum = int(req.get("cases_per_stratum", 3))
    label = str(req.get("solution_label", "solution"))

    sol = load_solution(req["solution_path"], method=req.get("method"))
    config = _load_worker_config(req, stratum)
    if config.validate_fn is None:
        return {"ok": True, "cases_validated": 0}

    for case_idx in range(cases_per_stratum):
        case_seed = derive_case_seed(seed, size, stratum, case_idx)
        base_args = _generate_case_args(
            config, size, stratum, case_seed, [sol.info], status_path
        )
        orig_inputs = clone_value(base_args)
        call_args = clone_value(base_args)
        out = _invoke_solution(
            sol,
            call_args,
            label=label,
            size=size,
            stratum=stratum,
            status_path=status_path,
        )
        final_inputs = call_args

        _write_status(status_path, "validate", size, stratum)
        try:
            valid = _call_validate(config.validate_fn, orig_inputs, out, final_inputs)
        except Exception as exc:
            raise _WorkerRuntimeError(
                solution_label="validate",
                size=size,
                stratum=stratum,
                message=f"Config validate() failed at size={size}, stratum={stratum!r}: {type(exc).__name__}: {exc}",
                traceback_text=traceback.format_exc(),
            ) from exc

        if not valid:
            mismatch = {
                "size": size,
                "stratum": stratum,
                "case_index": case_idx,
                "seed": case_seed,
                "inputs_repr": safe_repr(orig_inputs),
                "output_a_repr": safe_repr(out if out is not None else final_inputs),
                "output_b_repr": "",
                "reason": (
                    f"Validation failed for {label} at size={size}, "
                    f"stratum={stratum!r}, case={case_idx}"
                ),
            }
            raise _WorkerMismatchError(mismatch, mismatch["reason"])

    return {"ok": True, "cases_validated": cases_per_stratum}


def _run_validate_dataset(req: dict[str, Any], status_path: Path) -> dict[str, Any]:
    label = str(req.get("solution_label", "solution"))
    sol = load_solution(req["solution_path"], method=req.get("method"))
    config = _load_worker_config(req, stratum=None, include_cases=True)
    cases = config.dataset_cases
    eff_param_types = config.param_types
    eff_return_type = config.return_type or "Any"
    eff_input_type = config.input_type
    if cases is None and config.tier == "dataset" and config.problem_slug:
        from leetbench.problems import get_problem

        spec = get_problem(
            config.problem_slug,
            offline=bool(req.get("offline", False)),
            include_cases=True,
            unordered=bool(config.unordered or req.get("unordered", False)),
        )
        cases = spec.dataset_cases
        if not eff_param_types:
            eff_param_types = spec.param_types
        if not config.return_type:
            eff_return_type = spec.return_type
        if not eff_input_type:
            eff_input_type = spec.input_type
    if not cases:
        return {
            "ok": True,
            "validation_passed": None,
            "cases_validated": 0,
            "note": "No static dataset assertions available to validate.",
        }

    from leetbench.datasets.spec import validate_dataset_cases

    _write_status(status_path, label, 0, "dataset")

    def _invoke_fresh(*call_args: Any) -> Any:
        try:
            instance = sol.solution_cls()
            fn = getattr(instance, sol.info.method_name)
            return fn(*call_args)
        except Exception as exc:
            raise _WorkerRuntimeError(
                solution_label=label,
                size=0,
                stratum="dataset",
                message=(
                    f"Runtime error in {label} during dataset validation: "
                    f"{type(exc).__name__}: {exc}"
                ),
                traceback_text=traceback.format_exc(),
            ) from exc

    passed, count, detail = validate_dataset_cases(
        _invoke_fresh,
        cases,
        param_types=eff_param_types,
        return_type=eff_return_type,
        unordered=bool(config.unordered or req.get("unordered", False)),
        input_type=eff_input_type,
        slug=config.problem_slug,
    )

    if passed is False:
        d = detail or {}
        case_idx = int(d.get("case_index", count))
        reason = str(d.get("reason", "Dataset assertion failed"))
        expected_repr = str(d.get("expected_repr", ""))
        actual_repr = str(d.get("actual_repr", ""))
        if label == "solution":
            mismatch = {
                "size": 0,
                "stratum": "dataset",
                "case_index": case_idx,
                "seed": 0,
                "inputs_repr": str(d.get("inputs_repr", "")),
                "output_a_repr": "",
                "output_b_repr": "",
                "expected_repr": expected_repr,
                "actual_repr": actual_repr,
                "reason": f"{label} failed dataset case #{case_idx}: {reason}",
            }
        else:
            mismatch = {
                "size": 0,
                "stratum": "dataset",
                "case_index": case_idx,
                "seed": 0,
                "inputs_repr": str(d.get("inputs_repr", "")),
                "output_a_repr": actual_repr if label != "solution_b" else f"expected={expected_repr}",
                "output_b_repr": actual_repr if label == "solution_b" else f"expected={expected_repr}",
                "reason": f"{label} failed dataset case #{case_idx}: {reason}",
            }
        raise _WorkerMismatchError(mismatch, mismatch["reason"])

    note = str((detail or {}).get("note", "")) if detail else None
    return {
        "ok": True,
        "validation_passed": passed,
        "cases_validated": int(count),
        "note": note,
    }


def _compute_reps(est_call_ns: float, est_prep_ns: float) -> int:
    raw_reps = max(1, math.ceil(_TARGET_BATCH_NS / max(est_call_ns, 50.0)))
    if est_prep_ns > 0.0:
        prep_cap = max(1, int(_MAX_PREP_NS_PER_SAMPLE // est_prep_ns))
    else:
        prep_cap = _MAX_REPS
    return max(1, min(raw_reps, _MAX_REPS, prep_cap))


def _probe_once(
    sol: LoadedSolution,
    base_args: tuple[Any, ...],
    *,
    label: str,
    size: int,
    stratum: str,
    status_path: Path,
) -> tuple[float, float]:
    _write_status(status_path, label, size, stratum)
    try:
        t_p0 = time.perf_counter_ns()
        call_args = clone_value(base_args)
        instance = sol.solution_cls()
        fn = getattr(instance, sol.info.method_name)
        t_p1 = time.perf_counter_ns()

        t_c0 = time.perf_counter_ns()
        fn(*call_args)
        t_c1 = time.perf_counter_ns()
    except Exception as exc:
        raise _WorkerRuntimeError(
            solution_label=label,
            size=size,
            stratum=stratum,
            message=f"Runtime error in {label} (size={size}, stratum={stratum!r}): {type(exc).__name__}: {exc}",
            traceback_text=traceback.format_exc(),
        ) from exc
    return float(t_p1 - t_p0), float(t_c1 - t_c0)


def _calibrate_reps(
    sol: LoadedSolution,
    base_args: tuple[Any, ...],
    *,
    warmup: int,
    label: str,
    size: int,
    stratum: str,
    status_path: Path,
) -> tuple[int, float, float]:
    _write_status(status_path, label, size, stratum)
    n_probe = max(warmup, 1)
    prep_samples: list[float] = []
    call_samples: list[float] = []
    for _ in range(n_probe):
        prep_ns, call_ns = _probe_once(
            sol,
            base_args,
            label=label,
            size=size,
            stratum=stratum,
            status_path=status_path,
        )
        prep_samples.append(prep_ns)
        call_samples.append(call_ns)
    est_call_ns = float(statistics.median(call_samples))
    est_prep_ns = float(statistics.median(prep_samples))
    reps = _compute_reps(est_call_ns, est_prep_ns)
    return reps, est_call_ns, est_prep_ns


def _time_batched_sample(
    sol: LoadedSolution,
    sample_args: tuple[Any, ...],
    reps: int,
    *,
    label: str,
    size: int,
    stratum: str,
    status_path: Path,
) -> float:
    _write_status(status_path, label, size, stratum)
    try:
        batches = [clone_value(sample_args) for _ in range(reps)]
        instances = [sol.solution_cls() for _ in range(reps)]
        methods = [getattr(inst, sol.info.method_name) for inst in instances]
    except Exception as exc:
        raise _WorkerRuntimeError(
            solution_label=label,
            size=size,
            stratum=stratum,
            message=f"Runtime error in {label} (size={size}, stratum={stratum!r}): {type(exc).__name__}: {exc}",
            traceback_text=traceback.format_exc(),
        ) from exc

    gc.collect()
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        t0 = time.perf_counter_ns()
        for fn, call_args in zip(methods, batches):
            fn(*call_args)
        t1 = time.perf_counter_ns()
    except Exception as exc:
        raise _WorkerRuntimeError(
            solution_label=label,
            size=size,
            stratum=stratum,
            message=f"Runtime error in {label} (size={size}, stratum={stratum!r}): {type(exc).__name__}: {exc}",
            traceback_text=traceback.format_exc(),
        ) from exc
    finally:
        if gc_was_enabled:
            gc.enable()

    del batches, instances, methods
    return float(t1 - t0) / reps


def _run_measure_single(req: dict[str, Any], status_path: Path) -> dict[str, Any]:
    size = int(req["size"])
    stratum = str(req["stratum"])
    samples = int(req["samples"])
    warmup = int(req["warmup"])
    seed = int(req["seed"])
    label = str(req.get("solution_label", "solution"))

    sol = load_solution(req["solution_path"], method=req.get("method"))
    config = _load_worker_config(req, stratum)
    case_seed_0 = derive_case_seed(seed, size, stratum, 0)
    base_args_0 = _generate_case_args(
        config, size, stratum, case_seed_0, [sol.info], status_path
    )

    reps, _, _ = _calibrate_reps(
        sol,
        base_args_0,
        warmup=warmup,
        label=label,
        size=size,
        stratum=stratum,
        status_path=status_path,
    )

    raw_ns: list[float] = []
    for s in range(samples):
        if s == 0:
            sample_args = base_args_0
        else:
            case_seed = derive_case_seed(seed, size, stratum, s)
            sample_args = _generate_case_args(
                config, size, stratum, case_seed, [sol.info], status_path
            )
        raw_ns.append(
            _time_batched_sample(
                sol,
                sample_args,
                reps,
                label=label,
                size=size,
                stratum=stratum,
                status_path=status_path,
            )
        )

    current_bytes, peak_bytes = _measure_memory_single(
        sol,
        base_args_0,
        label=label,
        size=size,
        stratum=stratum,
        status_path=status_path,
    )
    return {
        "ok": True,
        "raw_ns": raw_ns,
        "inner_reps": reps,
        "current_bytes": current_bytes,
        "peak_bytes": peak_bytes,
    }


def _run_opcodes_single(req: dict[str, Any], status_path: Path) -> dict[str, Any]:
    size = int(req["size"])
    stratum = str(req["stratum"])
    seed = int(req["seed"])
    label = str(req.get("solution_label", "solution"))

    sol = load_solution(req["solution_path"], method=req.get("method"))
    config = _load_worker_config(req, stratum)
    case_seed_0 = derive_case_seed(seed, size, stratum, 0)
    base_args = _generate_case_args(
        config, size, stratum, case_seed_0, [sol.info], status_path
    )

    sol_file_raw = sol.info.file_path
    sol_path_norm = os.path.normcase(os.path.realpath(sol_file_raw))
    code_cache: dict[Any, bool] = {}

    def _is_solution_code(code: Any) -> bool:
        cached = code_cache.get(code)
        if cached is not None:
            return cached
        filename = code.co_filename
        if filename == sol_file_raw:
            matched = True
        elif not filename or filename.startswith("<"):
            matched = False
        else:
            matched = os.path.normcase(os.path.realpath(filename)) == sol_path_norm
        code_cache[code] = matched
        return matched

    def _trace_once() -> int:
        _write_status(status_path, label, size, stratum)
        try:
            instance = sol.solution_cls()
            fn = getattr(instance, sol.info.method_name)
            call_args = clone_value(base_args)
            opcode_count = 0

            def _local_trace(frame: Any, event: str, arg: Any) -> Any:
                nonlocal opcode_count
                if event == "opcode":
                    opcode_count += 1
                return _local_trace

            def _global_trace(frame: Any, event: str, arg: Any) -> Any:
                if event == "call" and _is_solution_code(frame.f_code):
                    frame.f_trace_opcodes = True
                    frame.f_trace_lines = False
                    return _local_trace
                return None

            prev_trace = sys.gettrace()
            sys.settrace(_global_trace)
            try:
                fn(*call_args)
            finally:
                sys.settrace(prev_trace)
            return opcode_count
        except Exception as exc:
            raise _WorkerRuntimeError(
                solution_label=label,
                size=size,
                stratum=stratum,
                message=(
                    f"Opcode pass failed in {label} "
                    f"(size={size}, stratum={stratum!r}): {type(exc).__name__}: {exc}"
                ),
                traceback_text=traceback.format_exc(),
            ) from exc

    # Priming pass for CPython 3.12+ lazy f_trace_opcodes / monitoring initialization,
    # followed by two measured passes to verify determinism.
    _ = _trace_once()
    run1 = _trace_once()
    run2 = _trace_once()
    agreed = run1 == run2
    return {
        "ok": True,
        "agreed": agreed,
        "opcodes": run1 if agreed else None,
        "run1_opcodes": run1,
        "run2_opcodes": run2,
    }


def _run_profile_single(req: dict[str, Any], status_path: Path) -> dict[str, Any]:
    size = int(req["size"])
    stratum = str(req["stratum"])
    seed = int(req["seed"])
    label = str(req.get("solution_label", "solution"))

    sol = load_solution(req["solution_path"], method=req.get("method"))
    config = _load_worker_config(req, stratum)
    case_seed = derive_case_seed(seed, size, stratum, 0)
    base_args = _generate_case_args(
        config, size, stratum, case_seed, [sol.info], status_path
    )

    _write_status(status_path, label, size, stratum)
    try:
        instance = sol.solution_cls()
        fn = getattr(instance, sol.info.method_name)
        call_args = clone_value(base_args)
        prof = cProfile.Profile()
        prof.enable()
        try:
            fn(*call_args)
        finally:
            prof.disable()
    except Exception as exc:
        raise _WorkerRuntimeError(
            solution_label=label,
            size=size,
            stratum=stratum,
            message=f"Profiling failed in {label} (size={size}, stratum={stratum!r}): {type(exc).__name__}: {exc}",
            traceback_text=traceback.format_exc(),
        ) from exc

    ps = pstats.Stats(prof)
    entries: list[tuple[tuple[str, int, str], int, int, float, float]] = []
    for key, val in ps.stats.items():
        cc, nc, tt, ct, _callers = val
        entries.append((key, int(cc), int(nc), float(tt), float(ct)))

    entries.sort(key=lambda item: (-item[3], -item[4], item[0][0], item[0][1], item[0][2]))
    hotspots: list[dict[str, Any]] = []
    for (filename, line, funcname), cc, nc, tt, ct in entries[:10]:
        ncalls_str = str(nc) if cc == nc else f"{nc}/{cc}"
        hotspots.append(
            {
                "function": funcname,
                "filename": filename,
                "line": int(line),
                "ncalls": ncalls_str,
                "tottime_s": tt,
                "cumtime_s": ct,
            }
        )

    return {
        "ok": True,
        "total_time_s": float(ps.total_tt),
        "hotspots": hotspots,
    }


def _run_differential_pair(req: dict[str, Any], status_path: Path) -> dict[str, Any]:
    size = int(req["size"])
    stratum = str(req["stratum"])
    seed = int(req["seed"])
    cases_per_stratum = int(req.get("cases_per_stratum", 3))

    sol_a = load_solution(req["solution_a_path"], method=req.get("method_a"))
    sol_b = load_solution(req["solution_b_path"], method=req.get("method_b"))
    config = _load_worker_config(req, stratum)

    for case_idx in range(cases_per_stratum):
        case_seed = derive_case_seed(seed, size, stratum, case_idx)
        base_args = _generate_case_args(
            config, size, stratum, case_seed, [sol_a.info, sol_b.info], status_path
        )
        orig_inputs = clone_value(base_args)

        args_a = clone_value(base_args)
        out_a = _invoke_solution(
            sol_a,
            args_a,
            label="solution_a",
            size=size,
            stratum=stratum,
            status_path=status_path,
        )
        final_a = args_a

        args_b = clone_value(base_args)
        out_b = _invoke_solution(
            sol_b,
            args_b,
            label="solution_b",
            size=size,
            stratum=stratum,
            status_path=status_path,
        )
        final_b = args_b

        _write_status(status_path, "validate", size, stratum)

        if config.validate_fn is not None:
            try:
                ok_a = _call_validate(config.validate_fn, orig_inputs, out_a, final_a)
            except Exception as exc:
                raise _WorkerRuntimeError(
                    solution_label="validate",
                    size=size,
                    stratum=stratum,
                    message=f"Config validate() failed on solution_a: {type(exc).__name__}: {exc}",
                    traceback_text=traceback.format_exc(),
                ) from exc
            if not ok_a:
                mismatch = {
                    "size": size,
                    "stratum": stratum,
                    "case_index": case_idx,
                    "seed": case_seed,
                    "inputs_repr": safe_repr(orig_inputs),
                    "output_a_repr": safe_repr(out_a if out_a is not None else final_a),
                    "output_b_repr": safe_repr(out_b if out_b is not None else final_b),
                    "reason": (
                        f"solution_a failed validate() at size={size}, "
                        f"stratum={stratum!r}, case={case_idx}"
                    ),
                }
                raise _WorkerMismatchError(mismatch, mismatch["reason"])

            try:
                ok_b = _call_validate(config.validate_fn, orig_inputs, out_b, final_b)
            except Exception as exc:
                raise _WorkerRuntimeError(
                    solution_label="validate",
                    size=size,
                    stratum=stratum,
                    message=f"Config validate() failed on solution_b: {type(exc).__name__}: {exc}",
                    traceback_text=traceback.format_exc(),
                ) from exc
            if not ok_b:
                mismatch = {
                    "size": size,
                    "stratum": stratum,
                    "case_index": case_idx,
                    "seed": case_seed,
                    "inputs_repr": safe_repr(orig_inputs),
                    "output_a_repr": safe_repr(out_a if out_a is not None else final_a),
                    "output_b_repr": safe_repr(out_b if out_b is not None else final_b),
                    "reason": (
                        f"solution_b failed validate() at size={size}, "
                        f"stratum={stratum!r}, case={case_idx}"
                    ),
                }
                raise _WorkerMismatchError(mismatch, mismatch["reason"])

        if config.compare_outputs_fn is not None:
            try:
                same = _call_compare_outputs(
                    config.compare_outputs_fn,
                    orig_inputs,
                    out_a,
                    final_a,
                    out_b,
                    final_b,
                )
            except Exception as exc:
                raise _WorkerRuntimeError(
                    solution_label="validate",
                    size=size,
                    stratum=stratum,
                    message=f"Config compare_outputs() failed: {type(exc).__name__}: {exc}",
                    traceback_text=traceback.format_exc(),
                ) from exc
            if not same:
                mismatch = {
                    "size": size,
                    "stratum": stratum,
                    "case_index": case_idx,
                    "seed": case_seed,
                    "inputs_repr": safe_repr(orig_inputs),
                    "output_a_repr": safe_repr(out_a if out_a is not None else final_a),
                    "output_b_repr": safe_repr(out_b if out_b is not None else final_b),
                    "reason": (
                        f"compare_outputs() reported mismatch at size={size}, "
                        f"stratum={stratum!r}, case={case_idx}"
                    ),
                }
                raise _WorkerMismatchError(mismatch, mismatch["reason"])
        elif config.validate_fn is None:
            if not values_equal(out_a, out_b):
                mismatch = {
                    "size": size,
                    "stratum": stratum,
                    "case_index": case_idx,
                    "seed": case_seed,
                    "inputs_repr": safe_repr(orig_inputs),
                    "output_a_repr": safe_repr(out_a),
                    "output_b_repr": safe_repr(out_b),
                    "reason": (
                        f"Outputs differ at size={size}, stratum={stratum!r}, case={case_idx}"
                    ),
                }
                raise _WorkerMismatchError(mismatch, mismatch["reason"])
            if out_a is None and out_b is None and not values_equal(final_a, final_b):
                mismatch = {
                    "size": size,
                    "stratum": stratum,
                    "case_index": case_idx,
                    "seed": case_seed,
                    "inputs_repr": safe_repr(orig_inputs),
                    "output_a_repr": safe_repr(final_a),
                    "output_b_repr": safe_repr(final_b),
                    "reason": (
                        f"Mutated in-place inputs differ (both returned None) at "
                        f"size={size}, stratum={stratum!r}, case={case_idx}"
                    ),
                }
                raise _WorkerMismatchError(mismatch, mismatch["reason"])

    return {"ok": True, "cases_checked": cases_per_stratum}


def _run_compare_pair(req: dict[str, Any], status_path: Path) -> dict[str, Any]:
    size = int(req["size"])
    stratum = str(req["stratum"])
    samples = int(req["samples"])
    warmup = int(req["warmup"])
    seed = int(req["seed"])

    sol_a = load_solution(req["solution_a_path"], method=req.get("method_a"))
    sol_b = load_solution(req["solution_b_path"], method=req.get("method_b"))
    config = _load_worker_config(req, stratum)
    case_seed_0 = derive_case_seed(seed, size, stratum, 0)
    base_args_0 = _generate_case_args(
        config, size, stratum, case_seed_0, [sol_a.info, sol_b.info], status_path
    )

    n_probe = max(warmup, 1)
    prep_a_samples: list[float] = []
    call_a_samples: list[float] = []
    prep_b_samples: list[float] = []
    call_b_samples: list[float] = []

    for p_idx in range(n_probe):
        order = ("A", "B") if (p_idx % 2 == 0) else ("B", "A")
        for label_code in order:
            if label_code == "A":
                prep_ns, call_ns = _probe_once(
                    sol_a,
                    base_args_0,
                    label="solution_a",
                    size=size,
                    stratum=stratum,
                    status_path=status_path,
                )
                prep_a_samples.append(prep_ns)
                call_a_samples.append(call_ns)
            else:
                prep_ns, call_ns = _probe_once(
                    sol_b,
                    base_args_0,
                    label="solution_b",
                    size=size,
                    stratum=stratum,
                    status_path=status_path,
                )
                prep_b_samples.append(prep_ns)
                call_b_samples.append(call_ns)

    est_a_ns = float(statistics.median(call_a_samples))
    est_prep_a_ns = float(statistics.median(prep_a_samples))
    est_b_ns = float(statistics.median(call_b_samples))
    est_prep_b_ns = float(statistics.median(prep_b_samples))

    if 0.5 <= (est_a_ns / max(est_b_ns, 1.0)) <= 2.0:
        shared_reps = _compute_reps(
            max(est_a_ns, est_b_ns),
            max(est_prep_a_ns, est_prep_b_ns),
        )
        reps_a = shared_reps
        reps_b = shared_reps
    else:
        reps_a = _compute_reps(est_a_ns, est_prep_a_ns)
        reps_b = _compute_reps(est_b_ns, est_prep_b_ns)

    raw_a_ns: list[float] = []
    raw_b_ns: list[float] = []
    for r in range(samples):
        if r == 0:
            sample_args = base_args_0
        else:
            case_seed = derive_case_seed(seed, size, stratum, r)
            sample_args = _generate_case_args(
                config, size, stratum, case_seed, [sol_a.info, sol_b.info], status_path
            )
        order = ("A", "B") if (r % 2 == 0) else ("B", "A")
        for label_code in order:
            if label_code == "A":
                raw_a_ns.append(
                    _time_batched_sample(
                        sol_a,
                        sample_args,
                        reps_a,
                        label="solution_a",
                        size=size,
                        stratum=stratum,
                        status_path=status_path,
                    )
                )
            else:
                raw_b_ns.append(
                    _time_batched_sample(
                        sol_b,
                        sample_args,
                        reps_b,
                        label="solution_b",
                        size=size,
                        stratum=stratum,
                        status_path=status_path,
                    )
                )

    cur_a, peak_a = _measure_memory_single(
        sol_a,
        base_args_0,
        label="solution_a",
        size=size,
        stratum=stratum,
        status_path=status_path,
    )
    cur_b, peak_b = _measure_memory_single(
        sol_b,
        base_args_0,
        label="solution_b",
        size=size,
        stratum=stratum,
        status_path=status_path,
    )

    return {
        "ok": True,
        "raw_a_ns": raw_a_ns,
        "raw_b_ns": raw_b_ns,
        "inner_reps_a": reps_a,
        "inner_reps_b": reps_b,
        "mem_a": {"current_bytes": cur_a, "peak_bytes": peak_a},
        "mem_b": {"current_bytes": cur_b, "peak_bytes": peak_b},
    }


def _dispatch(req: dict[str, Any], status_path: Path) -> dict[str, Any]:
    limit = req.get("recursion_limit")
    prev_limit: int | None = None
    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 50:
            raise ConfigValidationError(
                f"recursion_limit must be an integer >= 50, got {limit!r}"
            )
        prev_limit = sys.getrecursionlimit()
        sys.setrecursionlimit(limit)

    try:
        mode = req.get("mode")
        if mode == "validate_single":
            return _run_validate_single(req, status_path)
        if mode == "validate_dataset":
            return _run_validate_dataset(req, status_path)
        if mode == "measure_single":
            return _run_measure_single(req, status_path)
        if mode == "opcodes_single":
            return _run_opcodes_single(req, status_path)
        if mode == "profile_single":
            return _run_profile_single(req, status_path)
        if mode == "differential_pair":
            return _run_differential_pair(req, status_path)
        if mode == "compare_pair":
            return _run_compare_pair(req, status_path)
        raise ConfigValidationError(f"Unknown worker mode: {mode!r}")
    finally:
        if prev_limit is not None:
            sys.setrecursionlimit(prev_limit)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 3:
        sys.stderr.write(
            "Usage: python3 -m leetbench._worker <request_json_path> <result_json_path> <status_path>\n"
        )
        return 2

    request_path = Path(args[0])
    result_path = Path(args[1])
    status_path = Path(args[2])

    req: dict[str, Any] = {}
    try:
        req = json.loads(request_path.read_text(encoding="utf-8"))
        size = int(req.get("size", 0))
        stratum = str(req.get("stratum", ""))
        _write_status(status_path, "init", size, stratum)

        with contextlib.redirect_stdout(io.StringIO()):
            payload = _dispatch(req, status_path)

        _write_result(result_path, payload)
        return 0
    except ConfigValidationError as exc:
        _write_result(
            result_path,
            {
                "ok": False,
                "error_type": "ConfigValidationError",
                "message": str(exc),
            },
        )
        return 0
    except SolutionDiscoveryError as exc:
        _write_result(
            result_path,
            {
                "ok": False,
                "error_type": "SolutionDiscoveryError",
                "message": str(exc),
            },
        )
        return 0
    except _WorkerMismatchError as exc:
        _write_result(
            result_path,
            {
                "ok": False,
                "error_type": "DifferentialMismatchError",
                "message": str(exc),
                "mismatch": exc.mismatch,
            },
        )
        return 0
    except _WorkerRuntimeError as exc:
        _write_result(
            result_path,
            {
                "ok": False,
                "error_type": "BenchmarkRuntimeError",
                "message": str(exc),
                "solution_label": exc.solution_label,
                "size": exc.size,
                "stratum": exc.stratum,
                "traceback_text": exc.traceback_text,
            },
        )
        return 0
    except Exception as exc:
        _write_result(
            result_path,
            {
                "ok": False,
                "error_type": "BenchmarkRuntimeError",
                "message": f"Unexpected worker error: {type(exc).__name__}: {exc}",
                "solution_label": str(req.get("solution_label", "solution")),
                "size": int(req.get("size", 0)),
                "stratum": str(req.get("stratum", "")),
                "traceback_text": traceback.format_exc(),
            },
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
