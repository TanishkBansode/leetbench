from __future__ import annotations

import atexit
import contextlib
import gc
import io
import json
import os
import random
import signal
import sys
import threading
import traceback
import tracemalloc
from pathlib import Path
from typing import Any, Final

from leetbench.bench_core import (
    CALIBRATION_PROBE_INSTANCES as _CALIBRATION_PROBE_INSTANCES,
    DEFAULT_CALIBRATION_EARLY_EXIT_NS as _CALIBRATION_EARLY_EXIT_NS,
    DEFAULT_MAX_PREP_NS_PER_SAMPLE as _MAX_PREP_NS_PER_SAMPLE,
    DEFAULT_MAX_REPS as _MAX_REPS,
    DEFAULT_TARGET_BATCH_NS as _TARGET_BATCH_NS,
    MonitoringUnavailable as _MonitoringUnavailable,
    WorkerMismatchError as _WorkerMismatchError,
    WorkerRuntimeError as _WorkerRuntimeError,
    build_probe_args as _core_build_probe_args,
    calibrate_pair_reps as _core_calibrate_pair_reps,
    calibrate_reps as _core_calibrate_reps,
    calibrate_reps_for_instances as _core_calibrate_reps_for_instances,
    call_compare_outputs as _call_compare_outputs,
    call_validate as _call_validate,
    clear_method_caches as _clear_method_caches,
    compute_reps as _compute_reps,
    derive_case_seed,
    generate_case_args as _core_generate_case_args,
    invoke_solution as _core_invoke_solution,
    make_mismatch as _make_mismatch,
    measure_memory_single as _core_measure_memory_single,
    positional_arity_info as _positional_arity_info,
    probe_mutates_input as _core_probe_mutates_input,
    probe_once as _core_probe_once,
    run_compare_pair_core as _core_run_compare_pair,
    run_differential_pair_core as _core_run_differential_pair,
    run_measure_single_core as _core_run_measure_single,
    run_opcodes_single_core as _core_run_opcodes_single,
    run_profile_single_core as _core_run_profile_single,
    run_validate_dataset_core as _core_run_validate_dataset,
    run_validate_single_core as _core_run_validate_single,
    time_batched_sample as _core_time_batched_sample,
    validate_args_for_solution as _validate_args_for_solution,
)
from leetbench.discovery import (
    _accepts_arity,
    _apply_unordered_to_loaded,
    clear_loaded_module_cache,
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

_MAX_ERROR_TEXT_BYTES: Final[int] = 65_536
_TRUNCATION_SUFFIX: Final[str] = "\n... [truncated]"
_TRACKED_SIGNALS: Final[tuple[int, ...]] = (
    signal.SIGINT,
    signal.SIGTERM,
    *((signal.SIGALRM,) if hasattr(signal, "SIGALRM") else ()),
)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp_path = path.with_name(f".{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh)
        fh.flush()
    os.replace(tmp_path, path)


def _write_status(status_path: Path, stage: str, size: int, stratum: str) -> None:
    _write_json_atomic(status_path, {"stage": stage, "size": size, "stratum": stratum})


def _make_status_cb(status_path: Path):
    def _cb(stage: str, size: int, stratum: str) -> None:
        _write_status(status_path, stage, size, stratum)

    return _cb


def _write_result(result_path: Path, payload: dict[str, Any]) -> None:
    _write_json_atomic(result_path, payload)


def _generate_case_args(
    config: LoadedConfig,
    size: int,
    stratum: str,
    case_seed: int,
    solutions: list[SolutionInfo],
    status_path: Path,
) -> tuple[Any, ...]:
    return _core_generate_case_args(
        config,
        size,
        stratum,
        case_seed,
        solutions,
        status_cb=_make_status_cb(status_path),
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


def _invoke_solution(
    sol: LoadedSolution,
    call_args: tuple[Any, ...],
    *,
    label: str,
    size: int,
    stratum: str,
    status_path: Path,
) -> Any:
    return _core_invoke_solution(
        sol,
        call_args,
        label=label,
        size=size,
        stratum=stratum,
        status_cb=_make_status_cb(status_path),
    )


def _measure_memory_single(
    sol: LoadedSolution,
    base_args: tuple[Any, ...],
    *,
    label: str,
    size: int,
    stratum: str,
    status_path: Path,
) -> tuple[int, int]:
    return _core_measure_memory_single(
        sol,
        base_args,
        label=label,
        size=size,
        stratum=stratum,
        status_cb=_make_status_cb(status_path),
    )


def _run_validate_single(req: dict[str, Any], status_path: Path) -> dict[str, Any]:
    size = int(req["size"])
    stratum = str(req["stratum"])
    seed = int(req["seed"])
    cases_per_stratum = int(req.get("cases_per_stratum", 3))
    label = str(req.get("solution_label", "solution"))

    sol = load_solution(req["solution_path"], method=req.get("method"))
    config = _load_worker_config(req, stratum)
    return _core_run_validate_single(
        sol,
        config,
        size=size,
        stratum=stratum,
        seed=seed,
        cases_per_stratum=cases_per_stratum,
        label=label,
        status_cb=_make_status_cb(status_path),
    )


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

    return _core_run_validate_dataset(
        sol,
        cases,
        param_types=eff_param_types,
        return_type=eff_return_type,
        unordered=bool(config.unordered or req.get("unordered", False)),
        input_type=eff_input_type,
        problem_slug=config.problem_slug,
        label=label,
        status_cb=_make_status_cb(status_path),
    )


def _probe_mutates_input(
    sol: LoadedSolution,
    base_args: tuple[Any, ...],
    *,
    label: str,
    size: int,
    stratum: str,
    status_path: Path,
) -> bool:
    return _core_probe_mutates_input(
        sol,
        base_args,
        label=label,
        size=size,
        stratum=stratum,
        status_cb=_make_status_cb(status_path),
    )


def _build_probe_args(
    config: LoadedConfig,
    size: int,
    stratum: str,
    seed: int,
    solutions: list[SolutionInfo],
    status_path: Path,
    base_args_0: tuple[Any, ...],
    samples: int,
) -> list[tuple[Any, ...]]:
    return _core_build_probe_args(
        config,
        size,
        stratum,
        seed,
        solutions,
        base_args_0,
        samples,
        status_cb=_make_status_cb(status_path),
    )


def _probe_once(
    sol: LoadedSolution,
    base_args: tuple[Any, ...],
    *,
    label: str,
    size: int,
    stratum: str,
    status_path: Path,
) -> tuple[float, float]:
    return _core_probe_once(
        sol,
        base_args,
        label=label,
        size=size,
        stratum=stratum,
        status_cb=_make_status_cb(status_path),
    )


def _make_probe_fn(status_path: Path):
    def _bound_probe(
        sol: LoadedSolution,
        probe_args: tuple[Any, ...],
        *,
        label: str,
        size: int,
        stratum: str,
    ) -> tuple[float, float]:
        return _probe_once(
            sol,
            probe_args,
            label=label,
            size=size,
            stratum=stratum,
            status_path=status_path,
        )

    return _bound_probe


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
    return _core_calibrate_reps(
        sol,
        base_args,
        warmup=warmup,
        label=label,
        size=size,
        stratum=stratum,
        status_cb=_make_status_cb(status_path),
        probe_fn=_make_probe_fn(status_path),
    )


def _calibrate_reps_for_instances(
    sol: LoadedSolution,
    probe_args_list: list[tuple[Any, ...]],
    *,
    warmup: int,
    label: str,
    size: int,
    stratum: str,
    status_path: Path,
) -> tuple[int, float, float]:
    return _core_calibrate_reps_for_instances(
        sol,
        probe_args_list,
        warmup=warmup,
        label=label,
        size=size,
        stratum=stratum,
        status_cb=_make_status_cb(status_path),
        probe_fn=_make_probe_fn(status_path),
    )


def _calibrate_pair_reps(
    sol_a: LoadedSolution,
    sol_b: LoadedSolution,
    probe_args_list: list[tuple[Any, ...]],
    *,
    warmup: int,
    size: int,
    stratum: str,
    status_path: Path,
) -> tuple[int, int]:
    return _core_calibrate_pair_reps(
        sol_a,
        sol_b,
        probe_args_list,
        warmup=warmup,
        size=size,
        stratum=stratum,
        status_cb=_make_status_cb(status_path),
        probe_fn=_make_probe_fn(status_path),
    )


def _time_batched_sample(
    sol: LoadedSolution,
    sample_args: tuple[Any, ...],
    reps: int,
    *,
    label: str,
    size: int,
    stratum: str,
    status_path: Path,
    reuse_args: bool = False,
) -> float:
    return _core_time_batched_sample(
        sol,
        sample_args,
        reps,
        label=label,
        size=size,
        stratum=stratum,
        status_cb=_make_status_cb(status_path),
        reuse_args=reuse_args,
    )


def _run_measure_single(req: dict[str, Any], status_path: Path) -> dict[str, Any]:
    size = int(req["size"])
    stratum = str(req["stratum"])
    samples = int(req["samples"])
    warmup = int(req["warmup"])
    seed = int(req["seed"])
    label = str(req.get("solution_label", "solution"))

    sol = load_solution(req["solution_path"], method=req.get("method"))
    config = _load_worker_config(req, stratum)
    return _core_run_measure_single(
        sol,
        config,
        size=size,
        stratum=stratum,
        samples=samples,
        warmup=warmup,
        seed=seed,
        label=label,
        status_cb=_make_status_cb(status_path),
        probe_fn=_make_probe_fn(status_path),
    )


def _run_opcodes_single(req: dict[str, Any], status_path: Path) -> dict[str, Any]:
    size = int(req["size"])
    stratum = str(req["stratum"])
    seed = int(req["seed"])
    label = str(req.get("solution_label", "solution"))

    sol = load_solution(req["solution_path"], method=req.get("method"))
    config = _load_worker_config(req, stratum)
    return _core_run_opcodes_single(
        sol,
        config,
        size=size,
        stratum=stratum,
        seed=seed,
        label=label,
        status_cb=_make_status_cb(status_path),
    )


def _run_profile_single(req: dict[str, Any], status_path: Path) -> dict[str, Any]:
    size = int(req["size"])
    stratum = str(req["stratum"])
    seed = int(req["seed"])
    label = str(req.get("solution_label", "solution"))

    sol = load_solution(req["solution_path"], method=req.get("method"))
    config = _load_worker_config(req, stratum)
    return _core_run_profile_single(
        sol,
        config,
        size=size,
        stratum=stratum,
        seed=seed,
        label=label,
        status_cb=_make_status_cb(status_path),
    )


def _run_differential_pair(req: dict[str, Any], status_path: Path) -> dict[str, Any]:
    size = int(req["size"])
    stratum = str(req["stratum"])
    seed = int(req["seed"])
    cases_per_stratum = int(req.get("cases_per_stratum", 3))

    sol_a = load_solution(req["solution_a_path"], method=req.get("method_a"))
    sol_b = load_solution(req["solution_b_path"], method=req.get("method_b"))
    config = _load_worker_config(req, stratum)
    return _core_run_differential_pair(
        sol_a,
        sol_b,
        config,
        size=size,
        stratum=stratum,
        seed=seed,
        cases_per_stratum=cases_per_stratum,
        status_cb=_make_status_cb(status_path),
    )


def _run_compare_pair(req: dict[str, Any], status_path: Path) -> dict[str, Any]:
    size = int(req["size"])
    stratum = str(req["stratum"])
    samples = int(req["samples"])
    warmup = int(req["warmup"])
    seed = int(req["seed"])

    sol_a = load_solution(req["solution_a_path"], method=req.get("method_a"))
    sol_b = load_solution(req["solution_b_path"], method=req.get("method_b"))
    config = _load_worker_config(req, stratum)
    return _core_run_compare_pair(
        sol_a,
        sol_b,
        config,
        size=size,
        stratum=stratum,
        samples=samples,
        warmup=warmup,
        seed=seed,
        status_cb=_make_status_cb(status_path),
        probe_fn=_make_probe_fn(status_path),
    )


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


def _truncate_error_text(text: str, limit: int = _MAX_ERROR_TEXT_BYTES) -> str:
    if len(text) * 4 <= limit:
        return text
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= limit:
        return text
    return encoded[:limit].decode("utf-8", errors="ignore") + _TRUNCATION_SUFFIX


def _safe_req_size(req: dict[str, Any]) -> int:
    raw = req.get("size", 0)
    if isinstance(raw, bool):
        return int(raw)
    try:
        return int(raw)
    except (TypeError, ValueError):
        return 0


def _truncate_mismatch(mismatch: dict[str, Any]) -> dict[str, Any]:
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


def _execute_request(req: dict[str, Any], status_path: Path) -> dict[str, Any]:
    """Execute one worker request with stdout capture and error serialization."""
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            size = int(req.get("size", 0))
            stratum = str(req.get("stratum", ""))
            _write_status(status_path, "init", size, stratum)
            return _dispatch(req, status_path)
    except (ConfigValidationError, SolutionDiscoveryError) as exc:
        return {
            "ok": False,
            "error_type": type(exc).__name__,
            "message": _truncate_error_text(str(exc)),
        }
    except _WorkerMismatchError as exc:
        return {
            "ok": False,
            "error_type": "DifferentialMismatchError",
            "message": _truncate_error_text(str(exc)),
            "mismatch": _truncate_mismatch(exc.mismatch),
        }
    except _WorkerRuntimeError as exc:
        return {
            "ok": False,
            "error_type": "BenchmarkRuntimeError",
            "message": _truncate_error_text(str(exc)),
            "solution_label": exc.solution_label,
            "size": exc.size,
            "stratum": exc.stratum,
            "traceback_text": _truncate_error_text(exc.traceback_text),
        }
    except Exception as exc:
        return {
            "ok": False,
            "error_type": "BenchmarkRuntimeError",
            "message": _truncate_error_text(
                f"Unexpected worker error: {type(exc).__name__}: {exc}"
            ),
            "solution_label": str(req.get("solution_label", "solution")),
            "size": _safe_req_size(req),
            "stratum": str(req.get("stratum", "")),
            "traceback_text": _truncate_error_text(traceback.format_exc()),
        }


def _stdio_fd_identities() -> tuple[tuple[int, int] | None, ...]:
    idents: list[tuple[int, int] | None] = []
    for fd in (0, 1, 2):
        try:
            st = os.fstat(fd)
            idents.append((st.st_dev, st.st_ino))
        except OSError:
            idents.append(None)
    return tuple(idents)


def _snapshot_interpreter_state() -> dict[str, Any]:
    try:
        base_cwd: str | None = os.getcwd()
    except OSError:
        base_cwd = None
    has_monitoring = sys.version_info >= (3, 12) and hasattr(sys, "monitoring")
    return {
        "recursion_limit": sys.getrecursionlimit(),
        "gc_enabled": gc.isenabled(),
        "gc_threshold": gc.get_threshold(),
        "gc_debug": gc.get_debug(),
        "gc_freeze_count": gc.get_freeze_count(),
        "cwd": base_cwd,
        "environ": dict(os.environ),
        "sys_path": list(sys.path),
        "meta_path": list(sys.meta_path),
        "path_hooks": list(sys.path_hooks),
        "sys_modules_keys": frozenset(sys.modules.keys()),
        "stdin": sys.stdin,
        "stdout": sys.stdout,
        "stderr": sys.stderr,
        "stdio_idents": _stdio_fd_identities(),
        "trace": sys.gettrace(),
        "profile": sys.getprofile(),
        "signals": {sig: signal.getsignal(sig) for sig in _TRACKED_SIGNALS},
        "int_digits": (
            sys.get_int_max_str_digits()
            if hasattr(sys, "get_int_max_str_digits")
            else None
        ),
        "monitoring": (
            tuple(sys.monitoring.get_tool(i) for i in range(6))
            if has_monitoring
            else None
        ),
        "active_threads": threading.active_count(),
        "atexit_count": (
            atexit._ncallbacks() if hasattr(atexit, "_ncallbacks") else None
        ),
        "random_state": random.getstate(),
    }


def _clean_and_check_dirty(base: dict[str, Any]) -> bool:
    """Clear worker module caches and return True if interpreter state drifted."""
    dirty = False
    clear_loaded_module_cache()

    if tracemalloc.is_tracing():
        dirty = True
        tracemalloc.stop()
        tracemalloc.clear_traces()

    base_keys: frozenset[str] = base["sys_modules_keys"]
    stdlib_names = sys.stdlib_module_names
    for mod_name in sys.modules.keys() - base_keys:
        if mod_name == "leetbench" or mod_name.startswith(("leetbench.", "_leetbench_")):
            continue
        root = mod_name.split(".", 1)[0]
        if root not in stdlib_names:
            dirty = True
            break

    if sys.getrecursionlimit() != base["recursion_limit"]:
        dirty = True
        with contextlib.suppress(Exception):
            sys.setrecursionlimit(base["recursion_limit"])

    if gc.isenabled() != base["gc_enabled"]:
        dirty = True
        if base["gc_enabled"]:
            gc.enable()
        else:
            gc.disable()
    if (
        gc.get_threshold() != base["gc_threshold"]
        or gc.get_debug() != base["gc_debug"]
        or gc.get_freeze_count() != base["gc_freeze_count"]
    ):
        dirty = True

    if sys.gettrace() is not base["trace"]:
        dirty = True
        sys.settrace(base["trace"])
    if sys.getprofile() is not base["profile"]:
        dirty = True
        sys.setprofile(base["profile"])

    try:
        cur_cwd: str | None = os.getcwd()
    except OSError:
        cur_cwd = None
        dirty = True
    if cur_cwd != base["cwd"]:
        dirty = True

    if (
        os.environ != base["environ"]
        or sys.path != base["sys_path"]
        or sys.meta_path != base["meta_path"]
        or sys.path_hooks != base["path_hooks"]
    ):
        dirty = True

    if (
        sys.stdin is not base["stdin"]
        or sys.stdout is not base["stdout"]
        or sys.stderr is not base["stderr"]
        or _stdio_fd_identities() != base["stdio_idents"]
    ):
        dirty = True

    for sig, base_handler in base["signals"].items():
        if signal.getsignal(sig) != base_handler:
            dirty = True
            break

    if hasattr(signal, "ITIMER_REAL"):
        try:
            if signal.getitimer(signal.ITIMER_REAL) != (0.0, 0.0):
                dirty = True
                signal.setitimer(signal.ITIMER_REAL, 0.0, 0.0)
        except OSError:
            dirty = True

    if base["int_digits"] is not None and sys.get_int_max_str_digits() != base["int_digits"]:
        dirty = True

    if base["monitoring"] is not None:
        cur_monitoring = tuple(sys.monitoring.get_tool(i) for i in range(6))
        if cur_monitoring != base["monitoring"]:
            dirty = True

    if threading.active_count() != base["active_threads"]:
        dirty = True

    if base["atexit_count"] is not None and atexit._ncallbacks() != base["atexit_count"]:
        dirty = True

    if random.getstate() != base["random_state"]:
        dirty = True

    return dirty


def _write_all(stream: io.FileIO, data: bytes) -> None:
    view = memoryview(data)
    total = len(view)
    written = 0
    while written < total:
        n = stream.write(view[written:])
        if not n:
            raise OSError("Short write returned 0 bytes")
        written += n


def _encode_jsonl_envelope(envelope: dict[str, Any]) -> bytes:
    try:
        return (
            json.dumps(envelope, ensure_ascii=True, allow_nan=False).encode("ascii")
            + b"\n"
        )
    except (ValueError, TypeError) as exc:
        payload = envelope.get("payload")
        label = (
            str(payload.get("solution_label", "solution"))
            if isinstance(payload, dict)
            else "solution"
        )
        raw_size = payload.get("size", 0) if isinstance(payload, dict) else 0
        size = (
            raw_size
            if isinstance(raw_size, int) and not isinstance(raw_size, bool)
            else 0
        )
        stratum = (
            str(payload.get("stratum", "")) if isinstance(payload, dict) else ""
        )
        fallback = {
            "ok": True,
            "payload": {
                "ok": False,
                "error_type": "BenchmarkRuntimeError",
                "message": _truncate_error_text(
                    f"Non-serializable worker response: {type(exc).__name__}: {exc}"
                ),
                "solution_label": label,
                "size": size,
                "stratum": stratum,
                "traceback_text": "",
            },
            "dirty": bool(envelope.get("dirty", False)),
        }
        return (
            json.dumps(fallback, ensure_ascii=True, allow_nan=False).encode("ascii")
            + b"\n"
        )


def _error_envelope(message: str, *, dirty: bool = False) -> dict[str, Any]:
    return {
        "ok": True,
        "payload": {
            "ok": False,
            "error_type": "BenchmarkRuntimeError",
            "message": _truncate_error_text(message),
            "solution_label": "solution",
            "size": 0,
            "stratum": "",
            "traceback_text": "",
        },
        "dirty": dirty,
    }


def _run_server(req_fd: int, resp_fd: int) -> int:
    req_stream: io.FileIO | None = None
    resp_stream: io.FileIO | None = None
    try:
        os.set_inheritable(req_fd, False)
        os.set_inheritable(resp_fd, False)
        req_stream = os.fdopen(req_fd, "rb", buffering=0)
        resp_stream = os.fdopen(resp_fd, "wb", buffering=0)
    except OSError as exc:
        if req_stream is not None:
            with contextlib.suppress(OSError):
                req_stream.close()
        if resp_stream is not None:
            with contextlib.suppress(OSError):
                resp_stream.close()
        sys.stderr.write(f"Failed to open server IPC pipes: {exc}\n")
        return 2

    base_state = _snapshot_interpreter_state()
    buf = bytearray()

    def _send(envelope: dict[str, Any]) -> bool:
        encoded = _encode_jsonl_envelope(envelope)
        try:
            _write_all(resp_stream, encoded)
            resp_stream.flush()
            return True
        except OSError:
            return False

    try:
        try:
            _write_all(resp_stream, b'{"ready":true}\n')
            resp_stream.flush()
        except OSError:
            return 0

        while True:
            while True:
                nl = buf.find(b"\n")
                if nl == -1:
                    break
                raw_line = bytes(buf[:nl])
                del buf[: nl + 1]
                if not raw_line:
                    if not _send(_error_envelope("Empty worker request line")):
                        return 0
                    continue
                try:
                    msg = json.loads(raw_line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    if not _send(_error_envelope(f"Invalid worker request JSON: {exc}")):
                        return 0
                    continue
                if not isinstance(msg, dict):
                    if not _send(_error_envelope("Worker request envelope must be a dict")):
                        return 0
                    continue
                if msg.get("cmd") == "shutdown":
                    return 0
                req = msg.get("req")
                status_path = msg.get("status_path")
                if (
                    not isinstance(req, dict)
                    or not isinstance(status_path, str)
                    or not status_path
                ):
                    if not _send(
                        _error_envelope(
                            "Worker request envelope must include dict 'req' and non-empty str 'status_path'"
                        )
                    ):
                        return 0
                    continue

                payload = _execute_request(req, Path(status_path))
                dirty = _clean_and_check_dirty(base_state)
                if not _send({"ok": True, "payload": payload, "dirty": dirty}):
                    return 0
                if dirty:
                    return 0

            try:
                chunk = req_stream.read(65536)
            except OSError:
                return 0
            if not chunk:
                return 0
            buf.extend(chunk)
    finally:
        with contextlib.suppress(OSError):
            req_stream.close()
        with contextlib.suppress(OSError):
            resp_stream.close()


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args and args[0] == "--server":
        if len(args) != 3:
            sys.stderr.write(
                "Usage: python3 -m leetbench._worker --server <req_fd> <resp_fd>\n"
            )
            return 2
        try:
            req_fd = int(args[1])
            resp_fd = int(args[2])
        except ValueError:
            sys.stderr.write("Invalid file descriptor arguments for --server\n")
            return 2
        if req_fd < 0 or resp_fd < 0 or req_fd == resp_fd:
            sys.stderr.write(
                "File descriptors for --server must be distinct non-negative integers\n"
            )
            return 2
        return _run_server(req_fd, resp_fd)

    if len(args) != 3:
        sys.stderr.write(
            "Usage: python3 -m leetbench._worker <request_json_path> <result_json_path> <status_path>\n"
        )
        return 2

    request_path = Path(args[0])
    result_path = Path(args[1])
    status_path = Path(args[2])

    try:
        req = json.loads(request_path.read_text(encoding="utf-8"))
        if not isinstance(req, dict):
            raise ConfigValidationError("Worker request JSON must be an object")
    except (ConfigValidationError, SolutionDiscoveryError) as exc:
        _write_result(
            result_path,
            {
                "ok": False,
                "error_type": type(exc).__name__,
                "message": _truncate_error_text(str(exc)),
            },
        )
        return 0
    except Exception as exc:
        _write_result(
            result_path,
            {
                "ok": False,
                "error_type": "BenchmarkRuntimeError",
                "message": _truncate_error_text(
                    f"Unexpected worker error: {type(exc).__name__}: {exc}"
                ),
                "solution_label": "solution",
                "size": 0,
                "stratum": "",
                "traceback_text": _truncate_error_text(traceback.format_exc()),
            },
        )
        return 0

    payload = _execute_request(req, status_path)
    _write_result(result_path, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
