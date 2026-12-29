from __future__ import annotations

import atexit
import contextlib
import cProfile
import functools
import gc
import hashlib
import inspect
import io
import json
import math
import os
import pstats
import random
import signal
import statistics
import sys
import threading
import time
import traceback
import tracemalloc
import types
from pathlib import Path
from typing import Any, Final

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
from leetbench.structures import clone_value, safe_repr, values_equal

_TARGET_BATCH_NS: Final[float] = 1_000_000.0
_CALIBRATION_EARLY_EXIT_NS: Final[float] = 4.0 * _TARGET_BATCH_NS
_MAX_REPS: Final[int] = 512
_MAX_PREP_NS_PER_SAMPLE: Final[float] = 25_000_000.0
_MAX_ERROR_TEXT_BYTES: Final[int] = 65_536
_TRUNCATION_SUFFIX: Final[str] = "\n... [truncated]"
_TRACKED_SIGNALS: Final[tuple[int, ...]] = (
    signal.SIGINT,
    signal.SIGTERM,
    *((signal.SIGALRM,) if hasattr(signal, "SIGALRM") else ()),
)
# Distinct instances (seeds 0..k-1) used only to calibrate inner reps. Timing
# samples themselves reuse instance 0 (see _run_measure_single), but
# calibration must not trust that single instance: it can be an early-exit
# outlier (e.g. valid-parens failing on char 0) that is orders of magnitude
# cheaper than typical instances at the same size.
_CALIBRATION_PROBE_INSTANCES: Final[int] = 3


def derive_case_seed(
    base_seed: int,
    size: int,
    stratum: str,
    case_index: int = 0,
) -> int:
    """Derive a cross-process deterministic seed using SHA-256."""
    payload = f"{base_seed}:{size}:{stratum}:{case_index}".encode()
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big")


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp_path = path.with_name(f".{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh)
        fh.flush()
    os.replace(tmp_path, path)


def _write_status(status_path: Path, stage: str, size: int, stratum: str) -> None:
    _write_json_atomic(status_path, {"stage": stage, "size": size, "stratum": stratum})


def _write_result(result_path: Path, payload: dict[str, Any]) -> None:
    _write_json_atomic(result_path, payload)


def _make_mismatch(
    *,
    size: int,
    stratum: str,
    case_idx: int,
    case_seed: int,
    orig_inputs: tuple[Any, ...],
    output_a_repr: str,
    output_b_repr: str,
    reason: str,
) -> dict[str, Any]:
    return {
        "size": size,
        "stratum": stratum,
        "case_index": case_idx,
        "seed": case_seed,
        "inputs_repr": safe_repr(orig_inputs),
        "output_a_repr": output_a_repr,
        "output_b_repr": output_b_repr,
        "reason": reason,
    }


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


class _MonitoringUnavailable(Exception):
    """sys.monitoring opcode counting could not be set up (pre-execution)."""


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
            mismatch = _make_mismatch(
                size=size,
                stratum=stratum,
                case_idx=case_idx,
                case_seed=case_seed,
                orig_inputs=orig_inputs,
                output_a_repr=safe_repr(out if out is not None else final_inputs),
                output_b_repr="",
                reason=(
                    f"Validation failed for {label} at size={size}, "
                    f"stratum={stratum!r}, case={case_idx}"
                ),
            )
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


def _clear_method_caches(solution_cls: Any) -> None:
    """Clear ``functools.cache``/``lru_cache`` caches on Solution methods.

    A fresh ``Solution()`` per rep does not isolate class-level caches: the
    cache key includes ``self``, so every instance is retained by the cache
    forever, and a cached helper would silently turn later reps into dict
    lookups. Clearing at sample boundaries (outside the timed region) keeps
    both memory and timing honest.
    """
    cls = getattr(solution_cls, "solution_cls", solution_cls)
    cleared: set[int] = set()
    for klass in getattr(cls, "__mro__", (cls,)):
        for attr in list(vars(klass).values()):
            # Unwrap classmethod/staticmethod descriptors when present.
            target = getattr(attr, "__func__", attr)
            for candidate in (attr, target):
                cache_clear = getattr(candidate, "cache_clear", None)
                if callable(cache_clear) and id(candidate) not in cleared:
                    cleared.add(id(candidate))
                    with contextlib.suppress(Exception):
                        cache_clear()


def _probe_mutates_input(
    sol: LoadedSolution,
    base_args: tuple[Any, ...],
    *,
    label: str,
    size: int,
    stratum: str,
    status_path: Path,
) -> bool:
    """Return True if one fresh-instance call mutates its arguments.

    Runs once per cell on a clone, outside any timer. The pristine snapshot
    is compared with the post-call arguments, so aliased return values do
    not matter. A comparison failure is treated conservatively as mutating
    (clone per rep). Class-level method caches are cleared afterwards so
    the probe cannot warm caches for the timed samples.
    """
    _write_status(status_path, label, size, stratum)
    pristine = clone_value(base_args)
    call_args = clone_value(base_args)
    try:
        instance = sol.solution_cls()
        fn = getattr(instance, sol.info.method_name)
        fn(*call_args)
    except Exception as exc:
        raise _WorkerRuntimeError(
            solution_label=label,
            size=size,
            stratum=stratum,
            message=f"Runtime error in {label} (size={size}, stratum={stratum!r}): {type(exc).__name__}: {exc}",
            traceback_text=traceback.format_exc(),
        ) from exc
    finally:
        _clear_method_caches(sol.solution_cls)
    try:
        return not values_equal(pristine, call_args)
    except Exception:
        return True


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
    """Instance pool for calibration only (seeds 0..k-1, k <= samples)."""
    n_probes = min(_CALIBRATION_PROBE_INSTANCES, max(1, samples))
    probes = [base_args_0]
    for idx in range(1, n_probes):
        probes.append(
            _generate_case_args(
                config,
                size,
                stratum,
                derive_case_seed(seed, size, stratum, idx),
                solutions,
                status_path,
            )
        )
    return probes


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
    """Calibrate reps from the median per-call time across probe instances.

    Runs round 0 across all probe instances first; ``warmup`` rounds beyond
    round 0 are short-circuited once the round-0 median is
    ``>= _CALIBRATION_EARLY_EXIT_NS`` (4 ms). Otherwise runs all
    ``max(warmup, 1)`` rounds so the median over all probes (instances x
    repetitions) stays robust to one atypical instance.
    """
    _write_status(status_path, label, size, stratum)
    n_probe = max(warmup, 1)
    prep_samples: list[float] = []
    call_samples: list[float] = []
    for probe_args in probe_args_list:
        prep_ns, call_ns = _probe_once(
            sol,
            probe_args,
            label=label,
            size=size,
            stratum=stratum,
            status_path=status_path,
        )
        prep_samples.append(prep_ns)
        call_samples.append(call_ns)
    if (
        n_probe > 1
        and call_samples
        and float(statistics.median(call_samples)) < _CALIBRATION_EARLY_EXIT_NS
    ):
        for _ in range(n_probe - 1):
            for probe_args in probe_args_list:
                prep_ns, call_ns = _probe_once(
                    sol,
                    probe_args,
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
    """Pair calibration across probe instances, alternating A/B order.

    Runs round 0 across all probe instances first; for each solution,
    ``warmup`` rounds beyond round 0 are short-circuited once its round-0
    median is ``>= _CALIBRATION_EARLY_EXIT_NS`` (4 ms). The prep estimate
    stays the per-call clone+construct median even when inner reps later
    reuse one clone: it is a conservative upper bound for the reusable case,
    so the prep cap remains safe.
    """
    n_probe = max(warmup, 1)
    prep_a_samples: list[float] = []
    call_a_samples: list[float] = []
    prep_b_samples: list[float] = []
    call_b_samples: list[float] = []
    probe_idx = 0

    def _run_probe_step(probe_args: tuple[Any, ...], order: tuple[str, ...]) -> None:
        for label_code in order:
            if label_code == "A":
                prep_ns, call_ns = _probe_once(
                    sol_a,
                    probe_args,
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
                    probe_args,
                    label="solution_b",
                    size=size,
                    stratum=stratum,
                    status_path=status_path,
                )
                prep_b_samples.append(prep_ns)
                call_b_samples.append(call_ns)

    for probe_args in probe_args_list:
        order: tuple[str, ...] = ("A", "B") if (probe_idx % 2 == 0) else ("B", "A")
        probe_idx += 1
        _run_probe_step(probe_args, order)

    if n_probe > 1:
        need_more_a = (
            bool(call_a_samples)
            and float(statistics.median(call_a_samples)) < _CALIBRATION_EARLY_EXIT_NS
        )
        need_more_b = (
            bool(call_b_samples)
            and float(statistics.median(call_b_samples)) < _CALIBRATION_EARLY_EXIT_NS
        )
        if need_more_a or need_more_b:
            for _ in range(n_probe - 1):
                for probe_args in probe_args_list:
                    if need_more_a and need_more_b:
                        order = ("A", "B") if (probe_idx % 2 == 0) else ("B", "A")
                        probe_idx += 1
                    elif need_more_a:
                        order = ("A",)
                    else:
                        order = ("B",)
                    _run_probe_step(probe_args, order)

    est_a_ns = float(statistics.median(call_a_samples))
    est_prep_a_ns = float(statistics.median(prep_a_samples))
    est_b_ns = float(statistics.median(call_b_samples))
    est_prep_b_ns = float(statistics.median(prep_b_samples))

    if 0.5 <= (est_a_ns / max(est_b_ns, 1.0)) <= 2.0:
        shared_reps = _compute_reps(
            max(est_a_ns, est_b_ns),
            max(est_prep_a_ns, est_prep_b_ns),
        )
        return shared_reps, shared_reps
    return (
        _compute_reps(est_a_ns, est_prep_a_ns),
        _compute_reps(est_b_ns, est_prep_b_ns),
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
    """Time one batched sample (total / reps), fresh Solution per rep.

    ``reuse_args`` may only be set when the mutation probe proved this
    solution does not mutate this instance; then every rep shares one clone
    instead of paying a clone per rep. Mutating solutions always receive a
    fresh clone per rep.
    """
    _write_status(status_path, label, size, stratum)
    try:
        if reuse_args:
            batches = [clone_value(sample_args)] * reps
        else:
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
        for fn, call_args in zip(methods, batches, strict=True):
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

    # Calibration probes span up to 3 instances (seeds 0..2); timing samples
    # below deliberately reuse instance 0. Tradeoff: sample spread then
    # measures hardware/OS jitter on a fixed instance -- which is what the
    # analysis IQR noise guard is meant to detect -- instead of conflating
    # it with input-instance variance (early-exit inputs can differ by
    # >1000x at one size). Instance diversity is still exercised across
    # sizes/strata (new seed 0 per cell), by validation cases, and by the
    # calibration probes. Memoization carryover is prevented by fresh
    # Solution objects per rep, cache clearing between samples, and fresh
    # clones per rep (or one shared clone only for proven non-mutators).
    mutates_input = _probe_mutates_input(
        sol,
        base_args_0,
        label=label,
        size=size,
        stratum=stratum,
        status_path=status_path,
    )
    probe_args_list = _build_probe_args(
        config, size, stratum, seed, [sol.info], status_path, base_args_0, samples
    )
    reps, _, _ = _calibrate_reps_for_instances(
        sol,
        probe_args_list,
        warmup=warmup,
        label=label,
        size=size,
        stratum=stratum,
        status_path=status_path,
    )
    _clear_method_caches(sol.solution_cls)

    raw_ns: list[float] = []
    for _s in range(samples):
        raw_ns.append(
            _time_batched_sample(
                sol,
                base_args_0,
                reps,
                label=label,
                size=size,
                stratum=stratum,
                status_path=status_path,
                reuse_args=not mutates_input,
            )
        )
        _clear_method_caches(sol.solution_cls)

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

    def _trace_once_settrace() -> int:
        _write_status(status_path, label, size, stratum)
        try:
            instance = sol.solution_cls()
            fn = getattr(instance, sol.info.method_name)
            call_args = clone_value(base_args)
            opcode_count = 0

            def _local_trace(_frame: Any, event: str, _arg: Any) -> Any:
                nonlocal opcode_count
                if event == "opcode":
                    opcode_count += 1
                return _local_trace

            def _global_trace(frame: Any, event: str, _arg: Any) -> Any:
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

    def _trace_once_monitoring() -> int:
        """One opcode-counted pass via sys.monitoring (PEP 669, 3.12+).

        Local INSTRUCTION events exist per code object, so completeness
        depends on discovering every solution-file code object that may
        execute: the root method's nested-code tree, all callables defined
        in the solution module/class (covers helpers handed to C code as
        callbacks, e.g. ``sorted(..., key=helper)``, where no monitored
        CALL ever fires), and callees discovered at CALL time. Setup
        failures raise _MonitoringUnavailable before the solution runs so
        the caller can fall back to settrace without re-executing it.
        """
        _write_status(status_path, label, size, stratum)
        try:
            instance = sol.solution_cls()
            fn = getattr(instance, sol.info.method_name)
            call_args = clone_value(base_args)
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
        root_fn = getattr(fn, "__func__", fn)
        root_code = getattr(root_fn, "__code__", None)
        monitoring = getattr(sys, "monitoring", None)
        if root_code is None or monitoring is None:
            raise _MonitoringUnavailable("no code object or sys.monitoring")

        events_instruction = monitoring.events.INSTRUCTION
        events_call = monitoring.events.CALL
        tool: int | None = None
        registered: set[Any] = set()
        mon_order: list[str | None] = [None]
        mon_count = 0

        def _set_local(code: Any, mask: int) -> None:
            # set_local_events argument order differs across 3.12+ releases;
            # the wrong order raises TypeError, so probe once and remember.
            if mon_order[0] == "tool_first":
                monitoring.set_local_events(tool, code, mask)
            elif mon_order[0] == "code_first":
                monitoring.set_local_events(code, tool, mask)
            else:
                try:
                    monitoring.set_local_events(tool, code, mask)
                    mon_order[0] = "tool_first"
                except Exception:
                    monitoring.set_local_events(code, tool, mask)
                    mon_order[0] = "code_first"

        def _code_of_callable(obj: Any, depth: int = 0) -> Any:
            if obj is None or depth > 4:
                return None
            if isinstance(obj, types.MethodType):
                return _code_of_callable(obj.__func__, depth + 1)
            if isinstance(obj, (classmethod, staticmethod)):
                return _code_of_callable(obj.__func__, depth + 1)
            if isinstance(obj, functools.partial):
                return _code_of_callable(obj.func, depth + 1)
            code = getattr(obj, "__code__", None)
            if code is not None:
                return code
            if isinstance(obj, type):
                return _code_of_callable(obj.__init__, depth + 1)
            call_method = getattr(type(obj), "__call__", None)
            return _code_of_callable(call_method, depth + 1)

        def _register_tree(code: Any) -> None:
            stack = [code]
            while stack:
                current = stack.pop()
                if current in registered or not _is_solution_code(current):
                    continue
                _set_local(current, events_instruction | events_call)
                registered.add(current)
                for const in current.co_consts:
                    if isinstance(const, types.CodeType):
                        stack.append(const)

        def _register_callable(obj: Any) -> None:
            code = _code_of_callable(obj)
            if code is not None and _is_solution_code(code):
                _register_tree(code)

        def _on_instruction(_code: Any, _offset: Any, *_rest: Any) -> None:
            nonlocal mon_count
            mon_count += 1

        def _on_call(_code: Any, _offset: Any, callable_obj: Any = None, *_rest: Any) -> None:
            with contextlib.suppress(Exception):
                _register_callable(callable_obj)

        def _cleanup() -> None:
            if tool is None:
                return
            for code in list(registered):
                with contextlib.suppress(Exception):
                    _set_local(code, 0)
            for event in (events_instruction, events_call):
                with contextlib.suppress(Exception):
                    monitoring.register_callback(tool, event, None)
            with contextlib.suppress(Exception):
                monitoring.free_tool_id(tool)

        try:
            tool = next(
                (cand for cand in range(6) if monitoring.get_tool(cand) is None),
                None,
            )
            if tool is None:
                raise _MonitoringUnavailable("no free sys.monitoring tool id")
            monitoring.use_tool_id(tool, "leetbench-opcodes")
            monitoring.register_callback(tool, events_instruction, _on_instruction)
            monitoring.register_callback(tool, events_call, _on_call)
            _register_tree(root_code)
            # Module-level helpers and Solution methods, including helpers
            # invoked only as C-code callbacks (no monitored CALL fires).
            module_globals = getattr(root_fn, "__globals__", None) or {}
            root_module = getattr(root_fn, "__module__", None)
            for value in list(module_globals.values()):
                _register_callable(value)
                if isinstance(value, type) and getattr(value, "__module__", None) == root_module:
                    for member in list(vars(value).values()):
                        _register_callable(member)
            for klass in getattr(sol.solution_cls, "__mro__", (sol.solution_cls,)):
                for member in list(vars(klass).values()):
                    _register_callable(member)
        except _MonitoringUnavailable:
            _cleanup()
            raise
        except Exception as exc:
            _cleanup()
            raise _MonitoringUnavailable(str(exc)) from exc

        try:
            fn(*call_args)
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
        finally:
            _cleanup()
        return mon_count

    if sys.version_info >= (3, 12) and hasattr(sys, "monitoring"):
        try:
            # Monitoring needs no priming pass: two agreement passes only,
            # cutting opcode-pass executions from 3 to 2.
            run1 = _trace_once_monitoring()
            run2 = _trace_once_monitoring()
        except _MonitoringUnavailable:
            # settrace fallback: priming + measured passes.
            _ = _trace_once_settrace()
            run1 = _trace_once_settrace()
            run2 = _trace_once_settrace()
    else:
        # Priming pass for CPython 3.12+ lazy f_trace_opcodes initialization:
        # the first settrace pass in a fresh process undercounts (verified
        # on 3.14), so it must precede the two measured agreement passes.
        _ = _trace_once_settrace()
        run1 = _trace_once_settrace()
        run2 = _trace_once_settrace()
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

        out_a_repr = safe_repr(out_a if out_a is not None else final_a)
        out_b_repr = safe_repr(out_b if out_b is not None else final_b)

        if config.validate_fn is not None:
            for lbl, out_val, final_val in (
                ("solution_a", out_a, final_a),
                ("solution_b", out_b, final_b),
            ):
                try:
                    ok = _call_validate(config.validate_fn, orig_inputs, out_val, final_val)
                except Exception as exc:
                    raise _WorkerRuntimeError(
                        solution_label="validate",
                        size=size,
                        stratum=stratum,
                        message=f"Config validate() failed on {lbl}: {type(exc).__name__}: {exc}",
                        traceback_text=traceback.format_exc(),
                    ) from exc
                if not ok:
                    mismatch = _make_mismatch(
                        size=size,
                        stratum=stratum,
                        case_idx=case_idx,
                        case_seed=case_seed,
                        orig_inputs=orig_inputs,
                        output_a_repr=out_a_repr,
                        output_b_repr=out_b_repr,
                        reason=(
                            f"{lbl} failed validate() at size={size}, "
                            f"stratum={stratum!r}, case={case_idx}"
                        ),
                    )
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
                mismatch = _make_mismatch(
                    size=size,
                    stratum=stratum,
                    case_idx=case_idx,
                    case_seed=case_seed,
                    orig_inputs=orig_inputs,
                    output_a_repr=out_a_repr,
                    output_b_repr=out_b_repr,
                    reason=(
                        f"compare_outputs() reported mismatch at size={size}, "
                        f"stratum={stratum!r}, case={case_idx}"
                    ),
                )
                raise _WorkerMismatchError(mismatch, mismatch["reason"])
        elif config.validate_fn is None:
            if not values_equal(out_a, out_b):
                mismatch = _make_mismatch(
                    size=size,
                    stratum=stratum,
                    case_idx=case_idx,
                    case_seed=case_seed,
                    orig_inputs=orig_inputs,
                    output_a_repr=safe_repr(out_a),
                    output_b_repr=safe_repr(out_b),
                    reason=(
                        f"Outputs differ at size={size}, stratum={stratum!r}, case={case_idx}"
                    ),
                )
                raise _WorkerMismatchError(mismatch, mismatch["reason"])
            if out_a is None and out_b is None and not values_equal(final_a, final_b):
                mismatch = _make_mismatch(
                    size=size,
                    stratum=stratum,
                    case_idx=case_idx,
                    case_seed=case_seed,
                    orig_inputs=orig_inputs,
                    output_a_repr=safe_repr(final_a),
                    output_b_repr=safe_repr(final_b),
                    reason=(
                        f"Mutated in-place inputs differ (both returned None) at "
                        f"size={size}, stratum={stratum!r}, case={case_idx}"
                    ),
                )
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

    # Same two-level design as _run_measure_single: calibration probes span
    # up to 3 instances (seeds 0..2), but every timed round re-times the
    # shared fixed instance 0 for both solutions, so round r of A and round
    # r of B are paired on identical input and sample spread reflects
    # hardware jitter, not instance variance.
    mutates_a = _probe_mutates_input(
        sol_a,
        base_args_0,
        label="solution_a",
        size=size,
        stratum=stratum,
        status_path=status_path,
    )
    mutates_b = _probe_mutates_input(
        sol_b,
        base_args_0,
        label="solution_b",
        size=size,
        stratum=stratum,
        status_path=status_path,
    )
    probe_args_list = _build_probe_args(
        config,
        size,
        stratum,
        seed,
        [sol_a.info, sol_b.info],
        status_path,
        base_args_0,
        samples,
    )
    reps_a, reps_b = _calibrate_pair_reps(
        sol_a,
        sol_b,
        probe_args_list,
        warmup=warmup,
        size=size,
        stratum=stratum,
        status_path=status_path,
    )
    _clear_method_caches(sol_a.solution_cls)
    _clear_method_caches(sol_b.solution_cls)

    raw_a_ns: list[float] = []
    raw_b_ns: list[float] = []
    for r in range(samples):
        order = ("A", "B") if (r % 2 == 0) else ("B", "A")
        for label_code in order:
            if label_code == "A":
                raw_a_ns.append(
                    _time_batched_sample(
                        sol_a,
                        base_args_0,
                        reps_a,
                        label="solution_a",
                        size=size,
                        stratum=stratum,
                        status_path=status_path,
                        reuse_args=not mutates_a,
                    )
                )
            else:
                raw_b_ns.append(
                    _time_batched_sample(
                        sol_b,
                        base_args_0,
                        reps_b,
                        label="solution_b",
                        size=size,
                        stratum=stratum,
                        status_path=status_path,
                        reuse_args=not mutates_b,
                    )
                )
        _clear_method_caches(sol_a.solution_cls)
        _clear_method_caches(sol_b.solution_cls)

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
