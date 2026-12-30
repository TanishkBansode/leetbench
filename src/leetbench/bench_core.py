from __future__ import annotations

import contextlib
import cProfile
import functools
import gc
import hashlib
import inspect
import math
import os
import pstats
import random
import statistics
import sys
import time
import traceback
import tracemalloc
import types
from typing import Any, Callable, Final, Sequence

from leetbench.discovery import _accepts_arity
from leetbench.models import (
    ConfigValidationError,
    LoadedConfig,
    LoadedSolution,
    SolutionInfo,
)
from leetbench.structures import clone_value, safe_repr, values_equal

DEFAULT_TARGET_BATCH_NS: Final[float] = 1_000_000.0
DEFAULT_CALIBRATION_EARLY_EXIT_NS: Final[float] = 4.0 * DEFAULT_TARGET_BATCH_NS
DEFAULT_MAX_REPS: Final[int] = 512
DEFAULT_MAX_PREP_NS_PER_SAMPLE: Final[float] = 25_000_000.0
CALIBRATION_PROBE_INSTANCES: Final[int] = 3
_MAX_SUBTICK_PROBE_REPS: Final[int] = 2048

StatusCB = Callable[[str, int, str], None]


class WorkerRuntimeError(Exception):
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


class MonitoringUnavailable(Exception):
    """sys.monitoring opcode counting could not be set up (pre-execution)."""


class WorkerMismatchError(Exception):
    def __init__(self, mismatch: dict[str, Any], message: str) -> None:
        super().__init__(message)
        self.mismatch = mismatch


def emit_status(
    status_cb: StatusCB | None, stage: str, size: int, stratum: str
) -> None:
    if status_cb is not None:
        status_cb(stage, size, stratum)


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


def make_mismatch(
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


def validate_args_for_solution(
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


def generate_case_args(
    config: LoadedConfig,
    size: int,
    stratum: str,
    case_seed: int,
    solutions: list[SolutionInfo],
    *,
    status_cb: StatusCB | None = None,
) -> tuple[Any, ...]:
    emit_status(status_cb, "generate", size, stratum)
    rng = random.Random(case_seed)
    try:
        if config.generate_arity == 3:
            args = config.generate_fn(size, rng, stratum)
        else:
            args = config.generate_fn(size, rng)
    except ConfigValidationError:
        raise
    except Exception as exc:
        raise WorkerRuntimeError(
            solution_label="generate",
            size=size,
            stratum=stratum,
            message=f"Config generate() failed at size={size}, stratum={stratum!r}: {type(exc).__name__}: {exc}",
            traceback_text=traceback.format_exc(),
        ) from exc

    for info in solutions:
        validate_args_for_solution(args, info, config.file_path, size, stratum)
    return args


def positional_arity_info(fn: Any) -> tuple[int, int | None]:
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


def call_validate(
    validate_fn: Any,
    orig_inputs: tuple[Any, ...],
    output: Any,
    final_inputs: tuple[Any, ...],
) -> bool:
    min_pos, max_pos = positional_arity_info(validate_fn)
    if _accepts_arity(min_pos, max_pos, 3):
        return bool(validate_fn(orig_inputs, output, final_inputs))
    if _accepts_arity(min_pos, max_pos, 2):
        inputs_arg = final_inputs if output is None else orig_inputs
        return bool(validate_fn(inputs_arg, output))
    raise ConfigValidationError(
        "'validate' must accept 2 args (inputs, output) or 3 args (orig_inputs, output, final_inputs)"
    )


def call_compare_outputs(
    compare_fn: Any,
    orig_inputs: tuple[Any, ...],
    out_a: Any,
    final_a: tuple[Any, ...],
    out_b: Any,
    final_b: tuple[Any, ...],
) -> bool:
    min_pos, max_pos = positional_arity_info(compare_fn)
    if _accepts_arity(min_pos, max_pos, 5):
        return bool(compare_fn(orig_inputs, out_a, final_a, out_b, final_b))
    if _accepts_arity(min_pos, max_pos, 3):
        return bool(compare_fn(orig_inputs, out_a, out_b))
    raise ConfigValidationError(
        "'compare_outputs' must accept 3 args (orig_inputs, out_a, out_b) or 5 args (orig_inputs, out_a, final_a, out_b, final_b)"
    )


def clear_method_caches(solution_cls: Any) -> None:
    """Clear ``functools.cache``/``lru_cache`` caches on Solution methods."""
    cls = getattr(solution_cls, "solution_cls", solution_cls)
    cleared: set[int] = set()
    for klass in getattr(cls, "__mro__", (cls,)):
        for attr in list(vars(klass).values()):
            target = getattr(attr, "__func__", attr)
            for candidate in (attr, target):
                cache_clear = getattr(candidate, "cache_clear", None)
                if callable(cache_clear) and id(candidate) not in cleared:
                    cleared.add(id(candidate))
                    with contextlib.suppress(Exception):
                        cache_clear()


def invoke_solution(
    sol: LoadedSolution,
    call_args: tuple[Any, ...],
    *,
    label: str,
    size: int,
    stratum: str,
    status_cb: StatusCB | None = None,
) -> Any:
    emit_status(status_cb, label, size, stratum)
    try:
        instance = sol.solution_cls()
        fn = getattr(instance, sol.info.method_name)
        return fn(*call_args)
    except Exception as exc:
        raise WorkerRuntimeError(
            solution_label=label,
            size=size,
            stratum=stratum,
            message=f"Runtime error in {label} (size={size}, stratum={stratum!r}): {type(exc).__name__}: {exc}",
            traceback_text=traceback.format_exc(),
        ) from exc


def measure_memory_single(
    sol: LoadedSolution,
    base_args: tuple[Any, ...],
    *,
    label: str,
    size: int,
    stratum: str,
    status_cb: StatusCB | None = None,
) -> tuple[int, int]:
    emit_status(status_cb, label, size, stratum)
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
        raise WorkerRuntimeError(
            solution_label=label,
            size=size,
            stratum=stratum,
            message=f"Memory pass failed in {label} (size={size}, stratum={stratum!r}): {type(exc).__name__}: {exc}",
            traceback_text=traceback.format_exc(),
        ) from exc


def measure_timer_resolution_ns(
    probes: int = 35,
    max_calls: int = 100_000,
    max_wall_ns: int = 150_000_000,
) -> float:
    """Estimate timer tick resolution in ns using median positive transitions."""
    deltas: list[int] = []
    t_start = time.perf_counter_ns()
    prev = t_start
    for _ in range(max_calls):
        now = time.perf_counter_ns()
        if now > prev:
            deltas.append(now - prev)
            prev = now
            if len(deltas) >= probes:
                break
        if now - t_start >= max_wall_ns:
            break
    if not deltas:
        return 1_000_000.0
    return max(40.0, float(statistics.median(deltas)))


def compute_reps(
    est_call_ns: float,
    est_prep_ns: float,
    *,
    target_batch_ns: float = DEFAULT_TARGET_BATCH_NS,
    max_reps: int = DEFAULT_MAX_REPS,
    max_prep_ns_per_sample: float = DEFAULT_MAX_PREP_NS_PER_SAMPLE,
) -> int:
    raw_reps = max(1, math.ceil(target_batch_ns / max(est_call_ns, 50.0)))
    if est_prep_ns > 0.0:
        prep_cap = max(1, int(max_prep_ns_per_sample // est_prep_ns))
    else:
        prep_cap = max_reps
    return max(1, min(raw_reps, max_reps, prep_cap))


def probe_mutates_input(
    sol: LoadedSolution,
    base_args: tuple[Any, ...],
    *,
    label: str,
    size: int,
    stratum: str,
    status_cb: StatusCB | None = None,
) -> bool:
    """Return True if one fresh-instance call mutates its arguments."""
    emit_status(status_cb, label, size, stratum)
    pristine = clone_value(base_args)
    call_args = clone_value(base_args)
    try:
        instance = sol.solution_cls()
        fn = getattr(instance, sol.info.method_name)
        fn(*call_args)
    except Exception as exc:
        raise WorkerRuntimeError(
            solution_label=label,
            size=size,
            stratum=stratum,
            message=f"Runtime error in {label} (size={size}, stratum={stratum!r}): {type(exc).__name__}: {exc}",
            traceback_text=traceback.format_exc(),
        ) from exc
    finally:
        clear_method_caches(sol.solution_cls)
    try:
        return not values_equal(pristine, call_args)
    except Exception:
        return True


def build_probe_args(
    config: LoadedConfig,
    size: int,
    stratum: str,
    seed: int,
    solutions: list[SolutionInfo],
    base_args_0: tuple[Any, ...],
    samples: int,
    *,
    status_cb: StatusCB | None = None,
) -> list[tuple[Any, ...]]:
    """Instance pool for calibration only (seeds 0..k-1, k <= samples)."""
    n_probes = min(CALIBRATION_PROBE_INSTANCES, max(1, samples))
    probes = [base_args_0]
    for idx in range(1, n_probes):
        probes.append(
            generate_case_args(
                config,
                size,
                stratum,
                derive_case_seed(seed, size, stratum, idx),
                solutions,
                status_cb=status_cb,
            )
        )
    return probes


def probe_once(
    sol: LoadedSolution,
    base_args: tuple[Any, ...],
    *,
    label: str,
    size: int,
    stratum: str,
    status_cb: StatusCB | None = None,
) -> tuple[float, float]:
    emit_status(status_cb, label, size, stratum)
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
        raise WorkerRuntimeError(
            solution_label=label,
            size=size,
            stratum=stratum,
            message=f"Runtime error in {label} (size={size}, stratum={stratum!r}): {type(exc).__name__}: {exc}",
            traceback_text=traceback.format_exc(),
        ) from exc
    return float(t_p1 - t_p0), float(t_c1 - t_c0)


def _subtick_probe_call(
    sol: LoadedSolution,
    probe_args: tuple[Any, ...],
    *,
    tick_ns: float,
    label: str,
    size: int,
    stratum: str,
    status_cb: StatusCB | None = None,
    reuse_args: bool = False,
    max_prep_ns_per_sample: float = DEFAULT_MAX_PREP_NS_PER_SAMPLE,
) -> tuple[float, float]:
    """Exponential-doubling sub-tick probe when single-call elapsed < 2 * tick_ns."""
    threshold_ns = max(10.0 * tick_ns, 1_000_000.0)
    probe_reps = 2
    est_prep_ns = 0.0
    est_call_ns = 0.0
    emit_status(status_cb, label, size, stratum)
    while probe_reps <= _MAX_SUBTICK_PROBE_REPS:
        try:
            tp0 = time.perf_counter_ns()
            if reuse_args:
                batches = [clone_value(probe_args)] * probe_reps
            else:
                batches = [clone_value(probe_args) for _ in range(probe_reps)]
            instances = [sol.solution_cls() for _ in range(probe_reps)]
            methods = [getattr(inst, sol.info.method_name) for inst in instances]
            tp1 = time.perf_counter_ns()

            tc0 = time.perf_counter_ns()
            for fn, call_args in zip(methods, batches, strict=True):
                fn(*call_args)
            tc1 = time.perf_counter_ns()
        except Exception as exc:
            raise WorkerRuntimeError(
                solution_label=label,
                size=size,
                stratum=stratum,
                message=f"Runtime error in {label} (size={size}, stratum={stratum!r}): {type(exc).__name__}: {exc}",
                traceback_text=traceback.format_exc(),
            ) from exc
        finally:
            clear_method_caches(sol.solution_cls)

        del batches, instances, methods
        prep_elapsed = float(tp1 - tp0)
        call_elapsed = float(tc1 - tc0)
        est_prep_ns = prep_elapsed / probe_reps
        est_call_ns = call_elapsed / probe_reps
        if call_elapsed >= threshold_ns:
            break
        if not reuse_args and prep_elapsed > max_prep_ns_per_sample:
            break
        if probe_reps >= _MAX_SUBTICK_PROBE_REPS:
            break
        probe_reps *= 2
    return est_prep_ns, est_call_ns


def _run_probe_with_subtick_fallback(
    sol: LoadedSolution,
    probe_args: tuple[Any, ...],
    *,
    label: str,
    size: int,
    stratum: str,
    status_cb: StatusCB | None,
    probe_fn: Callable[..., tuple[float, float]] | None,
    tick_ns: float,
    reuse_args: bool,
    max_prep_ns_per_sample: float,
) -> tuple[float, float]:
    if probe_fn is not None:
        prep_ns, call_ns = probe_fn(
            sol,
            probe_args,
            label=label,
            size=size,
            stratum=stratum,
        )
    else:
        prep_ns, call_ns = probe_once(
            sol,
            probe_args,
            label=label,
            size=size,
            stratum=stratum,
            status_cb=status_cb,
        )
    if tick_ns > 0.0 and call_ns < 2.0 * tick_ns:
        return _subtick_probe_call(
            sol,
            probe_args,
            tick_ns=tick_ns,
            label=label,
            size=size,
            stratum=stratum,
            status_cb=status_cb,
            reuse_args=reuse_args,
            max_prep_ns_per_sample=max_prep_ns_per_sample,
        )
    return prep_ns, call_ns


def calibrate_reps(
    sol: LoadedSolution,
    base_args: tuple[Any, ...],
    *,
    warmup: int,
    label: str,
    size: int,
    stratum: str,
    status_cb: StatusCB | None = None,
    probe_fn: Callable[..., tuple[float, float]] | None = None,
    target_batch_ns: float = DEFAULT_TARGET_BATCH_NS,
    max_reps: int = DEFAULT_MAX_REPS,
    max_prep_ns_per_sample: float = DEFAULT_MAX_PREP_NS_PER_SAMPLE,
    tick_ns: float = 0.0,
    reuse_args: bool = False,
) -> tuple[int, float, float]:
    emit_status(status_cb, label, size, stratum)
    n_probe = max(warmup, 1)
    prep_samples: list[float] = []
    call_samples: list[float] = []
    for _ in range(n_probe):
        prep_ns, call_ns = _run_probe_with_subtick_fallback(
            sol,
            base_args,
            label=label,
            size=size,
            stratum=stratum,
            status_cb=status_cb,
            probe_fn=probe_fn,
            tick_ns=tick_ns,
            reuse_args=reuse_args,
            max_prep_ns_per_sample=max_prep_ns_per_sample,
        )
        prep_samples.append(prep_ns)
        call_samples.append(call_ns)
    est_call_ns = float(statistics.median(call_samples))
    est_prep_ns = float(statistics.median(prep_samples))
    reps = compute_reps(
        est_call_ns,
        est_prep_ns,
        target_batch_ns=target_batch_ns,
        max_reps=max_reps,
        max_prep_ns_per_sample=max_prep_ns_per_sample,
    )
    return reps, est_call_ns, est_prep_ns


def calibrate_reps_for_instances(
    sol: LoadedSolution,
    probe_args_list: list[tuple[Any, ...]],
    *,
    warmup: int,
    label: str,
    size: int,
    stratum: str,
    status_cb: StatusCB | None = None,
    probe_fn: Callable[..., tuple[float, float]] | None = None,
    target_batch_ns: float = DEFAULT_TARGET_BATCH_NS,
    early_exit_ns: float | None = None,
    max_reps: int = DEFAULT_MAX_REPS,
    max_prep_ns_per_sample: float = DEFAULT_MAX_PREP_NS_PER_SAMPLE,
    tick_ns: float = 0.0,
    reuse_args: bool = False,
) -> tuple[int, float, float]:
    """Calibrate reps from the median per-call time across probe instances."""
    emit_status(status_cb, label, size, stratum)
    eff_early_exit = (
        4.0 * target_batch_ns if early_exit_ns is None else early_exit_ns
    )
    n_probe = max(warmup, 1)
    prep_samples: list[float] = []
    call_samples: list[float] = []
    for probe_args in probe_args_list:
        prep_ns, call_ns = _run_probe_with_subtick_fallback(
            sol,
            probe_args,
            label=label,
            size=size,
            stratum=stratum,
            status_cb=status_cb,
            probe_fn=probe_fn,
            tick_ns=tick_ns,
            reuse_args=reuse_args,
            max_prep_ns_per_sample=max_prep_ns_per_sample,
        )
        prep_samples.append(prep_ns)
        call_samples.append(call_ns)
    if (
        n_probe > 1
        and call_samples
        and float(statistics.median(call_samples)) < eff_early_exit
    ):
        for _ in range(n_probe - 1):
            for probe_args in probe_args_list:
                prep_ns, call_ns = _run_probe_with_subtick_fallback(
                    sol,
                    probe_args,
                    label=label,
                    size=size,
                    stratum=stratum,
                    status_cb=status_cb,
                    probe_fn=probe_fn,
                    tick_ns=tick_ns,
                    reuse_args=reuse_args,
                    max_prep_ns_per_sample=max_prep_ns_per_sample,
                )
                prep_samples.append(prep_ns)
                call_samples.append(call_ns)
    est_call_ns = float(statistics.median(call_samples))
    est_prep_ns = float(statistics.median(prep_samples))
    reps = compute_reps(
        est_call_ns,
        est_prep_ns,
        target_batch_ns=target_batch_ns,
        max_reps=max_reps,
        max_prep_ns_per_sample=max_prep_ns_per_sample,
    )
    return reps, est_call_ns, est_prep_ns


def calibrate_pair_reps(
    sol_a: LoadedSolution,
    sol_b: LoadedSolution,
    probe_args_list: list[tuple[Any, ...]],
    *,
    warmup: int,
    size: int,
    stratum: str,
    status_cb: StatusCB | None = None,
    probe_fn: Callable[..., tuple[float, float]] | None = None,
    target_batch_ns: float = DEFAULT_TARGET_BATCH_NS,
    early_exit_ns: float | None = None,
    max_reps: int = DEFAULT_MAX_REPS,
    max_prep_ns_per_sample: float = DEFAULT_MAX_PREP_NS_PER_SAMPLE,
    tick_ns: float = 0.0,
    reuse_args_a: bool = False,
    reuse_args_b: bool = False,
) -> tuple[int, int]:
    """Pair calibration across probe instances, alternating A/B order."""
    eff_early_exit = (
        4.0 * target_batch_ns if early_exit_ns is None else early_exit_ns
    )
    n_probe = max(warmup, 1)
    prep_a_samples: list[float] = []
    call_a_samples: list[float] = []
    prep_b_samples: list[float] = []
    call_b_samples: list[float] = []
    probe_idx = 0

    def _run_probe_step(probe_args: tuple[Any, ...], order: tuple[str, ...]) -> None:
        for label_code in order:
            if label_code == "A":
                prep_ns, call_ns = _run_probe_with_subtick_fallback(
                    sol_a,
                    probe_args,
                    label="solution_a",
                    size=size,
                    stratum=stratum,
                    status_cb=status_cb,
                    probe_fn=probe_fn,
                    tick_ns=tick_ns,
                    reuse_args=reuse_args_a,
                    max_prep_ns_per_sample=max_prep_ns_per_sample,
                )
                prep_a_samples.append(prep_ns)
                call_a_samples.append(call_ns)
            else:
                prep_ns, call_ns = _run_probe_with_subtick_fallback(
                    sol_b,
                    probe_args,
                    label="solution_b",
                    size=size,
                    stratum=stratum,
                    status_cb=status_cb,
                    probe_fn=probe_fn,
                    tick_ns=tick_ns,
                    reuse_args=reuse_args_b,
                    max_prep_ns_per_sample=max_prep_ns_per_sample,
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
            and float(statistics.median(call_a_samples)) < eff_early_exit
        )
        need_more_b = (
            bool(call_b_samples)
            and float(statistics.median(call_b_samples)) < eff_early_exit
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

    if (est_a_ns == 0.0 and est_b_ns == 0.0) or (
        0.5 <= (est_a_ns / max(est_b_ns, 1.0)) <= 2.0
    ):
        shared_reps = compute_reps(
            max(est_a_ns, est_b_ns),
            max(est_prep_a_ns, est_prep_b_ns),
            target_batch_ns=target_batch_ns,
            max_reps=max_reps,
            max_prep_ns_per_sample=max_prep_ns_per_sample,
        )
        return shared_reps, shared_reps
    return (
        compute_reps(
            est_a_ns,
            est_prep_a_ns,
            target_batch_ns=target_batch_ns,
            max_reps=max_reps,
            max_prep_ns_per_sample=max_prep_ns_per_sample,
        ),
        compute_reps(
            est_b_ns,
            est_prep_b_ns,
            target_batch_ns=target_batch_ns,
            max_reps=max_reps,
            max_prep_ns_per_sample=max_prep_ns_per_sample,
        ),
    )


def time_batched_sample(
    sol: LoadedSolution,
    sample_args: tuple[Any, ...],
    reps: int,
    *,
    label: str,
    size: int,
    stratum: str,
    status_cb: StatusCB | None = None,
    reuse_args: bool = False,
) -> float:
    """Time one batched sample (total / reps), fresh Solution per rep."""
    emit_status(status_cb, label, size, stratum)
    try:
        if reuse_args:
            batches = [clone_value(sample_args)] * reps
        else:
            batches = [clone_value(sample_args) for _ in range(reps)]
        instances = [sol.solution_cls() for _ in range(reps)]
        methods = [getattr(inst, sol.info.method_name) for inst in instances]
    except Exception as exc:
        raise WorkerRuntimeError(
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
        raise WorkerRuntimeError(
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


def run_validate_single_core(
    sol: LoadedSolution,
    config: LoadedConfig,
    *,
    size: int,
    stratum: str,
    seed: int,
    cases_per_stratum: int = 3,
    label: str = "solution",
    status_cb: StatusCB | None = None,
) -> dict[str, Any]:
    if config.validate_fn is None:
        return {"ok": True, "cases_validated": 0}

    for case_idx in range(cases_per_stratum):
        case_seed = derive_case_seed(seed, size, stratum, case_idx)
        base_args = generate_case_args(
            config, size, stratum, case_seed, [sol.info], status_cb=status_cb
        )
        orig_inputs = clone_value(base_args)
        call_args = clone_value(base_args)
        out = invoke_solution(
            sol,
            call_args,
            label=label,
            size=size,
            stratum=stratum,
            status_cb=status_cb,
        )
        final_inputs = call_args

        emit_status(status_cb, "validate", size, stratum)
        try:
            valid = call_validate(config.validate_fn, orig_inputs, out, final_inputs)
        except Exception as exc:
            raise WorkerRuntimeError(
                solution_label="validate",
                size=size,
                stratum=stratum,
                message=f"Config validate() failed at size={size}, stratum={stratum!r}: {type(exc).__name__}: {exc}",
                traceback_text=traceback.format_exc(),
            ) from exc

        if not valid:
            mismatch = make_mismatch(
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
            raise WorkerMismatchError(mismatch, mismatch["reason"])

    return {"ok": True, "cases_validated": cases_per_stratum}


def run_validate_dataset_core(
    sol: LoadedSolution,
    cases: Sequence[dict[str, Any]] | None,
    *,
    param_types: Sequence[str],
    return_type: str,
    unordered: bool,
    input_type: str | None = None,
    problem_slug: str | None = None,
    label: str = "solution",
    status_cb: StatusCB | None = None,
) -> dict[str, Any]:
    if not cases:
        return {
            "ok": True,
            "validation_passed": None,
            "cases_validated": 0,
            "note": "No static dataset assertions available to validate.",
        }

    from leetbench.datasets.spec import validate_dataset_cases

    emit_status(status_cb, label, 0, "dataset")

    def _invoke_fresh(*call_args: Any) -> Any:
        try:
            instance = sol.solution_cls()
            fn = getattr(instance, sol.info.method_name)
            return fn(*call_args)
        except Exception as exc:
            raise WorkerRuntimeError(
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
        param_types=param_types,
        return_type=return_type,
        unordered=unordered,
        input_type=input_type,
        slug=problem_slug,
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
        raise WorkerMismatchError(mismatch, mismatch["reason"])

    note = str((detail or {}).get("note", "")) if detail else None
    return {
        "ok": True,
        "validation_passed": passed,
        "cases_validated": int(count),
        "note": note,
    }


def run_measure_single_core(
    sol: LoadedSolution,
    config: LoadedConfig,
    *,
    size: int,
    stratum: str,
    samples: int,
    warmup: int,
    seed: int,
    label: str = "solution",
    status_cb: StatusCB | None = None,
    probe_fn: Callable[..., tuple[float, float]] | None = None,
    target_batch_ns: float = DEFAULT_TARGET_BATCH_NS,
    early_exit_ns: float | None = None,
    max_reps: int = DEFAULT_MAX_REPS,
    max_prep_ns_per_sample: float = DEFAULT_MAX_PREP_NS_PER_SAMPLE,
    tick_ns: float = 0.0,
    measure_memory: bool = True,
) -> dict[str, Any]:
    case_seed_0 = derive_case_seed(seed, size, stratum, 0)
    base_args_0 = generate_case_args(
        config, size, stratum, case_seed_0, [sol.info], status_cb=status_cb
    )

    mutates_input = probe_mutates_input(
        sol,
        base_args_0,
        label=label,
        size=size,
        stratum=stratum,
        status_cb=status_cb,
    )
    probe_args_list = build_probe_args(
        config,
        size,
        stratum,
        seed,
        [sol.info],
        base_args_0,
        samples,
        status_cb=status_cb,
    )
    reps, _, _ = calibrate_reps_for_instances(
        sol,
        probe_args_list,
        warmup=warmup,
        label=label,
        size=size,
        stratum=stratum,
        status_cb=status_cb,
        probe_fn=probe_fn,
        target_batch_ns=target_batch_ns,
        early_exit_ns=early_exit_ns,
        max_reps=max_reps,
        max_prep_ns_per_sample=max_prep_ns_per_sample,
        tick_ns=tick_ns,
        reuse_args=not mutates_input,
    )
    clear_method_caches(sol.solution_cls)

    raw_ns: list[float] = []
    for _s in range(samples):
        raw_ns.append(
            time_batched_sample(
                sol,
                base_args_0,
                reps,
                label=label,
                size=size,
                stratum=stratum,
                status_cb=status_cb,
                reuse_args=not mutates_input,
            )
        )
        clear_method_caches(sol.solution_cls)

    current_bytes = 0
    peak_bytes = 0
    if measure_memory:
        current_bytes, peak_bytes = measure_memory_single(
            sol,
            base_args_0,
            label=label,
            size=size,
            stratum=stratum,
            status_cb=status_cb,
        )
    return {
        "ok": True,
        "raw_ns": raw_ns,
        "inner_reps": reps,
        "current_bytes": current_bytes,
        "peak_bytes": peak_bytes,
    }


def run_opcodes_single_core(
    sol: LoadedSolution,
    config: LoadedConfig,
    *,
    size: int,
    stratum: str,
    seed: int,
    label: str = "solution",
    status_cb: StatusCB | None = None,
) -> dict[str, Any]:
    case_seed_0 = derive_case_seed(seed, size, stratum, 0)
    base_args = generate_case_args(
        config, size, stratum, case_seed_0, [sol.info], status_cb=status_cb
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
        emit_status(status_cb, label, size, stratum)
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
            raise WorkerRuntimeError(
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
        emit_status(status_cb, label, size, stratum)
        try:
            instance = sol.solution_cls()
            fn = getattr(instance, sol.info.method_name)
            call_args = clone_value(base_args)
        except Exception as exc:
            raise WorkerRuntimeError(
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
            raise MonitoringUnavailable("no code object or sys.monitoring")

        events_instruction = monitoring.events.INSTRUCTION
        events_call = monitoring.events.CALL
        tool: int | None = None
        registered: set[Any] = set()
        mon_order: list[str | None] = [None]
        mon_count = 0

        def _set_local(code: Any, mask: int) -> None:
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
                raise MonitoringUnavailable("no free sys.monitoring tool id")
            monitoring.use_tool_id(tool, "leetbench-opcodes")
            monitoring.register_callback(tool, events_instruction, _on_instruction)
            monitoring.register_callback(tool, events_call, _on_call)
            _register_tree(root_code)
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
        except MonitoringUnavailable:
            _cleanup()
            raise
        except Exception as exc:
            _cleanup()
            raise MonitoringUnavailable(str(exc)) from exc

        try:
            fn(*call_args)
        except Exception as exc:
            raise WorkerRuntimeError(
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
            run1 = _trace_once_monitoring()
            run2 = _trace_once_monitoring()
        except MonitoringUnavailable:
            _ = _trace_once_settrace()
            run1 = _trace_once_settrace()
            run2 = _trace_once_settrace()
    else:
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


def run_profile_single_core(
    sol: LoadedSolution,
    config: LoadedConfig,
    *,
    size: int,
    stratum: str,
    seed: int,
    label: str = "solution",
    status_cb: StatusCB | None = None,
) -> dict[str, Any]:
    case_seed = derive_case_seed(seed, size, stratum, 0)
    base_args = generate_case_args(
        config, size, stratum, case_seed, [sol.info], status_cb=status_cb
    )

    emit_status(status_cb, label, size, stratum)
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
        raise WorkerRuntimeError(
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


def run_differential_pair_core(
    sol_a: LoadedSolution,
    sol_b: LoadedSolution,
    config: LoadedConfig,
    *,
    size: int,
    stratum: str,
    seed: int,
    cases_per_stratum: int = 3,
    status_cb: StatusCB | None = None,
) -> dict[str, Any]:
    for case_idx in range(cases_per_stratum):
        case_seed = derive_case_seed(seed, size, stratum, case_idx)
        base_args = generate_case_args(
            config, size, stratum, case_seed, [sol_a.info, sol_b.info], status_cb=status_cb
        )
        orig_inputs = clone_value(base_args)

        args_a = clone_value(base_args)
        out_a = invoke_solution(
            sol_a,
            args_a,
            label="solution_a",
            size=size,
            stratum=stratum,
            status_cb=status_cb,
        )
        final_a = args_a

        args_b = clone_value(base_args)
        out_b = invoke_solution(
            sol_b,
            args_b,
            label="solution_b",
            size=size,
            stratum=stratum,
            status_cb=status_cb,
        )
        final_b = args_b

        emit_status(status_cb, "validate", size, stratum)

        out_a_repr = safe_repr(out_a if out_a is not None else final_a)
        out_b_repr = safe_repr(out_b if out_b is not None else final_b)

        if config.validate_fn is not None:
            for lbl, out_val, final_val in (
                ("solution_a", out_a, final_a),
                ("solution_b", out_b, final_b),
            ):
                try:
                    ok = call_validate(config.validate_fn, orig_inputs, out_val, final_val)
                except Exception as exc:
                    raise WorkerRuntimeError(
                        solution_label="validate",
                        size=size,
                        stratum=stratum,
                        message=f"Config validate() failed on {lbl}: {type(exc).__name__}: {exc}",
                        traceback_text=traceback.format_exc(),
                    ) from exc
                if not ok:
                    mismatch = make_mismatch(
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
                    raise WorkerMismatchError(mismatch, mismatch["reason"])

        if config.compare_outputs_fn is not None:
            try:
                same = call_compare_outputs(
                    config.compare_outputs_fn,
                    orig_inputs,
                    out_a,
                    final_a,
                    out_b,
                    final_b,
                )
            except Exception as exc:
                raise WorkerRuntimeError(
                    solution_label="validate",
                    size=size,
                    stratum=stratum,
                    message=f"Config compare_outputs() failed: {type(exc).__name__}: {exc}",
                    traceback_text=traceback.format_exc(),
                ) from exc
            if not same:
                mismatch = make_mismatch(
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
                raise WorkerMismatchError(mismatch, mismatch["reason"])
        elif config.validate_fn is None:
            if not values_equal(out_a, out_b):
                mismatch = make_mismatch(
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
                raise WorkerMismatchError(mismatch, mismatch["reason"])
            if out_a is None and out_b is None and not values_equal(final_a, final_b):
                mismatch = make_mismatch(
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
                raise WorkerMismatchError(mismatch, mismatch["reason"])

    return {"ok": True, "cases_checked": cases_per_stratum}


def run_compare_pair_core(
    sol_a: LoadedSolution,
    sol_b: LoadedSolution,
    config: LoadedConfig,
    *,
    size: int,
    stratum: str,
    samples: int,
    warmup: int,
    seed: int,
    status_cb: StatusCB | None = None,
    probe_fn: Callable[..., tuple[float, float]] | None = None,
    target_batch_ns: float = DEFAULT_TARGET_BATCH_NS,
    early_exit_ns: float | None = None,
    max_reps: int = DEFAULT_MAX_REPS,
    max_prep_ns_per_sample: float = DEFAULT_MAX_PREP_NS_PER_SAMPLE,
    tick_ns: float = 0.0,
    measure_memory: bool = True,
) -> dict[str, Any]:
    case_seed_0 = derive_case_seed(seed, size, stratum, 0)
    base_args_0 = generate_case_args(
        config, size, stratum, case_seed_0, [sol_a.info, sol_b.info], status_cb=status_cb
    )

    mutates_a = probe_mutates_input(
        sol_a,
        base_args_0,
        label="solution_a",
        size=size,
        stratum=stratum,
        status_cb=status_cb,
    )
    mutates_b = probe_mutates_input(
        sol_b,
        base_args_0,
        label="solution_b",
        size=size,
        stratum=stratum,
        status_cb=status_cb,
    )
    probe_args_list = build_probe_args(
        config,
        size,
        stratum,
        seed,
        [sol_a.info, sol_b.info],
        base_args_0,
        samples,
        status_cb=status_cb,
    )
    reps_a, reps_b = calibrate_pair_reps(
        sol_a,
        sol_b,
        probe_args_list,
        warmup=warmup,
        size=size,
        stratum=stratum,
        status_cb=status_cb,
        probe_fn=probe_fn,
        target_batch_ns=target_batch_ns,
        early_exit_ns=early_exit_ns,
        max_reps=max_reps,
        max_prep_ns_per_sample=max_prep_ns_per_sample,
        tick_ns=tick_ns,
        reuse_args_a=not mutates_a,
        reuse_args_b=not mutates_b,
    )
    clear_method_caches(sol_a.solution_cls)
    clear_method_caches(sol_b.solution_cls)

    raw_a_ns: list[float] = []
    raw_b_ns: list[float] = []
    for r in range(samples):
        order = ("A", "B") if (r % 2 == 0) else ("B", "A")
        for label_code in order:
            if label_code == "A":
                raw_a_ns.append(
                    time_batched_sample(
                        sol_a,
                        base_args_0,
                        reps_a,
                        label="solution_a",
                        size=size,
                        stratum=stratum,
                        status_cb=status_cb,
                        reuse_args=not mutates_a,
                    )
                )
            else:
                raw_b_ns.append(
                    time_batched_sample(
                        sol_b,
                        base_args_0,
                        reps_b,
                        label="solution_b",
                        size=size,
                        stratum=stratum,
                        status_cb=status_cb,
                        reuse_args=not mutates_b,
                    )
                )
        clear_method_caches(sol_a.solution_cls)
        clear_method_caches(sol_b.solution_cls)

    cur_a, peak_a = (0, 0)
    cur_b, peak_b = (0, 0)
    if measure_memory:
        cur_a, peak_a = measure_memory_single(
            sol_a,
            base_args_0,
            label="solution_a",
            size=size,
            stratum=stratum,
            status_cb=status_cb,
        )
        cur_b, peak_b = measure_memory_single(
            sol_b,
            base_args_0,
            label="solution_b",
            size=size,
            stratum=stratum,
            status_cb=status_cb,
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
