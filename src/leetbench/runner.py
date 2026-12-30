from __future__ import annotations

import contextlib
import json
import math
import os
import selectors
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Final, Sequence

from leetbench.analysis import (
    DIAGNOSTICS_NOTE,
    OPCODE_NOTE,
    analyze_ast,
    fit_complexity,
)
from leetbench.discovery import (
    _apply_unordered_to_loaded,
    load_config,
    load_config_ref,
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
    LoadedConfig,
    MemoryStats,
    OpcodeStats,
    ProfileResult,
    RunResult,
    ScalingResult,
    SizeMeasurement,
    SolutionDiscoveryError,
    TimingStats,
)
from leetbench.stats import (
    _DEFAULT_CASES_PER_STRATUM,
    MEMORY_NOTE,
    append_opcode_scaling as _append_opcode_scaling,
    bootstrap_ratio_ci as _bootstrap_ratio_ci,
    build_comparison_entry as _build_comparison_entry,
    build_config_summary as _build_config_summary,
    build_profile_result as _build_profile_result,
    compute_overall_verdict as _compute_overall_verdict,
    compute_timing_stats as _compute_timing_stats,
    exceeded_adaptive_budget as _exceeded_adaptive_budget,
    format_ns_human as _format_ns_human,
    generate_compare_conclusions as _generate_compare_conclusions,
    generate_run_conclusions as _generate_run_conclusions,
    linear_percentile as _linear_percentile,
    opcode_divergence_conclusions as _opcode_divergence_conclusions,
    space_scaling_conclusions as _space_scaling_conclusions,
)

if TYPE_CHECKING:
    from leetbench.config_api import BenchmarkConfig
    from leetbench.problems.spec import ProblemSpec

_SRC_ROOT: Final[str] = str(Path(__file__).resolve().parent.parent)


def _emit_progress(progress: Callable[[str], None] | None, msg: str) -> None:
    if progress is not None:
        progress(msg)


def _validate_run_params(
    *,
    samples: int,
    warmup: int,
    seed: int,
    timeout: float,
    recursion_limit: int | None = None,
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
    if recursion_limit is not None and (
        isinstance(recursion_limit, bool)
        or not isinstance(recursion_limit, int)
        or recursion_limit < 50
    ):
        raise ValueError(
            f"recursion_limit must be an integer >= 50, got {recursion_limit!r}"
        )


def _resolve_runner_config(
    config_input: str | Path | ProblemSpec | BenchmarkConfig | dict[str, Any],
    *,
    sizes: Sequence[int] | None,
    strata: Sequence[str] | None,
    work_dir: Path,
    unordered: bool = False,
    offline: bool = False,
) -> tuple[LoadedConfig, str, dict[str, Any] | None, str, dict[str, Any] | None]:
    """Resolve config input to (LoadedConfig, summary_file_path, summary_config_ref, worker_config_path, worker_config_ref)."""
    from leetbench.config_api import BenchmarkConfig
    from leetbench.problems.spec import ProblemSpec

    def _resolve_via_ref(
        ref_dict: dict[str, Any],
        *,
        eff_sizes: Sequence[int] | None = sizes,
        eff_strata: Sequence[str] | None = strata,
        eff_unordered: bool | None = None,
        eff_offline: bool | None = None,
    ) -> tuple[LoadedConfig, str, dict[str, Any] | None, str, dict[str, Any] | None]:
        loaded = load_config_ref(
            ref_dict,
            sizes=eff_sizes,
            strata=eff_strata,
            include_cases=False,
            unordered=eff_unordered,
            offline=eff_offline,
        )
        return (
            loaded,
            loaded.file_path,
            loaded.config_ref,
            loaded.file_path,
            loaded.config_ref,
        )

    def _resolve_file_path(
        file_path: str | Path,
    ) -> tuple[LoadedConfig, str, dict[str, Any] | None, str, dict[str, Any] | None]:
        loaded = load_config(file_path, sizes=sizes, strata=strata)
        if unordered:
            loaded = _apply_unordered_to_loaded(loaded, True)
            if loaded.config_ref is not None:
                loaded.config_ref = {**loaded.config_ref, "unordered": True}
        return (
            loaded,
            loaded.file_path,
            loaded.config_ref,
            loaded.file_path,
            loaded.config_ref,
        )

    def _preset_ref(slug: str, *, use_unordered: bool, use_offline: bool) -> dict[str, Any]:
        ref_dict: dict[str, Any] = {"kind": "preset", "problem": slug}
        if use_unordered:
            ref_dict["unordered"] = True
        if use_offline:
            ref_dict["offline"] = True
        return ref_dict

    if isinstance(config_input, ProblemSpec):
        return _resolve_via_ref(
            _preset_ref(
                config_input.slug,
                use_unordered=bool(config_input.unordered or unordered),
                use_offline=offline,
            )
        )

    if isinstance(config_input, BenchmarkConfig):
        cfg_strata = [s.name for s in config_input.strata]
        if strata is not None:
            if isinstance(strata, (str, bytes)) or not isinstance(strata, Sequence):
                raise ConfigValidationError(
                    "'strata' override must be a sequence of stratum names, not a string"
                )
            if len(strata) == 0:
                raise ConfigValidationError(
                    "Requested 'strata' override must not be empty"
                )
            for st in strata:
                if not isinstance(st, str) or not st.strip():
                    raise ConfigValidationError(
                        f"Invalid requested stratum {st!r}: must be a non-empty string"
                    )
                if st not in cfg_strata:
                    raise ConfigValidationError(
                        f"Requested stratum {st!r} is not in BenchmarkConfig strata {cfg_strata}"
                    )

        eff_unordered = bool(config_input.unordered or unordered)
        eff_offline = bool(config_input.offline or offline)
        if (
            not config_input.has_custom_overrides()
            and config_input.problem_slug is not None
        ):
            eff_sizes = sizes if sizes is not None else config_input.sizes
            eff_strata = strata if strata is not None else (cfg_strata or None)
            return _resolve_via_ref(
                _preset_ref(
                    config_input.problem_slug,
                    use_unordered=eff_unordered,
                    use_offline=eff_offline,
                ),
                eff_sizes=eff_sizes,
                eff_strata=eff_strata,
            )

        cfg_to_write = (
            config_input.with_sizes(sizes) if sizes is not None else config_input
        )
        tmp_cfg_path = work_dir / "_generated_config.py"
        cfg_to_write.write_config(tmp_cfg_path, standalone=False, overwrite=True)
        config = load_config(tmp_cfg_path, sizes=sizes, strata=strata)
        if eff_unordered:
            config = _apply_unordered_to_loaded(config, True)
            if config.config_ref is not None:
                config.config_ref = {**config.config_ref, "unordered": True}
        if eff_offline and config.config_ref is not None:
            config.config_ref = {**config.config_ref, "offline": True}
        return (
            config,
            "<BenchmarkConfig>",
            None,
            str(tmp_cfg_path),
            config.config_ref,
        )

    if isinstance(config_input, dict):
        return _resolve_via_ref(
            config_input,
            eff_unordered=True if unordered else None,
            eff_offline=True if offline else None,
        )

    if isinstance(config_input, str):
        if config_input.startswith("preset:"):
            return _resolve_via_ref(
                _preset_ref(
                    config_input[len("preset:") :],
                    use_unordered=unordered,
                    use_offline=offline,
                )
            )
        if config_input.startswith("template:"):
            return _resolve_via_ref(
                {
                    "kind": "template",
                    "template": config_input[len("template:") :],
                    "unordered": bool(unordered),
                }
            )
        if config_input.startswith("module:") and ":" in config_input[len("module:") :]:
            target = config_input[len("module:") :]
            mod_ref: dict[str, Any] = {"kind": "module", "target": target}
            if unordered:
                mod_ref["unordered"] = True
            if offline:
                mod_ref["offline"] = True
            return _resolve_via_ref(mod_ref)
        if (
            ":" in config_input
            and not Path(config_input).expanduser().exists()
            and not config_input.endswith(".py")
        ):
            mod_ref = {"kind": "module", "target": config_input}
            if unordered:
                mod_ref["unordered"] = True
            if offline:
                mod_ref["offline"] = True
            return _resolve_via_ref(mod_ref)
        return _resolve_file_path(config_input)

    if isinstance(config_input, Path):
        return _resolve_file_path(config_input)

    raise ConfigValidationError(
        f"Unsupported config_path type: {type(config_input).__name__}"
    )


def _validate_and_warn_sizes(config: LoadedConfig) -> None:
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

    if config.official_max_n is not None:
        for s in config.sizes:
            if s > config.official_max_n:
                slug_part = (
                    f" for '{config.problem_slug}'"
                    if config.problem_slug is not None
                    else ""
                )
                sys.stderr.write(
                    f"Warning: size {s} exceeds official LeetCode constraint "
                    f"max_n={config.official_max_n}{slug_part}\n"
                )


def _read_status(status_path: Path) -> dict[str, Any]:
    try:
        if status_path.exists():
            return json.loads(status_path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}


_STDERR_SLICE_LIMIT_BYTES: Final[int] = 32_768
_STDERR_HEAD_BYTES: Final[int] = 8_192
_MAX_RESP_LINE_BYTES: Final[int] = 4 * 1024 * 1024
_SHUTDOWN_WRITE_TIMEOUT_S: Final[float] = 0.05
_SHUTDOWN_WAIT_TIMEOUT_S: Final[float] = 0.5
_HAS_WAITID_NOWAIT: Final[bool] = (
    hasattr(os, "waitid")
    and hasattr(os, "P_PID")
    and hasattr(os, "WEXITED")
    and hasattr(os, "WNOWAIT")
    and hasattr(os, "WNOHANG")
)


def _wait_exit_no_reap(pid: int, timeout_s: float) -> bool:
    """Wait until pid exits without reaping it (keeps PID un-reusable)."""
    if not _HAS_WAITID_NOWAIT:
        return False
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            info = os.waitid(
                os.P_PID, pid, os.WEXITED | os.WNOWAIT | os.WNOHANG
            )
        except ChildProcessError:
            return True
        except OSError:
            return False
        if info is not None:
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            return False
        time.sleep(min(0.005, remaining))


def _build_worker_env() -> dict[str, str]:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    pp_parts = [p for p in existing_pp.split(os.pathsep) if p]
    if _SRC_ROOT not in pp_parts:
        env["PYTHONPATH"] = (
            f"{_SRC_ROOT}{os.pathsep}{existing_pp}" if existing_pp else _SRC_ROOT
        )
    return env


def _read_stderr_slice(
    stderr_file: Any,
    start_offset: int,
    *,
    limit: int = _STDERR_SLICE_LIMIT_BYTES,
) -> str:
    try:
        fd = stderr_file.fileno()
        cur_size = os.fstat(fd).st_size
        if cur_size <= start_offset:
            return ""
        total = cur_size - start_offset
        if total <= limit:
            raw = os.pread(fd, total, start_offset)
            return raw.decode("utf-8", errors="replace").strip()
        head_len = min(_STDERR_HEAD_BYTES, limit // 2)
        tail_len = max(0, limit - head_len)
        head = os.pread(fd, head_len, start_offset).decode("utf-8", errors="replace")
        tail = (
            os.pread(fd, tail_len, cur_size - tail_len).decode("utf-8", errors="replace")
            if tail_len > 0
            else ""
        )
        return f"{head}\n... [truncated stderr] ...\n{tail}".strip()
    except Exception:
        return ""


def _unwrap_worker_result(
    data: dict[str, Any],
    *,
    req: dict[str, Any],
    default_label: str,
) -> dict[str, Any]:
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
                if m.get("expected_repr") or m.get("actual_repr"):
                    if m.get("expected_repr"):
                        detail_lines.append(f"  expected={m.get('expected_repr')}")
                    if m.get("actual_repr"):
                        detail_lines.append(f"  actual={m.get('actual_repr')}")
                else:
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


def _build_timeout_error(
    status_path: Path,
    req: dict[str, Any],
    *,
    timeout: float,
    default_label: str,
) -> BenchmarkTimeoutError:
    status = _read_status(status_path)
    stage = str(status.get("stage", "")).strip()
    attributed_label = default_label if not stage or stage == "init" else stage
    attributed_size = int(status.get("size", req.get("size", 0)))
    attributed_stratum = str(status.get("stratum", req.get("stratum", "")))
    return BenchmarkTimeoutError(
        solution_label=attributed_label,
        size=attributed_size,
        stratum=attributed_stratum,
        timeout_s=timeout,
    )


class _SessionTimeout(Exception):
    pass


class _WorkerSession:
    """Reusable persistent worker subprocess communicating over dedicated pipes."""

    def __init__(self) -> None:
        self._proc: subprocess.Popen[bytes] | None = None
        self._req_w_fd: int | None = None
        self._resp_r_fd: int | None = None
        self._stderr_file: Any = None
        self._resp_buf = bytearray()
        self.last_spawn_s: float = 0.0

    def __enter__(self) -> _WorkerSession:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self._shutdown_proc()

    def _close_exited(self) -> None:
        req_w_fd = self._req_w_fd
        resp_r_fd = self._resp_r_fd
        stderr_file = self._stderr_file
        self._proc = None
        self._req_w_fd = None
        self._resp_r_fd = None
        self._stderr_file = None
        self._resp_buf.clear()
        for fd in (req_w_fd, resp_r_fd):
            if fd is not None:
                with contextlib.suppress(OSError):
                    os.close(fd)
        if stderr_file is not None:
            with contextlib.suppress(Exception):
                stderr_file.close()

    def _ensure_proc(
        self,
        *,
        deadline: float,
        req: dict[str, Any],
        status_path: Path,
        timeout: float,
        default_label: str,
    ) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                self.last_spawn_s = 0.0
                return
            self._close_exited()
        elif self._stderr_file is not None or self._req_w_fd is not None or self._resp_r_fd is not None:
            self._close_exited()
        self._spawn(
            deadline=deadline,
            req=req,
            status_path=status_path,
            timeout=timeout,
            default_label=default_label,
        )

    def _wait_ready(
        self,
        *,
        deadline: float,
        req: dict[str, Any],
        status_path: Path,
        timeout: float,
        default_label: str,
    ) -> None:
        assert self._resp_r_fd is not None
        resp_r_fd = self._resp_r_fd
        ready_line: bytes | None = None
        eof = False
        sel = selectors.DefaultSelector()
        try:
            sel.register(resp_r_fd, selectors.EVENT_READ, "read")
            while ready_line is None and not eof:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise _SessionTimeout()
                events = sel.select(timeout=remaining)
                if not events:
                    raise _SessionTimeout()
                try:
                    chunk = os.read(resp_r_fd, 65536)
                except BlockingIOError:
                    continue
                except OSError:
                    eof = True
                    break
                if not chunk:
                    eof = True
                    break
                self._resp_buf.extend(chunk)
                nl = self._resp_buf.find(b"\n")
                if (nl != -1 and nl > _MAX_RESP_LINE_BYTES) or (
                    nl == -1 and len(self._resp_buf) > _MAX_RESP_LINE_BYTES
                ):
                    self._kill_and_reap()
                    raise BenchmarkRuntimeError(
                        solution_label=default_label,
                        size=int(req.get("size", 0)),
                        stratum=str(req.get("stratum", "")),
                        traceback_text=(
                            f"Worker ready line exceeded {_MAX_RESP_LINE_BYTES} bytes."
                        ),
                    )
                if nl != -1:
                    ready_line = bytes(self._resp_buf[:nl])
                    del self._resp_buf[: nl + 1]
        except _SessionTimeout as exc:
            self._kill_and_reap()
            raise _build_timeout_error(
                status_path,
                req,
                timeout=timeout,
                default_label=default_label,
            ) from exc
        finally:
            sel.close()

        if ready_line is None:
            detail, returncode = self._kill_and_reap(
                read_stderr_from=0, wait_first=True
            )
            if not detail:
                detail = (
                    f"Worker exited with return code {returncode} during startup."
                )
            raise BenchmarkRuntimeError(
                solution_label=default_label,
                size=int(req.get("size", 0)),
                stratum=str(req.get("stratum", "")),
                traceback_text=detail,
            )

        try:
            ready_msg = json.loads(ready_line.decode("utf-8"))
        except Exception as exc:
            self._kill_and_reap(read_stderr_from=0, wait_first=True)
            raise BenchmarkRuntimeError(
                solution_label=default_label,
                size=int(req.get("size", 0)),
                stratum=str(req.get("stratum", "")),
                traceback_text=f"Corrupt worker ready handshake: {exc}",
            ) from exc

        if (
            not isinstance(ready_msg, dict)
            or ready_msg.get("ready") is not True
            or self._resp_buf
        ):
            self._kill_and_reap(read_stderr_from=0, wait_first=True)
            raise BenchmarkRuntimeError(
                solution_label=default_label,
                size=int(req.get("size", 0)),
                stratum=str(req.get("stratum", "")),
                traceback_text=f"Invalid worker ready handshake: {ready_msg!r}",
            )

    def _spawn(
        self,
        *,
        deadline: float,
        req: dict[str, Any],
        status_path: Path,
        timeout: float,
        default_label: str,
    ) -> None:
        t0 = time.monotonic()
        req_r_fd: int | None = None
        req_w_fd: int | None = None
        resp_r_fd: int | None = None
        resp_w_fd: int | None = None
        stderr_file: Any = None
        proc: subprocess.Popen[bytes] | None = None
        try:
            req_r_fd, req_w_fd = os.pipe()
            resp_r_fd, resp_w_fd = os.pipe()
            stderr_file = tempfile.TemporaryFile()
            env = _build_worker_env()
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "leetbench._worker",
                    "--server",
                    str(req_r_fd),
                    str(resp_w_fd),
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=stderr_file,
                start_new_session=True,
                pass_fds=(req_r_fd, resp_w_fd),
                env=env,
            )
            os.close(req_r_fd)
            req_r_fd = None
            os.close(resp_w_fd)
            resp_w_fd = None
            os.set_blocking(req_w_fd, False)
            os.set_blocking(resp_r_fd, False)
        except BaseException:
            for fd in (req_r_fd, req_w_fd, resp_r_fd, resp_w_fd):
                if fd is not None:
                    with contextlib.suppress(OSError):
                        os.close(fd)
            if proc is not None:
                if proc.returncode is None:
                    with contextlib.suppress(ProcessLookupError, PermissionError):
                        os.killpg(proc.pid, signal.SIGKILL)
                with contextlib.suppress(Exception):
                    proc.wait(timeout=2.0)
            if stderr_file is not None:
                with contextlib.suppress(Exception):
                    stderr_file.close()
            raise

        self._proc = proc
        self._req_w_fd = req_w_fd
        self._resp_r_fd = resp_r_fd
        self._stderr_file = stderr_file
        self._resp_buf.clear()

        try:
            self._wait_ready(
                deadline=deadline,
                req=req,
                status_path=status_path,
                timeout=timeout,
                default_label=default_label,
            )
        except BaseException:
            if self._proc is not None:
                self._kill_and_reap()
            raise

        self.last_spawn_s = time.monotonic() - t0

    def _kill_and_reap(
        self,
        *,
        read_stderr_from: int | None = None,
        wait_first: bool = False,
    ) -> tuple[str, int | None]:
        proc = self._proc
        req_w_fd = self._req_w_fd
        resp_r_fd = self._resp_r_fd
        stderr_file = self._stderr_file
        self._proc = None
        self._req_w_fd = None
        self._resp_r_fd = None
        self._stderr_file = None
        self._resp_buf.clear()

        for fd in (req_w_fd, resp_r_fd):
            if fd is not None:
                with contextlib.suppress(OSError):
                    os.close(fd)

        returncode: int | None = None
        if proc is not None:
            if wait_first and proc.returncode is None and _HAS_WAITID_NOWAIT:
                _wait_exit_no_reap(proc.pid, _SHUTDOWN_WAIT_TIMEOUT_S)
            if proc.returncode is None:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(proc.pid, signal.SIGKILL)
            try:
                returncode = proc.wait(timeout=2.0)
            except Exception:
                returncode = proc.poll()

        detail = ""
        if read_stderr_from is not None and stderr_file is not None:
            detail = _read_stderr_slice(stderr_file, read_stderr_from)

        if stderr_file is not None:
            with contextlib.suppress(Exception):
                stderr_file.close()
        return detail, returncode

    def _reap_dirty_proc(self) -> None:
        proc = self._proc
        req_w_fd = self._req_w_fd
        resp_r_fd = self._resp_r_fd
        stderr_file = self._stderr_file
        self._proc = None
        self._req_w_fd = None
        self._resp_r_fd = None
        self._stderr_file = None
        self._resp_buf.clear()

        if req_w_fd is not None:
            with contextlib.suppress(OSError):
                os.close(req_w_fd)

        if proc is not None and proc.returncode is None:
            if _HAS_WAITID_NOWAIT:
                _wait_exit_no_reap(proc.pid, _SHUTDOWN_WAIT_TIMEOUT_S)
                if proc.returncode is None:
                    with contextlib.suppress(ProcessLookupError, PermissionError):
                        os.killpg(proc.pid, signal.SIGKILL)
                with contextlib.suppress(Exception):
                    proc.wait(timeout=2.0)
            else:
                try:
                    proc.wait(timeout=_SHUTDOWN_WAIT_TIMEOUT_S)
                except Exception:
                    if proc.returncode is None:
                        with contextlib.suppress(ProcessLookupError, PermissionError):
                            os.killpg(proc.pid, signal.SIGKILL)
                    with contextlib.suppress(Exception):
                        proc.wait(timeout=2.0)

        if resp_r_fd is not None:
            with contextlib.suppress(OSError):
                os.close(resp_r_fd)
        if stderr_file is not None:
            with contextlib.suppress(Exception):
                stderr_file.close()

    def _shutdown_proc(self) -> None:
        proc = self._proc
        req_w_fd = self._req_w_fd
        resp_r_fd = self._resp_r_fd
        stderr_file = self._stderr_file
        self._proc = None
        self._req_w_fd = None
        self._resp_r_fd = None
        self._stderr_file = None
        self._resp_buf.clear()

        if req_w_fd is not None:
            if proc is not None and proc.poll() is None:
                data = b'{"cmd":"shutdown"}\n'
                view = memoryview(data)
                off = 0
                deadline = time.monotonic() + _SHUTDOWN_WRITE_TIMEOUT_S
                sel = selectors.DefaultSelector()
                try:
                    sel.register(req_w_fd, selectors.EVENT_WRITE)
                    while off < len(view):
                        rem = deadline - time.monotonic()
                        if rem <= 0.0 or not sel.select(timeout=rem):
                            break
                        try:
                            n = os.write(req_w_fd, view[off:])
                        except BlockingIOError:
                            continue
                        except OSError:
                            break
                        if n == 0:
                            break
                        off += n
                except (OSError, ValueError):
                    pass
                finally:
                    sel.close()
            with contextlib.suppress(OSError):
                os.close(req_w_fd)

        if proc is not None and proc.returncode is None:
            if _HAS_WAITID_NOWAIT:
                _wait_exit_no_reap(proc.pid, _SHUTDOWN_WAIT_TIMEOUT_S)
                if proc.returncode is None:
                    with contextlib.suppress(ProcessLookupError, PermissionError):
                        os.killpg(proc.pid, signal.SIGKILL)
                with contextlib.suppress(Exception):
                    proc.wait(timeout=2.0)
            else:
                try:
                    proc.wait(timeout=_SHUTDOWN_WAIT_TIMEOUT_S)
                except Exception:
                    if proc.returncode is None:
                        with contextlib.suppress(ProcessLookupError, PermissionError):
                            os.killpg(proc.pid, signal.SIGKILL)
                    with contextlib.suppress(Exception):
                        proc.wait(timeout=2.0)

        if resp_r_fd is not None:
            with contextlib.suppress(OSError):
                os.close(resp_r_fd)
        if stderr_file is not None:
            with contextlib.suppress(Exception):
                stderr_file.close()

    def request(
        self,
        req: dict[str, Any],
        *,
        status_path: Path,
        timeout: float,
        default_label: str,
    ) -> dict[str, Any]:
        req_bytes = (
            json.dumps(
                {"req": req, "status_path": str(status_path)},
                ensure_ascii=True,
                allow_nan=False,
            ).encode("ascii")
            + b"\n"
        )
        deadline = time.monotonic() + timeout
        self._ensure_proc(
            deadline=deadline,
            req=req,
            status_path=status_path,
            timeout=timeout,
            default_label=default_label,
        )
        if self._resp_buf:
            self._kill_and_reap()
            self._spawn(
                deadline=deadline,
                req=req,
                status_path=status_path,
                timeout=timeout,
                default_label=default_label,
            )
            if self._resp_buf:
                self._kill_and_reap()
                raise BenchmarkRuntimeError(
                    solution_label=default_label,
                    size=int(req.get("size", 0)),
                    stratum=str(req.get("stratum", "")),
                    traceback_text=(
                        "Protocol desync: unexpected buffered bytes from worker."
                    ),
                )
        assert self._proc is not None
        assert self._req_w_fd is not None
        assert self._resp_r_fd is not None
        assert self._stderr_file is not None

        req_w_fd = self._req_w_fd
        resp_r_fd = self._resp_r_fd
        start_offset = os.fstat(self._stderr_file.fileno()).st_size

        write_view = memoryview(req_bytes)
        write_off = 0
        write_len = len(write_view)
        resp_line: bytes | None = None
        eof = False
        write_err: OSError | None = None

        try:
            sel = selectors.DefaultSelector()
            try:
                sel.register(req_w_fd, selectors.EVENT_WRITE, "write")
                sel.register(resp_r_fd, selectors.EVENT_READ, "read")
                while resp_line is None:
                    nl = self._resp_buf.find(b"\n")
                    if nl != -1:
                        if nl > _MAX_RESP_LINE_BYTES:
                            self._kill_and_reap()
                            raise BenchmarkRuntimeError(
                                solution_label=default_label,
                                size=int(req.get("size", 0)),
                                stratum=str(req.get("stratum", "")),
                                traceback_text=(
                                    f"Worker response exceeded {_MAX_RESP_LINE_BYTES} bytes."
                                ),
                            )
                        resp_line = bytes(self._resp_buf[:nl])
                        del self._resp_buf[: nl + 1]
                        break
                    if eof:
                        break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        raise _SessionTimeout()
                    events = sel.select(timeout=remaining)
                    if not events:
                        raise _SessionTimeout()
                    for key, _mask in events:
                        if key.data == "write":
                            try:
                                n = os.write(req_w_fd, write_view[write_off:])
                            except BlockingIOError:
                                continue
                            except OSError as exc:
                                write_err = exc
                                with contextlib.suppress(KeyError, ValueError):
                                    sel.unregister(req_w_fd)
                                continue
                            if n == 0:
                                write_err = BrokenPipeError("Pipe write returned 0 bytes")
                                with contextlib.suppress(KeyError, ValueError):
                                    sel.unregister(req_w_fd)
                                continue
                            write_off += n
                            if write_off >= write_len:
                                with contextlib.suppress(KeyError, ValueError):
                                    sel.unregister(req_w_fd)
                        elif key.data == "read":
                            try:
                                chunk = os.read(resp_r_fd, 65536)
                            except BlockingIOError:
                                continue
                            except OSError as exc:
                                eof = True
                                if write_err is None:
                                    write_err = exc
                                with contextlib.suppress(KeyError, ValueError):
                                    sel.unregister(resp_r_fd)
                                continue
                            if not chunk:
                                eof = True
                                with contextlib.suppress(KeyError, ValueError):
                                    sel.unregister(resp_r_fd)
                                continue
                            self._resp_buf.extend(chunk)
                            nl = self._resp_buf.find(b"\n")
                            if (nl != -1 and nl > _MAX_RESP_LINE_BYTES) or (
                                nl == -1 and len(self._resp_buf) > _MAX_RESP_LINE_BYTES
                            ):
                                self._kill_and_reap()
                                raise BenchmarkRuntimeError(
                                    solution_label=default_label,
                                    size=int(req.get("size", 0)),
                                    stratum=str(req.get("stratum", "")),
                                    traceback_text=(
                                        f"Worker response exceeded {_MAX_RESP_LINE_BYTES} bytes."
                                    ),
                                )
                            if nl != -1:
                                resp_line = bytes(self._resp_buf[:nl])
                                del self._resp_buf[: nl + 1]
            except _SessionTimeout as exc:
                self._kill_and_reap()
                raise _build_timeout_error(
                    status_path,
                    req,
                    timeout=timeout,
                    default_label=default_label,
                ) from exc
            finally:
                sel.close()

            if resp_line is None:
                detail, returncode = self._kill_and_reap(
                    read_stderr_from=start_offset,
                    wait_first=True,
                )
                if not detail:
                    if write_err is not None:
                        detail = (
                            f"Worker pipe error ({type(write_err).__name__}: {write_err}) "
                            f"(exit code {returncode})."
                        )
                    else:
                        detail = (
                            f"Worker exited with return code {returncode} "
                            "without producing output."
                        )
                raise BenchmarkRuntimeError(
                    solution_label=default_label,
                    size=int(req.get("size", 0)),
                    stratum=str(req.get("stratum", "")),
                    traceback_text=detail,
                )

            try:
                envelope = json.loads(resp_line.decode("utf-8"))
            except Exception as exc:
                self._kill_and_reap()
                raise BenchmarkRuntimeError(
                    solution_label=default_label,
                    size=int(req.get("size", 0)),
                    stratum=str(req.get("stratum", "")),
                    traceback_text=f"Corrupt worker result JSON: {exc}",
                ) from exc

            if (
                not isinstance(envelope, dict)
                or not envelope.get("ok", False)
                or not isinstance(envelope.get("payload"), dict)
            ):
                self._kill_and_reap()
                raise BenchmarkRuntimeError(
                    solution_label=default_label,
                    size=int(req.get("size", 0)),
                    stratum=str(req.get("stratum", "")),
                    traceback_text=f"Corrupt worker response envelope: {envelope!r}",
                )

            if write_off < write_len:
                self._kill_and_reap()
            elif bool(envelope.get("dirty", False)):
                self._reap_dirty_proc()

            return _unwrap_worker_result(
                envelope["payload"], req=req, default_label=default_label
            )
        finally:
            with contextlib.suppress(OSError):
                status_path.unlink(missing_ok=True)
            with contextlib.suppress(OSError):
                status_path.with_name(f".{status_path.name}.tmp").unlink(missing_ok=True)


_ACTIVE_WORKER: ContextVar[_WorkerSession | None] = ContextVar(
    "_ACTIVE_WORKER", default=None
)


def _invoke_worker(
    req: dict[str, Any],
    *,
    work_dir: Path,
    seq_id: int,
    timeout: float,
    default_label: str,
) -> dict[str, Any]:
    status_path = work_dir / f"status_{seq_id}.json"
    session = _ACTIVE_WORKER.get()
    if session is not None:
        return session.request(
            req,
            status_path=status_path,
            timeout=timeout,
            default_label=default_label,
        )

    req_path = work_dir / f"req_{seq_id}.json"
    res_path = work_dir / f"res_{seq_id}.json"

    req_path.write_text(json.dumps(req), encoding="utf-8")
    env = _build_worker_env()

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
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
        try:
            proc.communicate(timeout=2.0)
        except Exception:
            proc.wait()

        raise _build_timeout_error(
            status_path,
            req,
            timeout=timeout,
            default_label=default_label,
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

    return _unwrap_worker_result(data, req=req, default_label=default_label)


def _run_profiling_nonfatal(
    *,
    solution_path: str,
    method: str | None,
    config_path: str,
    config_ref: dict[str, Any] | None,
    recursion_limit: int | None,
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
                "config_ref": config_ref,
                "recursion_limit": recursion_limit,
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


def _run_opcodes_nonfatal(
    *,
    solution_path: str,
    method: str | None,
    config_path: str,
    config_ref: dict[str, Any] | None,
    recursion_limit: int | None,
    size: int,
    stratum: str,
    seed: int,
    timeout: float,
    median_ns: float,
    work_dir: Path,
    seq_id: int,
    solution_label: str,
) -> tuple[OpcodeStats, bool]:
    max_opcode_ns = min(20_000_000.0, (timeout * 0.6 / 360.0) * 1e9)
    if median_ns > max_opcode_ns:
        return (
            OpcodeStats(
                measured=False,
                opcodes=None,
                agreed=False,
                note="Skipped opcode pass: runtime exceeded safe settrace budget.",
            ),
            False,
        )
    try:
        res = _invoke_worker(
            {
                "mode": "opcodes_single",
                "solution_path": solution_path,
                "method": method,
                "config_path": config_path,
                "config_ref": config_ref,
                "recursion_limit": recursion_limit,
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
    except BenchmarkTimeoutError:
        return (
            OpcodeStats(
                measured=False,
                opcodes=None,
                agreed=False,
                note="Skipped opcode pass: runtime exceeded safe settrace budget.",
            ),
            True,
        )
    except LeetBenchError as exc:
        return (
            OpcodeStats(
                measured=False,
                opcodes=None,
                agreed=False,
                note=f"Skipped opcode pass ({type(exc).__name__}): {exc}",
            ),
            True,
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
    return (
        OpcodeStats(
            measured=True,
            opcodes=opcodes,
            run1_opcodes=int(run1) if run1 is not None else None,
            run2_opcodes=int(run2) if run2 is not None else None,
            agreed=agreed,
            note=note,
        ),
        True,
    )


def _measure_aa_noise_floor(
    *,
    sol_a_path: str,
    method_a: str,
    config_path: str,
    config_ref: dict[str, Any] | None,
    recursion_limit: int | None,
    size: int,
    stratum: str,
    samples: int,
    warmup: int,
    seed: int,
    timeout: float,
    work_dir: Path,
    seq_id: int,
    progress: Callable[[str], None] | None = None,
) -> float:
    try:
        aa_res = _invoke_worker(
            {
                "mode": "compare_pair",
                "solution_a_path": sol_a_path,
                "solution_b_path": sol_a_path,
                "method_a": method_a,
                "method_b": method_a,
                "config_path": config_path,
                "config_ref": config_ref,
                "recursion_limit": recursion_limit,
                "size": size,
                "stratum": stratum,
                "samples": max(samples, 10),
                "warmup": warmup,
                "seed": seed + 1009,
            },
            work_dir=work_dir,
            seq_id=seq_id,
            timeout=float(timeout),
            default_label="solution_a",
        )
        raw_aa1 = [float(x) for x in aa_res["raw_a_ns"]]
        raw_aa2 = [float(x) for x in aa_res["raw_b_ns"]]
        if not raw_aa1 or not raw_aa2:
            return 0.05
        med_aa1 = float(statistics.median(raw_aa1))
        med_aa2 = float(statistics.median(raw_aa2))
        aa_ratio = med_aa1 / max(med_aa2, 1e-12)
        aa_ci_low, aa_ci_high = _bootstrap_ratio_ci(
            raw_aa1, raw_aa2, seed=seed + 1009
        )
        obs_dev = abs(aa_ratio - 1.0)
        if aa_ci_low is not None and aa_ci_high is not None:
            ci_dev = max(abs(1.0 - aa_ci_low), abs(aa_ci_high - 1.0))
        else:
            ci_dev = 0.0
        floor = max(0.05, obs_dev, ci_dev)
        return floor if math.isfinite(floor) else 0.05
    except (
        LeetBenchError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        statistics.StatisticsError,
    ) as exc:
        _emit_progress(
            progress,
            f"A/A noise floor measurement failed ({type(exc).__name__}: {exc}); using 5.0% fallback.",
        )
        return 0.05


def _resolve_dataset_offline(
    offline: bool,
    worker_config_ref: dict[str, Any] | None,
    config_input: Any,
) -> bool:
    if offline or (worker_config_ref or {}).get("offline", False):
        return True
    from leetbench.config_api import BenchmarkConfig as _BenchmarkConfig

    return isinstance(config_input, _BenchmarkConfig) and config_input.offline


def run_benchmark(
    solution_path: str | Path,
    config_path: str | Path | ProblemSpec | BenchmarkConfig | dict[str, Any],
    *,
    method: str | None = None,
    samples: int = 15,
    warmup: int = 3,
    seed: int = 42,
    timeout: float = 10.0,
    strata: Sequence[str] | None = None,
    sizes: Sequence[int] | None = None,
    recursion_limit: int | None = None,
    profile: bool = True,
    unordered: bool = False,
    offline: bool = False,
    progress: Callable[[str], None] | None = None,
) -> RunResult:
    """Run correctness validation, timing, memory, scaling, AST diagnostics, and profiling."""
    _validate_run_params(
        samples=samples,
        warmup=warmup,
        seed=seed,
        timeout=timeout,
        recursion_limit=recursion_limit,
    )

    _emit_progress(progress, "Validating solution and config...")
    sol = load_solution(solution_path, method=method)

    measurements: list[SizeMeasurement] = []
    cases_validated = 0
    validation_note: str | None = None

    with tempfile.TemporaryDirectory(prefix="leetbench_run_") as tmp_dir_str:
        work_dir = Path(tmp_dir_str)
        with _WorkerSession() as session:
            token = _ACTIVE_WORKER.set(session)
            try:
                (
                    config,
                    summary_file_path,
                    summary_config_ref,
                    worker_config_path,
                    worker_config_ref,
                ) = _resolve_runner_config(
                    config_path,
                    sizes=sizes,
                    strata=strata,
                    work_dir=work_dir,
                    unordered=unordered,
                    offline=offline,
                )
                _validate_and_warn_sizes(config)
                validate_generator_compatibility(sol.info, config, seed=seed)
                validation_passed: bool | None = True if config.has_validate else None
                seq_id = 0

                if config.tier == "dataset":
                    _emit_progress(
                        progress,
                        f"Validating against static dataset cases ({config.problem_slug})...",
                    )
                    seq_id += 1
                    eff_ds_offline = _resolve_dataset_offline(
                        offline, worker_config_ref, config_path
                    )
                    ds_res = _invoke_worker(
                        {
                            "mode": "validate_dataset",
                            "solution_path": sol.info.file_path,
                            "method": sol.info.method_name,
                            "config_path": worker_config_path,
                            "config_ref": worker_config_ref,
                            "recursion_limit": recursion_limit,
                            "unordered": bool(config.unordered or unordered),
                            "offline": eff_ds_offline,
                            "size": 0,
                            "stratum": "dataset",
                            "solution_label": "solution",
                        },
                        work_dir=work_dir,
                        seq_id=seq_id,
                        timeout=max(float(timeout), 30.0),
                        default_label="solution",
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
                                progress,
                                f"Validating correctness (size={size}, stratum={stratum})...",
                            )
                            seq_id += 1
                            res = _invoke_worker(
                                {
                                    "mode": "validate_single",
                                    "solution_path": sol.info.file_path,
                                    "method": sol.info.method_name,
                                    "config_path": worker_config_path,
                                    "config_ref": worker_config_ref,
                                    "recursion_limit": recursion_limit,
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

                ordered_sizes = (
                    list(config.sizes) if config.sizes_explicit else sorted(config.sizes)
                )
                for stratum in config.strata:
                    for completed_in_stratum, size in enumerate(ordered_sizes, start=1):
                        if (not config.sizes_explicit) and config.has_validate:
                            _emit_progress(
                                progress,
                                f"Validating correctness (size={size}, stratum={stratum})...",
                            )
                            seq_id += 1
                            val_res = _invoke_worker(
                                {
                                    "mode": "validate_single",
                                    "solution_path": sol.info.file_path,
                                    "method": sol.info.method_name,
                                    "config_path": worker_config_path,
                                    "config_ref": worker_config_ref,
                                    "recursion_limit": recursion_limit,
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
                            cases_validated += int(val_res.get("cases_validated", 0))

                        _emit_progress(
                            progress,
                            f"Measuring runtime & memory (size={size}, stratum={stratum})...",
                        )
                        seq_id += 1
                        t_start = time.monotonic()
                        res = _invoke_worker(
                            {
                                "mode": "measure_single",
                                "solution_path": sol.info.file_path,
                                "method": sol.info.method_name,
                                "config_path": worker_config_path,
                                "config_ref": worker_config_ref,
                                "recursion_limit": recursion_limit,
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
                        worker_elapsed = max(
                            0.0, (time.monotonic() - t_start) - session.last_spawn_s
                        )
                        timing = _compute_timing_stats(
                            res["raw_ns"],
                            inner_reps=int(res.get("inner_reps", 1)),
                        )
                        memory = MemoryStats(
                            measured=True,
                            current_bytes=int(res["current_bytes"]),
                            peak_bytes=int(res["peak_bytes"]),
                            note=MEMORY_NOTE,
                        )

                        seq_id += 1
                        op_stats, ran_opcodes = _run_opcodes_nonfatal(
                            solution_path=sol.info.file_path,
                            method=sol.info.method_name,
                            config_path=worker_config_path,
                            config_ref=worker_config_ref,
                            recursion_limit=recursion_limit,
                            size=size,
                            stratum=stratum,
                            seed=seed,
                            timeout=float(timeout),
                            median_ns=timing.median_ns,
                            work_dir=work_dir,
                            seq_id=seq_id,
                            solution_label="solution",
                        )
                        if ran_opcodes:
                            _emit_progress(
                                progress,
                                f"Counted Python opcodes (size={size}, stratum={stratum})",
                            )
                        else:
                            seq_id -= 1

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
                            and completed_in_stratum >= 1
                            and _exceeded_adaptive_budget(
                                worker_elapsed=worker_elapsed,
                                max_med=timing.median_ns,
                                samples=samples,
                                warmup=warmup,
                                timeout=float(timeout),
                            )
                        ):
                            _emit_progress(
                                progress,
                                f"Stopping adaptive ladder after size={size} (stratum={stratum}) within budget",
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
                        progress,
                        f"Profiling hotspots (size={prof_size}, stratum={prof_stratum})...",
                    )
                    seq_id += 1
                    profile_result = _run_profiling_nonfatal(
                        solution_path=sol.info.file_path,
                        method=sol.info.method_name,
                        config_path=worker_config_path,
                        config_ref=worker_config_ref,
                        recursion_limit=recursion_limit,
                        size=prof_size,
                        stratum=prof_stratum,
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
            finally:
                _ACTIVE_WORKER.reset(token)

    _emit_progress(progress, "Analyzing scaling and AST diagnostics...")
    scaling: list[ScalingResult] = []
    opcode_scaling: list[ScalingResult] = []
    for stratum in config.strata:
        stratum_rows = [m for m in measurements if m.stratum == stratum]
        pts = [(m.size, m.timing.median_ns) for m in stratum_rows]
        iqrs = [m.timing.iqr_ns for m in stratum_rows]
        raw_seqs = [m.timing.raw_ns for m in stratum_rows]
        scaling.append(
            fit_complexity(
                pts,
                stratum=stratum,
                iqrs_ns=iqrs,
                raw_samples_ns=raw_seqs,
                bootstrap_seed=seed,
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
        _append_opcode_scaling(opcode_scaling, op_pts, stratum=stratum)

    diagnostics = analyze_ast(sol.info.file_path)

    cfg_summary = _build_config_summary(
        config=config,
        summary_file_path=summary_file_path,
        summary_config_ref=summary_config_ref,
        measured_sizes=measured_sizes,
        samples=samples,
        warmup=warmup,
        seed=seed,
        timeout=timeout,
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
        opcode_scaling=opcode_scaling,
        opcode_note=OPCODE_NOTE,
    )
    result.conclusions = _generate_run_conclusions(
        result, validation_note=validation_note
    )
    return result


def compare_solutions(
    solution_a_path: str | Path,
    solution_b_path: str | Path,
    config_path: str | Path | ProblemSpec | BenchmarkConfig | dict[str, Any],
    *,
    method: str | None = None,
    method_a: str | None = None,
    method_b: str | None = None,
    samples: int = 15,
    warmup: int = 3,
    seed: int = 42,
    timeout: float = 10.0,
    strata: Sequence[str] | None = None,
    sizes: Sequence[int] | None = None,
    recursion_limit: int | None = None,
    profile: bool = True,
    unordered: bool = False,
    offline: bool = False,
    progress: Callable[[str], None] | None = None,
) -> CompareResult:
    """Differential-test and benchmark two LeetCode solutions head-to-head."""
    _validate_run_params(
        samples=samples,
        warmup=warmup,
        seed=seed,
        timeout=timeout,
        recursion_limit=recursion_limit,
    )

    eff_method_a = method_a if method_a is not None else method
    eff_method_b = method_b if method_b is not None else method

    _emit_progress(progress, "Validating solutions and config...")
    sol_a = load_solution(solution_a_path, method=eff_method_a)
    sol_b = load_solution(solution_b_path, method=eff_method_b)

    cases_checked = 0
    dataset_note: str | None = None
    measured_rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="leetbench_cmp_") as tmp_dir_str:
        work_dir = Path(tmp_dir_str)
        with _WorkerSession() as session:
            token = _ACTIVE_WORKER.set(session)
            try:
                (
                    config,
                    summary_file_path,
                    summary_config_ref,
                    worker_config_path,
                    worker_config_ref,
                ) = _resolve_runner_config(
                    config_path,
                    sizes=sizes,
                    strata=strata,
                    work_dir=work_dir,
                    unordered=unordered,
                    offline=offline,
                )
                _validate_and_warn_sizes(config)
                validate_generator_compatibility(sol_a.info, config, seed=seed)
                validate_generator_compatibility(sol_b.info, config, seed=seed)
                seq_id = 0

                if config.tier == "dataset":
                    ds_timeout = max(float(timeout), 30.0)
                    static_counts: list[int] = []
                    eff_ds_offline = _resolve_dataset_offline(
                        offline, worker_config_ref, config_path
                    )
                    for sol_obj, lbl in ((sol_a, "solution_a"), (sol_b, "solution_b")):
                        _emit_progress(
                            progress,
                            f"Validating {lbl} against static dataset cases ({config.problem_slug})...",
                        )
                        seq_id += 1
                        ds_res = _invoke_worker(
                            {
                                "mode": "validate_dataset",
                                "solution_path": sol_obj.info.file_path,
                                "method": sol_obj.info.method_name,
                                "config_path": worker_config_path,
                                "config_ref": worker_config_ref,
                                "recursion_limit": recursion_limit,
                                "unordered": bool(config.unordered or unordered),
                                "offline": eff_ds_offline,
                                "size": 0,
                                "stratum": "dataset",
                                "solution_label": lbl,
                            },
                            work_dir=work_dir,
                            seq_id=seq_id,
                            timeout=ds_timeout,
                            default_label=lbl,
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
                                progress,
                                f"Differential check (size={size}, stratum={stratum})...",
                            )
                            seq_id += 1
                            diff_res = _invoke_worker(
                                {
                                    "mode": "differential_pair",
                                    "solution_a_path": sol_a.info.file_path,
                                    "solution_b_path": sol_b.info.file_path,
                                    "method_a": sol_a.info.method_name,
                                    "method_b": sol_b.info.method_name,
                                    "config_path": worker_config_path,
                                    "config_ref": worker_config_ref,
                                    "recursion_limit": recursion_limit,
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

                ordered_sizes = (
                    list(config.sizes) if config.sizes_explicit else sorted(config.sizes)
                )
                for stratum in config.strata:
                    for completed_in_stratum, size in enumerate(ordered_sizes, start=1):
                        if not config.sizes_explicit:
                            _emit_progress(
                                progress,
                                f"Differential check (size={size}, stratum={stratum})...",
                            )
                            seq_id += 1
                            diff_res = _invoke_worker(
                                {
                                    "mode": "differential_pair",
                                    "solution_a_path": sol_a.info.file_path,
                                    "solution_b_path": sol_b.info.file_path,
                                    "method_a": sol_a.info.method_name,
                                    "method_b": sol_b.info.method_name,
                                    "config_path": worker_config_path,
                                    "config_ref": worker_config_ref,
                                    "recursion_limit": recursion_limit,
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

                        _emit_progress(
                            progress,
                            f"Measuring A/B pair (size={size}, stratum={stratum})...",
                        )
                        seq_id += 1
                        t_start = time.monotonic()
                        cmp_res = _invoke_worker(
                            {
                                "mode": "compare_pair",
                                "solution_a_path": sol_a.info.file_path,
                                "solution_b_path": sol_b.info.file_path,
                                "method_a": sol_a.info.method_name,
                                "method_b": sol_b.info.method_name,
                                "config_path": worker_config_path,
                                "config_ref": worker_config_ref,
                                "recursion_limit": recursion_limit,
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
                        worker_elapsed = max(
                            0.0, (time.monotonic() - t_start) - session.last_spawn_s
                        )
                        stats_a = _compute_timing_stats(
                            cmp_res["raw_a_ns"],
                            inner_reps=int(cmp_res.get("inner_reps_a", 1)),
                        )
                        stats_b = _compute_timing_stats(
                            cmp_res["raw_b_ns"],
                            inner_reps=int(cmp_res.get("inner_reps_b", 1)),
                        )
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

                        seq_id += 1
                        op_a, ran_op_a = _run_opcodes_nonfatal(
                            solution_path=sol_a.info.file_path,
                            method=sol_a.info.method_name,
                            config_path=worker_config_path,
                            config_ref=worker_config_ref,
                            recursion_limit=recursion_limit,
                            size=size,
                            stratum=stratum,
                            seed=seed,
                            timeout=float(timeout),
                            median_ns=stats_a.median_ns,
                            work_dir=work_dir,
                            seq_id=seq_id,
                            solution_label="solution_a",
                        )
                        if not ran_op_a:
                            seq_id -= 1

                        seq_id += 1
                        op_b, ran_op_b = _run_opcodes_nonfatal(
                            solution_path=sol_b.info.file_path,
                            method=sol_b.info.method_name,
                            config_path=worker_config_path,
                            config_ref=worker_config_ref,
                            recursion_limit=recursion_limit,
                            size=size,
                            stratum=stratum,
                            seed=seed,
                            timeout=float(timeout),
                            median_ns=stats_b.median_ns,
                            work_dir=work_dir,
                            seq_id=seq_id,
                            solution_label="solution_b",
                        )
                        if not ran_op_b:
                            seq_id -= 1

                        if ran_op_a or ran_op_b:
                            _emit_progress(
                                progress,
                                f"Counted Python opcodes (size={size}, stratum={stratum})",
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
                            and completed_in_stratum >= 1
                            and _exceeded_adaptive_budget(
                                worker_elapsed=worker_elapsed,
                                max_med=max_med,
                                samples=samples,
                                warmup=warmup,
                                timeout=float(timeout),
                            )
                        ):
                            _emit_progress(
                                progress,
                                f"Stopping adaptive ladder after size={size} (stratum={stratum}) within budget",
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
                    progress,
                    f"Measuring A/A noise floor (size={aa_size}, stratum={aa_stratum})...",
                )
                seq_id += 1
                aa_noise_floor = _measure_aa_noise_floor(
                    sol_a_path=sol_a.info.file_path,
                    method_a=sol_a.info.method_name,
                    config_path=worker_config_path,
                    config_ref=worker_config_ref,
                    recursion_limit=recursion_limit,
                    size=aa_size,
                    stratum=aa_stratum,
                    samples=samples,
                    warmup=warmup,
                    seed=seed,
                    timeout=float(timeout),
                    work_dir=work_dir,
                    seq_id=seq_id,
                    progress=progress,
                )

                if profile:
                    prof_stratum = config.strata[0]
                    prof_sizes = [
                        int(r["size"]) for r in measured_rows if r["stratum"] == prof_stratum
                    ]
                    prof_size = max(prof_sizes) if prof_sizes else measured_sizes[-1]
                    _emit_progress(
                        progress,
                        f"Profiling hotspots (size={prof_size}, stratum={prof_stratum})...",
                    )
                    seq_id += 1
                    profile_a = _run_profiling_nonfatal(
                        solution_path=sol_a.info.file_path,
                        method=sol_a.info.method_name,
                        config_path=worker_config_path,
                        config_ref=worker_config_ref,
                        recursion_limit=recursion_limit,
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
                        config_path=worker_config_path,
                        config_ref=worker_config_ref,
                        recursion_limit=recursion_limit,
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
            finally:
                _ACTIVE_WORKER.reset(token)

    _emit_progress(progress, "Computing bootstrap verdicts, scaling, and AST diagnostics...")
    comparisons: list[ComparisonEntry] = [
        _build_comparison_entry(
            size=int(row["size"]),
            stratum=str(row["stratum"]),
            stats_a=row["stats_a"],
            stats_b=row["stats_b"],
            memory_a=row["memory_a"],
            memory_b=row["memory_b"],
            noise_floor=aa_noise_floor,
            bootstrap_seed=seed + idx,
            opcodes_a=row["opcodes_a"],
            opcodes_b=row["opcodes_b"],
        )
        for idx, row in enumerate(measured_rows)
    ]

    overall_winner, overall_speedup = _compute_overall_verdict(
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
        pts_b = [(c.size, c.stats_b.median_ns) for c in rows]
        iqrs_b = [c.stats_b.iqr_ns for c in rows]
        raw_b = [c.stats_b.raw_ns for c in rows]
        scaling_a.append(
            fit_complexity(
                pts_a,
                stratum=stratum,
                iqrs_ns=iqrs_a,
                raw_samples_ns=raw_a,
                bootstrap_seed=seed,
            )
        )
        scaling_b.append(
            fit_complexity(
                pts_b,
                stratum=stratum,
                iqrs_ns=iqrs_b,
                raw_samples_ns=raw_b,
                bootstrap_seed=seed,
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
        _append_opcode_scaling(opcode_scaling_a, op_pts_a, stratum=stratum)

        op_pts_b = [
            (c.size, c.opcodes_b.opcodes)
            for c in rows
            if c.opcodes_b is not None
            and c.opcodes_b.measured
            and c.opcodes_b.agreed
            and c.opcodes_b.opcodes is not None
        ]
        _append_opcode_scaling(opcode_scaling_b, op_pts_b, stratum=stratum)

    diagnostics_a = analyze_ast(sol_a.info.file_path)
    diagnostics_b = analyze_ast(sol_b.info.file_path)

    differential = DifferentialCheckResult(
        passed=True,
        cases_checked=cases_checked,
        used_custom_comparator=config.has_compare_outputs,
        used_validator=config.has_validate,
        mismatch=None,
    )

    cfg_summary = _build_config_summary(
        config=config,
        summary_file_path=summary_file_path,
        summary_config_ref=summary_config_ref,
        measured_sizes=measured_sizes,
        samples=samples,
        warmup=warmup,
        seed=seed,
        timeout=timeout,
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
        aa_noise_floor=aa_noise_floor,
        opcode_scaling_a=opcode_scaling_a,
        opcode_scaling_b=opcode_scaling_b,
        opcode_note=OPCODE_NOTE,
    )
    result.conclusions = _generate_compare_conclusions(
        result, dataset_note=dataset_note
    )
    return result
