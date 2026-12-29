from __future__ import annotations

import contextlib
import gc
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import pytest

from leetbench import _worker, runner
from leetbench.discovery import clear_loaded_module_cache, load_solution
from leetbench.models import (
    BenchmarkRuntimeError,
    BenchmarkTimeoutError,
    DifferentialMismatchError,
)
from leetbench.runner import (
    _ACTIVE_WORKER,
    _WorkerSession,
    compare_solutions,
    run_benchmark,
)


def _write_py(tmp_path: Path, name: str, code: str) -> Path:
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(code, encoding="utf-8")
    return path


def _count_open_fds() -> int:
    for fd_dir in ("/dev/fd", "/proc/self/fd"):
        if os.path.isdir(fd_dir):
            return len(os.listdir(fd_dir))
    pytest.skip("No /dev/fd or /proc/self/fd available")


def _pid_state(pid: int) -> str | None:
    res = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return None
    stat = res.stdout.strip()
    return stat or None


def _wait_pid_gone(pid: int, timeout_s: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        stat = _pid_state(pid)
        if stat is None:
            return True
        time.sleep(0.02)
    return _pid_state(pid) is None


# ---------------------------------------------------------------------------
# 1. User stdio/fd interaction inside persistent worker
# ---------------------------------------------------------------------------


def _make_cfg(tmp_path: Path, name: str, *, sizes: list[int], strata: list[str] | None = None) -> Path:
    st = strata if strata is not None else ["default"]
    return _write_py(
        tmp_path,
        name,
        f"""
SIZES = {sizes!r}
STRATA = {st!r}
def generate(n, rng, stratum):
    return (n,)
def validate(inputs, output):
    return True
""",
    )


def test_persistent_worker_stdio_fd_isolation_and_reuse(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, "cfg.py", sizes=[5])
    sol_noisy = _write_py(
        tmp_path,
        "sol_noisy.py",
        """
import os
import sys

class Solution:
    def solve(self, n: int) -> int:
        print("PRINT_NOISE", n)
        os.write(1, b"RAW_FD1_NOISE\\n")
        os.write(2, b"RAW_FD2_NOISE\\n")
        data = sys.stdin.read()
        assert data == ""
        try:
            input("prompt:")
        except EOFError:
            pass
        return os.getpid()
""",
    )
    sol_close0 = _write_py(
        tmp_path,
        "sol_close0.py",
        """
import os

class Solution:
    def solve(self, n: int) -> int:
        os.close(0)
        return n + 1
""",
    )

    with tempfile.TemporaryDirectory() as td, _WorkerSession() as session:
        wd = Path(td)
        base_req = {
            "mode": "validate_single",
            "config_path": str(cfg),
            "size": 5,
            "stratum": "default",
            "seed": 42,
            "cases_per_stratum": 1,
        }
        res1 = session.request(
            {**base_req, "solution_path": str(sol_noisy)},
            status_path=wd / "status_1.json",
            timeout=5.0,
            default_label="solution",
        )
        assert res1["ok"] is True
        pid1 = session._proc.pid if session._proc is not None else None
        assert pid1 is not None

        # Clean request reuses the exact same worker process.
        res2 = session.request(
            {**base_req, "solution_path": str(sol_noisy)},
            status_path=wd / "status_2.json",
            timeout=5.0,
            default_label="solution",
        )
        assert res2["ok"] is True
        assert session._proc is not None and session._proc.pid == pid1

        # os.close(0) marks worker dirty so subsequent stdin reads get a fresh fd 0.
        res3 = session.request(
            {**base_req, "solution_path": str(sol_close0)},
            status_path=wd / "status_3.json",
            timeout=5.0,
            default_label="solution",
        )
        assert res3["ok"] is True
        assert session._proc is None

        res4 = session.request(
            {**base_req, "solution_path": str(sol_noisy)},
            status_path=wd / "status_4.json",
            timeout=5.0,
            default_label="solution",
        )
        assert res4["ok"] is True
        assert session._proc is not None and session._proc.pid != pid1


# ---------------------------------------------------------------------------
# 2. Grandchild processes + crash -> instant EOF, no zombies, lazy respawn
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("detach_session", [False, True])
def test_grandchild_crash_instant_eof_no_zombies_and_respawn(
    tmp_path: Path, detach_session: bool
) -> None:
    cfg = _make_cfg(tmp_path, "cfg.py", sizes=[5])
    gc_pid_file = tmp_path / f"gc_{detach_session}.pid"
    worker_pid_file = tmp_path / f"worker_{detach_session}.pid"
    sol_crash = _write_py(
        tmp_path,
        "sol_crash.py",
        f"""
import os
import subprocess
import sys
from pathlib import Path

class Solution:
    def solve(self, n: int) -> int:
        Path({str(worker_pid_file)!r}).write_text(str(os.getpid()))
        p = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            start_new_session={detach_session!r},
        )
        Path({str(gc_pid_file)!r}).write_text(str(p.pid))
        os._exit(7)
""",
    )
    sol_ok = _write_py(
        tmp_path,
        "sol_ok.py",
        """
class Solution:
    def solve(self, n: int) -> int:
        return n
""",
    )

    gc_pid: int | None = None
    try:
        with tempfile.TemporaryDirectory() as td, _WorkerSession() as session:
            wd = Path(td)
            t0 = time.monotonic()
            with pytest.raises(BenchmarkRuntimeError, match=r"exit code 7|return code 7"):
                session.request(
                    {
                        "mode": "validate_single",
                        "solution_path": str(sol_crash),
                        "config_path": str(cfg),
                        "size": 5,
                        "stratum": "default",
                        "seed": 42,
                        "cases_per_stratum": 1,
                    },
                    status_path=wd / "status_1.json",
                    timeout=5.0,
                    default_label="solution",
                )
            elapsed = time.monotonic() - t0
            assert elapsed < 2.0

            worker_pid = int(worker_pid_file.read_text(encoding="utf-8").strip())
            gc_pid = int(gc_pid_file.read_text(encoding="utf-8").strip())
            # Worker must be reaped (not alive and not zombie).
            assert _wait_pid_gone(worker_pid)
            if not detach_session:
                # Same process group grandchild is killed by killpg.
                assert _wait_pid_gone(gc_pid)

            # Lazy respawn works cleanly on the next request.
            ok_res = session.request(
                {
                    "mode": "validate_single",
                    "solution_path": str(sol_ok),
                    "config_path": str(cfg),
                    "size": 5,
                    "stratum": "default",
                    "seed": 42,
                    "cases_per_stratum": 1,
                },
                status_path=wd / "status_2.json",
                timeout=5.0,
                default_label="solution",
            )
            assert ok_res["ok"] is True
            assert session._proc is not None and session._proc.pid != worker_pid
    finally:
        if gc_pid is not None and _pid_state(gc_pid) is not None:
            with contextlib.suppress(ProcessLookupError):
                os.kill(gc_pid, 9)


# ---------------------------------------------------------------------------
# 3. Nonfatal opcodes crash stderr isolation + profile respawn
# ---------------------------------------------------------------------------


def test_nonfatal_opcodes_crash_stderr_slice_and_profile_respawn(
    tmp_path: Path,
) -> None:
    cfg = _make_cfg(tmp_path, "cfg.py", sizes=[8])
    crash_pid_file = tmp_path / "crash_pid.txt"
    sol_old_stderr = _write_py(
        tmp_path,
        "sol_old_stderr.py",
        """
import os

class Solution:
    def solve(self, n: int) -> int:
        os.write(2, b"STALE_OLD_STDERR_MARKER\\n")
        return n
""",
    )
    sol_crash_stderr = _write_py(
        tmp_path,
        "sol_crash_stderr.py",
        f"""
import os
from pathlib import Path

class Solution:
    def solve(self, n: int) -> int:
        Path({str(crash_pid_file)!r}).write_text(str(os.getpid()))
        os.write(2, b"FRESH_CRASH_MARKER\\n")
        os._exit(7)
""",
    )

    with tempfile.TemporaryDirectory() as td, _WorkerSession() as session:
        wd = Path(td)
        token = _ACTIVE_WORKER.set(session)
        try:
            res1 = runner._invoke_worker(
                {
                    "mode": "validate_single",
                    "solution_path": str(sol_old_stderr),
                    "config_path": str(cfg),
                    "size": 8,
                    "stratum": "default",
                    "seed": 42,
                    "cases_per_stratum": 1,
                },
                work_dir=wd,
                seq_id=1,
                timeout=5.0,
                default_label="solution",
            )
            assert res1["ok"] is True
            assert session._proc is not None
            pid_before_crash = session._proc.pid
            assert session.last_spawn_s > 0.0

            op_stats, ran = runner._run_opcodes_nonfatal(
                solution_path=str(sol_crash_stderr),
                method="solve",
                config_path=str(cfg),
                config_ref=None,
                recursion_limit=None,
                size=8,
                stratum="default",
                seed=42,
                timeout=5.0,
                median_ns=1000.0,
                work_dir=wd,
                seq_id=2,
                solution_label="solution",
            )
            assert ran is True
            assert op_stats.measured is False
            assert int(crash_pid_file.read_text(encoding="utf-8").strip()) == pid_before_crash
            assert "FRESH_CRASH_MARKER" in op_stats.note
            assert "STALE_OLD_STDERR_MARKER" not in op_stats.note
            assert "\x00" not in op_stats.note

            prof = runner._run_profiling_nonfatal(
                solution_path=str(sol_old_stderr),
                method="solve",
                config_path=str(cfg),
                config_ref=None,
                recursion_limit=None,
                size=8,
                stratum="default",
                seed=42,
                timeout=5.0,
                work_dir=wd,
                seq_id=3,
                solution_label="solution",
            )
            assert prof.enabled is True
            assert prof.error is None
            assert session._proc is not None and session._proc.pid != pid_before_crash
        finally:
            _ACTIVE_WORKER.reset(token)


# ---------------------------------------------------------------------------
# 4. sys.exit(0) and sys.exit(1) raise BenchmarkRuntimeError
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("code", [0, 1])
def test_sys_exit_raises_benchmark_runtime_error(tmp_path: Path, code: int) -> None:
    cfg = _write_py(
        tmp_path,
        "cfg.py",
        """
SIZES = [5]
STRATA = ["default"]
def generate(n, rng, stratum):
    return (n,)
""",
    )
    sol = _write_py(
        tmp_path,
        f"sol_exit_{code}.py",
        f"""
import sys

class Solution:
    def solve(self, n: int) -> int:
        sys.exit({code})
""",
    )
    with pytest.raises(BenchmarkRuntimeError, match=f"return code {code}"):
        run_benchmark(sol, cfg, samples=2, warmup=0, profile=False)


# ---------------------------------------------------------------------------
# 5. Timeout attribution across consecutive requests with unique status_path
# ---------------------------------------------------------------------------


def test_timeout_attribution_across_consecutive_requests(tmp_path: Path) -> None:
    cfg_ok = _make_cfg(tmp_path, "cfg_ok.py", sizes=[4000], strata=["fast"])
    cfg_hang = _write_py(
        tmp_path,
        "cfg_hang.py",
        """
import time
SIZES = [12]
STRATA = ["gen_hang"]
def generate(n, rng, stratum):
    time.sleep(5.0)
    return (n,)
def validate(inputs, output):
    return True
""",
    )
    sol_b = _write_py(
        tmp_path,
        "sol_b.py",
        """
class Solution:
    def solve(self, n: int) -> int:
        return n
""",
    )

    with tempfile.TemporaryDirectory() as td, _WorkerSession() as session:
        wd = Path(td)
        res1 = session.request(
            {
                "mode": "validate_single",
                "solution_path": str(sol_b),
                "config_path": str(cfg_ok),
                "size": 4000,
                "stratum": "fast",
                "seed": 42,
                "cases_per_stratum": 1,
                "solution_label": "solution_b",
            },
            status_path=wd / "status_1.json",
            timeout=5.0,
            default_label="solution_b",
        )
        assert res1["ok"] is True

        with pytest.raises(BenchmarkTimeoutError) as exc_info:
            session.request(
                {
                    "mode": "validate_single",
                    "solution_path": str(sol_b),
                    "config_path": str(cfg_hang),
                    "size": 12,
                    "stratum": "gen_hang",
                    "seed": 42,
                    "cases_per_stratum": 1,
                    "solution_label": "solution_a",
                },
                status_path=wd / "status_2.json",
                timeout=0.35,
                default_label="solution_a",
            )
        assert exc_info.value.solution_label == "generate"
        assert exc_info.value.size == 12
        assert exc_info.value.stratum == "gen_hang"
        assert not (wd / "status_1.json").exists()
        assert not (wd / "status_2.json").exists()


# ---------------------------------------------------------------------------
# 6. Large request (>64 KiB) and large response (>128 KiB) without deadlock
# ---------------------------------------------------------------------------


def test_large_request_and_large_error_truncation_no_deadlock(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, "cfg.py", sizes=[5])
    sol_big_err = _write_py(
        tmp_path,
        "sol_big_err.py",
        """
class Solution:
    def solve(self, n: int) -> int:
        raise RuntimeError("X" * 200_000)
""",
    )
    with tempfile.TemporaryDirectory() as td, _WorkerSession() as session:
        wd = Path(td)
        with pytest.raises(BenchmarkRuntimeError) as exc_info:
            session.request(
                {
                    "mode": "validate_single",
                    "solution_path": str(sol_big_err),
                    "config_path": str(cfg),
                    "size": 5,
                    "stratum": "default",
                    "seed": 42,
                    "cases_per_stratum": 1,
                    "padding": "P" * 100_000,
                },
                status_path=wd / "status_big.json",
                timeout=5.0,
                default_label="solution",
            )
        tb = exc_info.value.traceback_text
        assert "... [truncated]" in tb
        assert len(tb.encode("utf-8")) <= 70_000


# ---------------------------------------------------------------------------
# 7. Isolation & dirty-worker recycling across all state vectors
# ---------------------------------------------------------------------------


def test_dirty_worker_recycling_and_module_cache_clearing(tmp_path: Path) -> None:
    cfg_clean = _write_py(
        tmp_path,
        "cfg_clean.py",
        """
COUNTER = 0
SIZES = [4]
STRATA = ["default"]
def generate(n, rng, stratum):
    global COUNTER
    COUNTER += 1
    assert COUNTER == 1, f"config global leaked: {COUNTER}"
    return (n,)
def validate(inputs, output):
    return True
""",
    )
    sol_global = _write_py(
        tmp_path,
        "sol_global.py",
        """
CALLS = 0
class Solution:
    def solve(self, n: int) -> int:
        global CALLS
        CALLS += 1
        assert CALLS == 1, f"solution global leaked: {CALLS}"
        return n
""",
    )
    helper_mod = _write_py(
        tmp_path,
        "my_unique_sibling_helper_lb.py",
        "VALUE = 1\n",
    )
    ext_mod = _write_py(
        tmp_path,
        "my_unique_ext_gen_lb.py",
        """
EXT_COUNTER = 0
def gen(n, rng):
    global EXT_COUNTER
    EXT_COUNTER += 1
    assert EXT_COUNTER == 1, f"ext module global leaked: {EXT_COUNTER}"
    return (n,)
""",
    )
    cfg_ext = _write_py(
        tmp_path,
        "cfg_ext.py",
        f"""
import hashlib
import importlib.util
import sys

_LOADED_FILE_MODULES = {{}}

def _load_callable_from_file(file_path, qualname):
    mod = _LOADED_FILE_MODULES.get(file_path)
    if mod is None:
        digest = hashlib.sha256(file_path.encode('utf-8')).hexdigest()[:16]
        mod_name = f'_leetbench_ext_{{digest}}'
        spec = importlib.util.spec_from_file_location(mod_name, file_path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        _LOADED_FILE_MODULES[file_path] = mod
    return getattr(mod, qualname)

SIZES = [4]
STRATA = ["default"]
generate = _load_callable_from_file({str(ext_mod)!r}, "gen")
def validate(inputs, output):
    return True
""",
    )
    sol_ok = _write_py(
        tmp_path,
        "sol_ok.py",
        """
class Solution:
    def solve(self, n: int) -> int:
        return n
""",
    )

    # First verify clear_loaded_module_cache clears _leetbench_ext_* too.
    sys.modules["_leetbench_ext_test_sentinel"] = type(sys)("sentinel")  # type: ignore[assignment]
    clear_loaded_module_cache()
    assert "_leetbench_ext_test_sentinel" not in sys.modules

    dirty_cases: list[tuple[str, str]] = [
        (
            "sibling_module",
            f"""
import sys
class Solution:
    def solve(self, n: int) -> int:
        sys.path.insert(0, {str(helper_mod.parent)!r})
        import my_unique_sibling_helper_lb
        return my_unique_sibling_helper_lb.VALUE
""",
        ),
        (
            "recursion_limit",
            """
import sys
class Solution:
    def solve(self, n: int) -> int:
        sys.setrecursionlimit(500)
        return n
""",
        ),
        (
            "gc_disable",
            """
import gc
class Solution:
    def solve(self, n: int) -> int:
        gc.disable()
        return n
""",
        ),
        (
            "gc_threshold",
            """
import gc
class Solution:
    def solve(self, n: int) -> int:
        gc.set_threshold(1234, 20, 20)
        return n
""",
        ),
        (
            "setprofile",
            """
import sys
class Solution:
    def solve(self, n: int) -> int:
        sys.setprofile(lambda f, e, a: None)
        return n
""",
        ),
        (
            "tracemalloc",
            """
import tracemalloc
class Solution:
    def solve(self, n: int) -> int:
        tracemalloc.start()
        return n
""",
        ),
        (
            "chdir",
            f"""
import os
class Solution:
    def solve(self, n: int) -> int:
        os.chdir({str(tmp_path)!r})
        return n
""",
        ),
        (
            "alarm",
            """
import signal
class Solution:
    def solve(self, n: int) -> int:
        if hasattr(signal, "alarm"):
            signal.alarm(1)
        return n
""",
        ),
        (
            "daemon_thread",
            """
import threading
import time
class Solution:
    def solve(self, n: int) -> int:
        t = threading.Thread(target=time.sleep, args=(5.0,), daemon=True)
        t.start()
        return n
""",
        ),
        (
            "close_fd1",
            """
import os
class Solution:
    def solve(self, n: int) -> int:
        os.close(1)
        return n
""",
        ),
        (
            "close_fd2",
            """
import os
class Solution:
    def solve(self, n: int) -> int:
        os.close(2)
        return n
""",
        ),
        (
            "dup2_fd2",
            f"""
import os
class Solution:
    def solve(self, n: int) -> int:
        fd = os.open({str(tmp_path / 'dup2_sink.txt')!r}, os.O_WRONLY | os.O_CREAT, 0o600)
        os.dup2(fd, 2)
        os.close(fd)
        return n
""",
        ),
        (
            "environ_mutation",
            """
import os
class Solution:
    def solve(self, n: int) -> int:
        os.environ["LEETBENCH_DIRTY_ENV"] = "1"
        return n
""",
        ),
        (
            "sys_path_mutation",
            """
import sys
class Solution:
    def solve(self, n: int) -> int:
        sys.path.append("/nonexistent_leetbench_dirty_path")
        return n
""",
        ),
        (
            "signal_handler",
            """
import signal
class Solution:
    def solve(self, n: int) -> int:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        return n
""",
        ),
        (
            "settrace",
            """
import sys
class Solution:
    def solve(self, n: int) -> int:
        sys.settrace(lambda f, e, a: None)
        return n
""",
        ),
        (
            "random_state",
            """
import random
class Solution:
    def solve(self, n: int) -> int:
        random.randint(1, 100)
        return n
""",
        ),
        (
            "atexit_register",
            """
import atexit
class Solution:
    def solve(self, n: int) -> int:
        atexit.register(lambda: None)
        return n
""",
        ),
    ]
    if hasattr(sys, "set_int_max_str_digits"):
        dirty_cases.append(
            (
                "int_max_str_digits",
                """
import sys
class Solution:
    def solve(self, n: int) -> int:
        sys.set_int_max_str_digits(5000)
        return n
""",
            )
        )
    if sys.version_info >= (3, 12) and hasattr(sys, "monitoring"):
        dirty_cases.append(
            (
                "sys_monitoring_leak",
                """
import sys
class Solution:
    def solve(self, n: int) -> int:
        for tool in range(6):
            if sys.monitoring.get_tool(tool) is None:
                sys.monitoring.use_tool_id(tool, "leaked-test-tool")
                break
        return n
""",
            )
        )

    with tempfile.TemporaryDirectory() as td, _WorkerSession() as session:
        wd = Path(td)
        # Clean reuse: module globals of solution, config, and _leetbench_ext_*
        # must all be evicted cleanly while keeping the SAME worker PID.
        req_clean = {
            "mode": "validate_single",
            "solution_path": str(sol_global),
            "config_path": str(cfg_clean),
            "size": 4,
            "stratum": "default",
            "seed": 42,
            "cases_per_stratum": 1,
        }
        assert session.request(req_clean, status_path=wd / "s1.json", timeout=5.0, default_label="solution")["ok"] is True
        clean_pid = session._proc.pid if session._proc is not None else None
        assert clean_pid is not None
        assert session.request(req_clean, status_path=wd / "s2.json", timeout=5.0, default_label="solution")["ok"] is True
        assert session._proc is not None and session._proc.pid == clean_pid

        req_ext = {
            "mode": "validate_single",
            "solution_path": str(sol_global),
            "config_path": str(cfg_ext),
            "size": 4,
            "stratum": "default",
            "seed": 42,
            "cases_per_stratum": 1,
        }
        assert session.request(req_ext, status_path=wd / "s3.json", timeout=5.0, default_label="solution")["ok"] is True
        assert session.request(req_ext, status_path=wd / "s4.json", timeout=5.0, default_label="solution")["ok"] is True
        assert session._proc is not None and session._proc.pid == clean_pid

        # Dirty state mutations must recycle the worker immediately (session._proc is None).
        for name, code in dirty_cases:
            sol_dirty = _write_py(tmp_path, f"sol_dirty_{name}.py", code)
            res = session.request(
                {
                    "mode": "validate_single",
                    "solution_path": str(sol_dirty),
                    "config_path": str(cfg_clean),
                    "size": 4,
                    "stratum": "default",
                    "seed": 42,
                    "cases_per_stratum": 1,
                },
                status_path=wd / f"dirty_{name}.json",
                timeout=5.0,
                default_label="solution",
            )
            assert res["ok"] is True, name
            assert session._proc is None, f"Worker was not recycled after {name}"
            # Next request spawns a clean worker and succeeds.
            res_after = session.request(
                {
                    "mode": "validate_single",
                    "solution_path": str(sol_ok),
                    "config_path": str(cfg_clean),
                    "size": 4,
                    "stratum": "default",
                    "seed": 42,
                    "cases_per_stratum": 1,
                },
                status_path=wd / f"after_{name}.json",
                timeout=5.0,
                default_label="solution",
            )
            assert res_after["ok"] is True, name
            assert session._proc is not None


# ---------------------------------------------------------------------------
# 8. Strict 5-kwarg monkeypatch of runner._invoke_worker spawns zero workers
# ---------------------------------------------------------------------------


def test_monkeypatch_invoke_worker_5_kwargs_spawns_zero_processes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _write_py(
        tmp_path,
        "cfg.py",
        """
SIZES = [10]
STRATA = ["default"]
def generate(n, rng, stratum):
    return (n,)
""",
    )
    sol = _write_py(
        tmp_path,
        "sol.py",
        """
class Solution:
    def solve(self, n: int) -> int:
        return n
""",
    )
    spawn_calls = 0
    orig_spawn = _WorkerSession._spawn

    def _counting_spawn(self: _WorkerSession) -> None:
        nonlocal spawn_calls
        spawn_calls += 1
        orig_spawn(self)

    def _fake_invoke(
        req: dict[str, Any],
        *,
        work_dir: Path,
        seq_id: int,
        timeout: float,
        default_label: str,
    ) -> dict[str, Any]:
        mode = req["mode"]
        if mode == "measure_single":
            return {
                "ok": True,
                "raw_ns": [1000.0] * 3,
                "inner_reps": 10,
                "current_bytes": 0,
                "peak_bytes": 0,
            }
        if mode == "opcodes_single":
            return {
                "ok": True,
                "agreed": True,
                "opcodes": 5,
                "run1_opcodes": 5,
                "run2_opcodes": 5,
            }
        raise AssertionError(f"Unexpected mode: {mode}")

    monkeypatch.setattr(_WorkerSession, "_spawn", _counting_spawn)
    monkeypatch.setattr(runner, "_invoke_worker", _fake_invoke)

    res = run_benchmark(sol, cfg, samples=3, warmup=1, profile=False)
    assert len(res.measurements) == 1
    assert spawn_calls == 0


# ---------------------------------------------------------------------------
# 9. Direct CLI, _dispatch, and --server invalid FD exit code 2
# ---------------------------------------------------------------------------


def test_direct_cli_dispatch_and_bad_server_fds(tmp_path: Path) -> None:
    cfg = _write_py(
        tmp_path,
        "cfg.py",
        """
SIZES = [4]
STRATA = ["default"]
def generate(n, rng, stratum):
    return (n,)
""",
    )
    sol = _write_py(
        tmp_path,
        "sol.py",
        """
class Solution:
    def solve(self, n: int) -> int:
        return n * 2
""",
    )
    req_data = {
        "mode": "validate_single",
        "solution_path": str(sol),
        "config_path": str(cfg),
        "size": 4,
        "stratum": "default",
        "seed": 42,
        "cases_per_stratum": 1,
    }
    req_path = tmp_path / "req.json"
    res_path = tmp_path / "res.json"
    status_path = tmp_path / "status.json"
    req_path.write_text(json.dumps(req_data), encoding="utf-8")

    env = os.environ.copy()
    src_root = str(Path(__file__).resolve().parent.parent / "src")
    env["PYTHONPATH"] = f"{src_root}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_root

    cli_proc = subprocess.run(
        [sys.executable, "-m", "leetbench._worker", str(req_path), str(res_path), str(status_path)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert cli_proc.returncode == 0
    assert json.loads(res_path.read_text(encoding="utf-8"))["ok"] is True

    direct = _worker._dispatch(req_data, status_path)
    assert direct["ok"] is True

    bad_server_cases = [
        ["--server", "99999", "99998"],
        ["--server", "abc", "def"],
        ["--server", "-1", "5"],
        ["--server", "5", "5"],
        ["--server", "only_one"],
    ]
    for bad_args in bad_server_cases:
        proc = subprocess.run(
            [sys.executable, "-m", "leetbench._worker", *bad_args],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert proc.returncode == 2, bad_args


# ---------------------------------------------------------------------------
# 10. Early exit on mismatch, timeout, and KeyboardInterrupt reaps cleanly
# ---------------------------------------------------------------------------


def test_early_exits_reap_worker_without_fd_leaks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_val = _write_py(
        tmp_path,
        "cfg_val.py",
        """
SIZES = [5]
STRATA = ["default"]
def generate(n, rng, stratum):
    return (n,)
def validate(inputs, output):
    return output == inputs[0]
""",
    )
    sol_bad = _write_py(
        tmp_path,
        "sol_bad.py",
        """
class Solution:
    def solve(self, n: int) -> int:
        return n + 1
""",
    )
    sol_hang = _write_py(
        tmp_path,
        "sol_hang.py",
        """
class Solution:
    def solve(self, n: int) -> int:
        while True:
            pass
""",
    )
    sol_ok = _write_py(
        tmp_path,
        "sol_ok.py",
        """
class Solution:
    def solve(self, n: int) -> int:
        return n
""",
    )

    gc.collect()
    fds_before = _count_open_fds()

    with pytest.raises(DifferentialMismatchError):
        run_benchmark(sol_bad, cfg_val, samples=2, warmup=0, profile=False)

    with pytest.raises(BenchmarkTimeoutError):
        run_benchmark(sol_hang, cfg_val, samples=2, warmup=0, timeout=0.3, profile=False)

    with pytest.raises(DifferentialMismatchError):
        compare_solutions(sol_ok, sol_bad, cfg_val, samples=2, warmup=0, profile=False)

    orig_select = runner.selectors.DefaultSelector.select
    raised = False

    def _interrupt_select(self: Any, timeout: float | None = None) -> Any:
        nonlocal raised
        if not raised:
            raised = True
            raise KeyboardInterrupt()
        return orig_select(self, timeout=timeout)

    monkeypatch.setattr(runner.selectors.DefaultSelector, "select", _interrupt_select)
    with _WorkerSession() as session, pytest.raises(KeyboardInterrupt):
        session.request(
            {
                "mode": "validate_single",
                "solution_path": str(sol_ok),
                "config_path": str(cfg_val),
                "size": 5,
                "stratum": "default",
                "seed": 42,
                "cases_per_stratum": 1,
            },
            status_path=tmp_path / "status_ki.json",
            timeout=5.0,
            default_label="solution",
        )
    monkeypatch.setattr(runner.selectors.DefaultSelector, "select", orig_select)

    gc.collect()
    fds_after = _count_open_fds()
    assert fds_after == fds_before


# ---------------------------------------------------------------------------
# 11. Smart calibration thresholds & edge cases
# ---------------------------------------------------------------------------


def test_smart_calibration_single_and_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sol_path = _write_py(
        tmp_path,
        "sol.py",
        """
class Solution:
    def solve(self, x: int) -> int:
        return x
""",
    )
    sol = load_solution(sol_path)
    status_path = tmp_path / "status.json"
    common = {"label": "solution", "size": 1, "stratum": "default", "status_path": status_path}

    def _make_fake_probe(
        seq_by_label: dict[str, list[float]], calls: list[tuple[str, Any]]
    ) -> Any:
        idx_map: dict[str, int] = {}

        def _fake_probe(
            _sol: Any,
            probe_args: tuple[Any, ...],
            *,
            label: str,
            size: int,
            stratum: str,
            status_path: Path,
        ) -> tuple[float, float]:
            calls.append((label, probe_args))
            idx = idx_map.get(label, 0)
            idx_map[label] = idx + 1
            vals = seq_by_label[label]
            call_ns = vals[idx % len(vals)]
            return 100.0, call_ns

        return _fake_probe

    # warmup=0 -> single round (3 calls)
    calls: list[tuple[str, Any]] = []
    monkeypatch.setattr(_worker, "_probe_once", _make_fake_probe({"solution": [100_000.0]}, calls))
    reps, est, _ = _worker._calibrate_reps_for_instances(sol, [(1,), (2,), (3,)], warmup=0, **common)
    assert len(calls) == 3
    assert est == pytest.approx(100_000.0)
    assert reps == 10

    # samples=1 (1 probe instance) with warmup=3 and fast calls -> 3 calls
    calls.clear()
    monkeypatch.setattr(_worker, "_probe_once", _make_fake_probe({"solution": [200_000.0]}, calls))
    _worker._calibrate_reps_for_instances(sol, [(1,)], warmup=3, **common)
    assert len(calls) == 3

    # samples=2 (2 probe instances) with warmup=3 and fast calls -> 6 calls
    calls.clear()
    monkeypatch.setattr(_worker, "_probe_once", _make_fake_probe({"solution": [200_000.0]}, calls))
    _worker._calibrate_reps_for_instances(sol, [(1,), (2,)], warmup=3, **common)
    assert len(calls) == 6

    # [0.01 ms, 2 ms, 2 ms]: median after round 0 is 2 ms < 4 ms -> runs all 9 calls
    calls.clear()
    monkeypatch.setattr(
        _worker,
        "_probe_once",
        _make_fake_probe({"solution": [10_000.0, 2_000_000.0, 2_000_000.0]}, calls),
    )
    reps, est, _ = _worker._calibrate_reps_for_instances(sol, [(1,), (2,), (3,)], warmup=3, **common)
    assert len(calls) == 9
    assert est == pytest.approx(2_000_000.0)
    assert reps == 1

    # Noisy [0.4 ms, 1.1 ms, 1.2 ms] must NOT early-exit at reps=1 (4 ms threshold).
    calls.clear()
    noisy_seq = [
        400_000.0,
        1_100_000.0,
        1_200_000.0,
        400_000.0,
        400_000.0,
        400_000.0,
        400_000.0,
        400_000.0,
        400_000.0,
    ]
    monkeypatch.setattr(_worker, "_probe_once", _make_fake_probe({"solution": noisy_seq}, calls))
    reps, est, _ = _worker._calibrate_reps_for_instances(sol, [(1,), (2,), (3,)], warmup=3, **common)
    assert len(calls) == 9
    assert est == pytest.approx(400_000.0)
    assert reps > 1

    # Slow [30 ms, 30 ms, 30 ms] with warmup=3 -> exits after 3 calls instead of 9.
    calls.clear()
    monkeypatch.setattr(
        _worker,
        "_probe_once",
        _make_fake_probe({"solution": [30_000_000.0]}, calls),
    )
    reps, est, _ = _worker._calibrate_reps_for_instances(sol, [(1,), (2,), (3,)], warmup=3, **common)
    assert len(calls) == 3
    assert est == pytest.approx(30_000_000.0)
    assert reps == 1

    # A/B pair near 1 ms: both solutions continue all 3 rounds (9 calls each).
    calls.clear()
    monkeypatch.setattr(
        _worker,
        "_probe_once",
        _make_fake_probe({"solution_a": [1_100_000.0], "solution_b": [900_000.0]}, calls),
    )
    reps_a, reps_b = _worker._calibrate_pair_reps(
        sol, sol, [(1,), (2,), (3,)], warmup=3, size=1, stratum="default", status_path=status_path
    )
    assert sum(1 for lbl, _ in calls if lbl == "solution_a") == 9
    assert sum(1 for lbl, _ in calls if lbl == "solution_b") == 9
    assert reps_a == reps_b == 1

    # A/B pair with one slow (30 ms) and one fast (0.5 ms): only fast runs rounds 1..2.
    calls.clear()
    monkeypatch.setattr(
        _worker,
        "_probe_once",
        _make_fake_probe({"solution_a": [30_000_000.0], "solution_b": [500_000.0]}, calls),
    )
    reps_a, reps_b = _worker._calibrate_pair_reps(
        sol, sol, [(1,), (2,), (3,)], warmup=3, size=1, stratum="default", status_path=status_path
    )
    assert sum(1 for lbl, _ in calls if lbl == "solution_a") == 3
    assert sum(1 for lbl, _ in calls if lbl == "solution_b") == 9
    assert reps_a == 1
    assert reps_b == 2

    # [0.01 ms, 5 ms, 5 ms]: round-0 median is 5 ms >= 4 ms -> early-exits at 3 calls, reps=1.
    calls.clear()
    monkeypatch.setattr(
        _worker,
        "_probe_once",
        _make_fake_probe({"solution": [10_000.0, 5_000_000.0, 5_000_000.0]}, calls),
    )
    reps, est, _ = _worker._calibrate_reps_for_instances(sol, [(1,), (2,), (3,)], warmup=3, **common)
    assert len(calls) == 3
    assert est == pytest.approx(5_000_000.0)
    assert reps == 1

    # A/B pair (0.5 ms, 30 ms): reversed order, only A runs rounds 1..2.
    calls.clear()
    monkeypatch.setattr(
        _worker,
        "_probe_once",
        _make_fake_probe({"solution_a": [500_000.0], "solution_b": [30_000_000.0]}, calls),
    )
    reps_a, reps_b = _worker._calibrate_pair_reps(
        sol, sol, [(1,), (2,), (3,)], warmup=3, size=1, stratum="default", status_path=status_path
    )
    assert sum(1 for lbl, _ in calls if lbl == "solution_a") == 9
    assert sum(1 for lbl, _ in calls if lbl == "solution_b") == 3
    assert reps_a == 2
    assert reps_b == 1

    # A/B pair both >= 4 ms: both exit after round 0 (3 calls each).
    calls.clear()
    monkeypatch.setattr(
        _worker,
        "_probe_once",
        _make_fake_probe({"solution_a": [10_000_000.0], "solution_b": [30_000_000.0]}, calls),
    )
    reps_a, reps_b = _worker._calibrate_pair_reps(
        sol, sol, [(1,), (2,), (3,)], warmup=3, size=1, stratum="default", status_path=status_path
    )
    assert sum(1 for lbl, _ in calls if lbl == "solution_a") == 3
    assert sum(1 for lbl, _ in calls if lbl == "solution_b") == 3
    assert reps_a == reps_b == 1

    # A/B pair (5 ms, 3 ms): A exits after 3 calls, B runs 9 calls, shared_reps == 1.
    calls.clear()
    monkeypatch.setattr(
        _worker,
        "_probe_once",
        _make_fake_probe({"solution_a": [5_000_000.0], "solution_b": [3_000_000.0]}, calls),
    )
    reps_a, reps_b = _worker._calibrate_pair_reps(
        sol, sol, [(1,), (2,), (3,)], warmup=3, size=1, stratum="default", status_path=status_path
    )
    assert sum(1 for lbl, _ in calls if lbl == "solution_a") == 3
    assert sum(1 for lbl, _ in calls if lbl == "solution_b") == 9
    assert reps_a == reps_b == 1


# ---------------------------------------------------------------------------
# 12. JSONL robustness: \r / \u2028 and non-finite NaN/Infinity handling
# ---------------------------------------------------------------------------


def test_jsonl_line_separator_and_non_finite_handling(tmp_path: Path) -> None:
    cfg_val = _make_cfg(tmp_path, "cfg_val.py", sizes=[5])
    sol_sep = _write_py(
        tmp_path,
        "sol_sep.py",
        """
class Solution:
    def solve(self, n: int) -> int:
        raise RuntimeError("line1\\rline2\\u2028line3\\u2029end")
""",
    )
    sol_ok = _write_py(
        tmp_path,
        "sol_ok.py",
        """
class Solution:
    def solve(self, n: int) -> int:
        return n
""",
    )
    with tempfile.TemporaryDirectory() as td, _WorkerSession() as session:
        wd = Path(td)
        with pytest.raises(BenchmarkRuntimeError) as exc_info:
            session.request(
                {
                    "mode": "validate_single",
                    "solution_path": str(sol_sep),
                    "config_path": str(cfg_val),
                    "size": 5,
                    "stratum": "default",
                    "seed": 42,
                    "cases_per_stratum": 1,
                },
                status_path=wd / "sep_1.json",
                timeout=5.0,
                default_label="solution",
            )
        assert (
            "line1\\rline2" in exc_info.value.traceback_text
            or "line1\rline2\u2028line3\u2029end" in exc_info.value.traceback_text
        )
        assert session._proc is not None
        pid_after_sep = session._proc.pid
        ok_after = session.request(
            {
                "mode": "validate_single",
                "solution_path": str(sol_ok),
                "config_path": str(cfg_val),
                "size": 5,
                "stratum": "default",
                "seed": 42,
                "cases_per_stratum": 1,
            },
            status_path=wd / "sep_2.json",
            timeout=5.0,
            default_label="solution",
        )
        assert ok_after["ok"] is True
        assert session._proc is not None and session._proc.pid == pid_after_sep

    # Non-finite floats in worker payload are converted to valid JSONL error response.
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        raw = _worker._encode_jsonl_envelope(
            {
                "ok": True,
                "payload": {
                    "ok": True,
                    "raw_ns": [bad_val],
                    "solution_label": "solution_a",
                    "size": 10,
                    "stratum": "random",
                },
                "dirty": False,
            }
        )
        assert raw.endswith(b"\n")
        decoded = json.loads(raw.decode("ascii"))
        assert decoded["ok"] is True
        assert decoded["payload"]["ok"] is False
        assert decoded["payload"]["error_type"] == "BenchmarkRuntimeError"
        assert decoded["payload"]["solution_label"] == "solution_a"
        assert decoded["payload"]["size"] == 10
        assert decoded["payload"]["stratum"] == "random"


# ---------------------------------------------------------------------------
# 13. End-to-end single-worker reuse, KI via run_benchmark, desync & >4 MiB cap
# ---------------------------------------------------------------------------


def test_e2e_single_worker_reuse_two_sum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sol = _write_py(
        tmp_path,
        "two_sum.py",
        """
class Solution:
    def twoSum(self, nums: list[int], target: int) -> list[int]:
        seen = {}
        for i, x in enumerate(nums):
            if target - x in seen:
                return [seen[target - x], i]
            seen[x] = i
        return []
""",
    )
    popen_count = 0
    orig_popen = subprocess.Popen

    def _counting_popen(*args: Any, **kwargs: Any) -> Any:
        nonlocal popen_count
        popen_count += 1
        return orig_popen(*args, **kwargs)

    monkeypatch.setattr(runner.subprocess, "Popen", _counting_popen)
    res = run_benchmark(
        sol,
        "preset:two-sum",
        sizes=[10, 40],
        strata=["random", "sorted"],
        samples=3,
        warmup=1,
        profile=True,
    )
    assert res.validation_passed is True
    assert res.profile.enabled is True and res.profile.error is None
    assert popen_count == 1


def test_keyboard_interrupt_via_run_benchmark_resets_contextvar_and_reaps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path, "cfg.py", sizes=[5])
    sol = _write_py(
        tmp_path,
        "sol.py",
        """
class Solution:
    def solve(self, n: int) -> int:
        return n
""",
    )
    orig_invoke = runner._invoke_worker
    worker_pid: int | None = None
    call_count = 0

    def _ki_on_second(
        req: dict[str, Any],
        *,
        work_dir: Path,
        seq_id: int,
        timeout: float,
        default_label: str,
    ) -> dict[str, Any]:
        nonlocal call_count, worker_pid
        call_count += 1
        if call_count == 1:
            res = orig_invoke(
                req,
                work_dir=work_dir,
                seq_id=seq_id,
                timeout=timeout,
                default_label=default_label,
            )
            session = _ACTIVE_WORKER.get()
            assert session is not None and session._proc is not None
            worker_pid = session._proc.pid
            return res
        raise KeyboardInterrupt()

    monkeypatch.setattr(runner, "_invoke_worker", _ki_on_second)
    with pytest.raises(KeyboardInterrupt):
        run_benchmark(sol, cfg, samples=2, warmup=0, profile=False)
    assert _ACTIVE_WORKER.get() is None
    assert worker_pid is not None
    assert _wait_pid_gone(worker_pid)


def test_oversized_response_and_desync_buffer_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path, "cfg.py", sizes=[5])
    sol = _write_py(
        tmp_path,
        "sol.py",
        """
class Solution:
    def solve(self, n: int) -> int:
        return n
""",
    )

    # 1. Non-empty _resp_buf triggers safe teardown and respawn before sending.
    with tempfile.TemporaryDirectory() as td, _WorkerSession() as session:
        wd = Path(td)
        base_req = {
            "mode": "validate_single",
            "solution_path": str(sol),
            "config_path": str(cfg),
            "size": 5,
            "stratum": "default",
            "seed": 42,
            "cases_per_stratum": 1,
        }
        assert session.request(base_req, status_path=wd / "d1.json", timeout=5.0, default_label="solution")["ok"] is True
        assert session._proc is not None
        pid1 = session._proc.pid
        assert session.last_spawn_s > 0.0

        # Reuse keeps last_spawn_s == 0.0.
        assert session.request(base_req, status_path=wd / "d2.json", timeout=5.0, default_label="solution")["ok"] is True
        assert session.last_spawn_s == 0.0
        assert session._proc is not None and session._proc.pid == pid1

        # Inject stale buffered bytes to simulate protocol desync.
        session._resp_buf.extend(b"STALE_DESYNC_BYTES")
        assert session.request(base_req, status_path=wd / "d3.json", timeout=5.0, default_label="solution")["ok"] is True
        assert session._proc is not None and session._proc.pid != pid1
        assert _wait_pid_gone(pid1)

    # 2. Oversized response (> 4 MiB) tears down worker and raises BenchmarkRuntimeError.
    orig_popen = subprocess.Popen
    stub_code = (
        "import os, sys\n"
        "req_fd, resp_fd = int(sys.argv[4]), int(sys.argv[5])\n"
        "r = os.fdopen(req_fd, 'rb', buffering=0)\n"
        "w = os.fdopen(resp_fd, 'wb', buffering=0)\n"
        "w.write(b'{\"ready\":true}\\n')\n"
        "w.flush()\n"
        "r.readline()\n"
        "chunk = b'A' * 65536\n"
        "for _ in range(70):\n"
        "    w.write(chunk)\n"
        "w.write(b'\\n')\n"
        "w.flush()\n"
    )
    stub_pid: int | None = None

    def _stub_popen(cmd: list[str], *args: Any, **kwargs: Any) -> Any:
        nonlocal stub_pid
        proc = orig_popen([sys.executable, "-c", stub_code, *cmd[1:]], *args, **kwargs)
        stub_pid = proc.pid
        return proc

    monkeypatch.setattr(runner.subprocess, "Popen", _stub_popen)
    with tempfile.TemporaryDirectory() as td, _WorkerSession() as session:
        wd = Path(td)
        with pytest.raises(BenchmarkRuntimeError, match="exceeded"):
            session.request(
                {"mode": "validate_single", "size": 5, "stratum": "default"},
                status_path=wd / "big.json",
                timeout=5.0,
                default_label="solution",
            )
        assert session._proc is None
    assert stub_pid is not None
    assert _wait_pid_gone(stub_pid)


def test_stderr_head_tail_truncation_and_mismatch_truncation(tmp_path: Path) -> None:
    with tempfile.TemporaryFile() as tf:
        head_marker = b"HEAD_START_"
        tail_marker = b"_TAIL_FATAL_TRACEBACK"
        tf.write(head_marker + b"M" * 40_000 + tail_marker)
        tf.flush()
        sliced = runner._read_stderr_slice(tf, 0)
        assert sliced.startswith("HEAD_START_")
        assert sliced.endswith("_TAIL_FATAL_TRACEBACK")
        assert "... [truncated stderr] ..." in sliced

    truncated = _worker._truncate_mismatch(
        {
            "size": 10,
            "reason": "R" * 100_000,
            "expected_repr": "E" * 100_000,
            "actual_repr": "A" * 100_000,
            "inputs_repr": "I" * 100_000,
            "output_a_repr": "X" * 100_000,
            "output_b_repr": "Y" * 100_000,
        }
    )
    assert truncated["size"] == 10
    for key in ("reason", "expected_repr", "actual_repr", "inputs_repr", "output_a_repr", "output_b_repr"):
        assert "... [truncated]" in truncated[key]
        assert len(truncated[key].encode("utf-8")) <= 70_000
