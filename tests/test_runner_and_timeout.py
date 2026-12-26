from __future__ import annotations

import gc
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from leetbench import _worker
from leetbench.analysis import OPCODE_NOTE
from leetbench.discovery import DEFAULT_ADAPTIVE_SIZES, load_solution
from leetbench.models import (
    BenchmarkRuntimeError,
    BenchmarkTimeoutError,
    ConfigValidationError,
    DifferentialMismatchError,
    MemoryStats,
    TimingStats,
)
from leetbench.runner import (
    _build_comparison_entry,
    _compute_overall_verdict,
    compare_solutions,
    run_benchmark,
)


def _write_py(tmp_path: Path, name: str, code: str) -> Path:
    path = tmp_path / name
    path.write_text(code, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# TimingStats invariants, stdout capture, memory, mutation & stateful isolation
# ---------------------------------------------------------------------------


def test_run_benchmark_timing_stats_memory_and_stdout_capture(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sol_no_alloc = _write_py(
        tmp_path,
        "sol_small_mem.py",
        """
class Solution:
    def sumFirst(self, nums: list[int]) -> int:
        print("NOISY_USER_STDOUT")
        total = 0
        for x in nums:
            total += x
        return total
""",
    )
    sol_heavy_alloc = _write_py(
        tmp_path,
        "sol_big_mem.py",
        """
class Solution:
    def sumFirst(self, nums: list[int]) -> int:
        buf = [x for x in nums] + [0 for _ in nums]
        return sum(buf)
""",
    )
    cfg_path = _write_py(
        tmp_path,
        "cfg.py",
        """
from leetbench.generators import gen_list
SIZES = [50, 200, 800, 3200]
STRATA = ["random"]

def generate(n, rng, stratum):
    return (gen_list(n, rng, stratum),)

def validate(inputs, output):
    (nums,) = inputs
    return output == sum(nums)
""",
    )

    res_small = run_benchmark(
        sol_no_alloc,
        cfg_path,
        samples=6,
        warmup=2,
        seed=42,
        timeout=5.0,
        profile=False,
    )
    captured = capsys.readouterr()
    assert "NOISY_USER_STDOUT" not in captured.out
    assert "NOISY_USER_STDOUT" not in captured.err

    assert res_small.validation_passed is True
    assert res_small.cases_validated == 4 * 3
    assert len(res_small.measurements) == 4
    assert res_small.profile.enabled is False

    for m in res_small.measurements:
        t = m.timing
        assert t.samples == 6
        assert len(t.raw_ns) == 6
        assert t.min_ns <= t.q25_ns <= t.median_ns <= t.q75_ns <= t.max_ns
        assert math.isclose(t.iqr_ns, t.q75_ns - t.q25_ns, rel_tol=1e-9, abs_tol=1e-9)
        assert t.q25_ns <= t.p95_ns <= t.max_ns
        assert m.memory.measured is True
        assert m.memory.peak_bytes >= m.memory.current_bytes >= 0
        assert "tracemalloc" in m.memory.note.lower()
        assert "rss" in m.memory.note.lower()

    res_heavy = run_benchmark(
        sol_heavy_alloc,
        cfg_path,
        samples=4,
        warmup=1,
        seed=42,
        timeout=5.0,
        profile=False,
    )
    # At largest size (3200), allocation-heavy solution should show higher peak traced bytes
    assert (
        res_heavy.measurements[-1].memory.peak_bytes
        > res_small.measurements[-1].memory.peak_bytes
    )


def test_mutating_algorithms_and_stateful_solution_isolation(tmp_path: Path) -> None:
    """In-place list/linked-list/matrix mutators and stateful Solution get fresh inputs & instances."""
    # 1. In-place list sorter returning None + stateful counter check
    mut_list_sol = _write_py(
        tmp_path,
        "mut_list.py",
        """
class Solution:
    def __init__(self):
        self.calls = 0

    def sortInPlace(self, nums: list[int]) -> None:
        self.calls += 1
        assert self.calls == 1, "Solution instance leaked across samples!"
        # If nums were already sorted from a previous sample, assert would not catch it,
        # so we check reverse-sorted input stays unsorted at entry in reverse_sorted stratum.
        if len(nums) >= 2:
            assert nums[0] > nums[-1], "Input was mutated by a previous sample/warmup!"
        nums.sort()
""",
    )
    mut_list_cfg = _write_py(
        tmp_path,
        "mut_list_cfg.py",
        """
SIZES = [20, 40]
STRATA = ["reverse_sorted"]

def generate(n, rng, stratum):
    return (list(range(n, 0, -1)),)

def validate(inputs, output):
    (final_nums,) = inputs
    return output is None and final_nums == sorted(final_nums)
""",
    )
    res_list = run_benchmark(
        mut_list_sol,
        mut_list_cfg,
        samples=4,
        warmup=2,
        profile=False,
    )
    assert res_list.validation_passed is True
    assert all(m.timing.inner_reps > 1 for m in res_list.measurements)

    # 2. In-place linked list mutator + matrix mutator
    mut_ll_sol = _write_py(
        tmp_path,
        "mut_ll.py",
        """
class Solution:
    def bumpNodes(self, head: Optional[ListNode], grid: List[List[int]]) -> List[int]:
        if head is not None:
            assert head.val == 1, "Linked list mutated across calls!"
        assert grid[0][0] == 10, "Matrix mutated across calls!"
        curr = head
        out = []
        while curr is not None:
            curr.val += 100
            out.append(curr.val)
            curr = curr.next
        grid[0][0] = -1
        return out
""",
    )
    mut_ll_cfg = _write_py(
        tmp_path,
        "mut_ll_cfg.py",
        """
from leetbench.structures import list_to_linked_list

SIZES = [5]
STRATA = ["default"]

def generate(n, rng):
    return (list_to_linked_list([1, 2, 3]), [[10, 20]])

def validate(orig_inputs, output, final_inputs):
    orig_head, orig_grid = orig_inputs
    final_head, final_grid = final_inputs
    return (
        orig_head.val == 1
        and orig_grid[0][0] == 10
        and final_head.val == 101
        and final_grid[0][0] == -1
        and output == [101, 102, 103]
    )
""",
    )
    res_ll = run_benchmark(mut_ll_sol, mut_ll_cfg, samples=4, warmup=2, profile=False)
    assert res_ll.validation_passed is True


# ---------------------------------------------------------------------------
# Validation failure & runtime exceptions
# ---------------------------------------------------------------------------


def test_run_benchmark_validation_failure_and_runtime_error(tmp_path: Path) -> None:
    cfg = _write_py(
        tmp_path,
        "cfg.py",
        """
SIZES = [10, 20]
def generate(n, rng):
    return (list(range(n)),)
def validate(inputs, output):
    return output == len(inputs[0])
""",
    )
    wrong_sol = _write_py(
        tmp_path,
        "wrong.py",
        """
class Solution:
    def solve(self, nums):
        return len(nums) + 1
""",
    )
    with pytest.raises(DifferentialMismatchError):
        run_benchmark(wrong_sol, cfg, samples=2, warmup=0, profile=False)

    crash_sol = _write_py(
        tmp_path,
        "crash.py",
        """
class Solution:
    def solve(self, nums):
        raise ZeroDivisionError("boom inside user solution")
""",
    )
    with pytest.raises(BenchmarkRuntimeError) as exc_info:
        run_benchmark(crash_sol, cfg, samples=2, warmup=0, profile=False)
    assert "ZeroDivisionError" in exc_info.value.traceback_text


# ---------------------------------------------------------------------------
# Differential comparison & statistical inconclusive handling
# ---------------------------------------------------------------------------


def test_compare_solutions_equivalent_and_differing_outputs(tmp_path: Path) -> None:
    sol_a = _write_py(
        tmp_path,
        "sol_a.py",
        """
class Solution:
    def total(self, nums: list[int]) -> int:
        s = 0
        for x in nums:
            s += x
        return s
""",
    )
    sol_b = _write_py(
        tmp_path,
        "sol_b.py",
        """
class Solution:
    def total(self, nums: list[int]) -> int:
        return sum(nums)
""",
    )
    sol_bad = _write_py(
        tmp_path,
        "sol_bad.py",
        """
class Solution:
    def total(self, nums: list[int]) -> int:
        return sum(nums) + 1
""",
    )
    cfg = _write_py(
        tmp_path,
        "cfg.py",
        """
from leetbench.generators import gen_list
SIZES = [10, 20]
STRATA = ["random"]
def generate(n, rng, stratum):
    return (gen_list(n, rng, stratum),)
""",
    )

    cmp_ok = compare_solutions(
        sol_a, sol_b, cfg, samples=5, warmup=1, timeout=5.0, profile=False
    )
    assert cmp_ok.differential.passed is True
    assert cmp_ok.differential.cases_checked == 2 * 3
    assert len(cmp_ok.comparisons) == 2

    with pytest.raises(DifferentialMismatchError):
        compare_solutions(
            sol_a, sol_bad, cfg, samples=3, warmup=0, timeout=5.0, profile=False
        )


def test_compare_in_place_none_returning_mismatch(tmp_path: Path) -> None:
    sol_a = _write_py(
        tmp_path,
        "inplace_a.py",
        """
class Solution:
    def mutate(self, nums: list[int]) -> None:
        nums.sort()
""",
    )
    sol_b = _write_py(
        tmp_path,
        "inplace_b.py",
        """
class Solution:
    def mutate(self, nums: list[int]) -> None:
        nums.sort(reverse=True)
""",
    )
    cfg = _write_py(
        tmp_path,
        "cfg.py",
        """
SIZES = [10]
def generate(n, rng):
    return ([rng.randint(0, 100) for _ in range(n)],)
""",
    )
    with pytest.raises(DifferentialMismatchError, match="Mutated in-place"):
        compare_solutions(sol_a, sol_b, cfg, samples=2, warmup=0, profile=False)


def test_compare_multiple_valid_outputs_validate_only_and_with_comparator(
    tmp_path: Path,
) -> None:
    sol_first = _write_py(
        tmp_path,
        "first_idx.py",
        """
class Solution:
    def findDuplicate(self, nums: list[int]) -> int:
        return 0
""",
    )
    sol_last = _write_py(
        tmp_path,
        "last_idx.py",
        """
class Solution:
    def findDuplicate(self, nums: list[int]) -> int:
        return len(nums) - 1
""",
    )

    # Case 1: validate only (no compare_outputs) -> A and B return different valid outputs
    cfg_val_only = _write_py(
        tmp_path,
        "cfg_val_only.py",
        """
SIZES = [5, 10]
def generate(n, rng):
    return ([7] * n,)
def validate(inputs, output):
    (nums,) = inputs
    return 0 <= output < len(nums) and nums[output] == 7
""",
    )
    res1 = compare_solutions(
        sol_first, sol_last, cfg_val_only, samples=3, warmup=1, profile=False
    )
    assert res1.differential.passed is True
    assert res1.differential.used_validator is True
    assert res1.differential.used_custom_comparator is False

    # Case 2: validate + 5-arg compare_outputs
    cfg_both = _write_py(
        tmp_path,
        "cfg_both.py",
        """
SIZES = [5, 10]
def generate(n, rng):
    return ([7] * n,)
def validate(inputs, output):
    (nums,) = inputs
    return 0 <= output < len(nums) and nums[output] == 7
def compare_outputs(orig_inputs, out_a, final_a, out_b, final_b):
    (nums,) = orig_inputs
    return nums[out_a] == nums[out_b]
""",
    )
    res2 = compare_solutions(
        sol_first, sol_last, cfg_both, samples=3, warmup=1, profile=False
    )
    assert res2.differential.passed is True
    assert res2.differential.used_validator is True
    assert res2.differential.used_custom_comparator is True


def test_compare_identical_trivial_solutions_marked_inconclusive(tmp_path: Path) -> None:
    sol_a = _write_py(
        tmp_path,
        "id_a.py",
        """
class Solution:
    def identity(self, x: int) -> int:
        return x
""",
    )
    sol_b = _write_py(
        tmp_path,
        "id_b.py",
        """
class Solution:
    def identity(self, x: int) -> int:
        return x
""",
    )
    cfg = _write_py(
        tmp_path,
        "cfg_id.py",
        """
SIZES = [10, 20]
def generate(n, rng):
    return (n,)
""",
    )
    res = compare_solutions(sol_a, sol_b, cfg, samples=8, warmup=2, profile=False)
    assert res.overall_winner == "inconclusive"
    assert res.overall_speedup is None
    assert all(not c.statistically_meaningful for c in res.comparisons)


def test_regression_byte_identical_aa_comparison_inconclusive_and_floor(
    tmp_path: Path,
) -> None:
    code = """
class Solution:
    def sumSquares(self, nums: list[int]) -> int:
        total = 0
        for x in nums:
            total += x * x
        return total
"""
    sol_a = _write_py(tmp_path, "aa_a.py", code)
    sol_b = _write_py(tmp_path, "aa_b.py", code)
    cfg = _write_py(
        tmp_path,
        "cfg_aa.py",
        """
from leetbench.generators import gen_list
SIZES = [100, 400]
STRATA = ["random"]
def generate(n, rng, stratum):
    return (gen_list(n, rng, stratum),)
""",
    )
    res = compare_solutions(sol_a, sol_b, cfg, samples=8, warmup=2, profile=False)
    assert res.overall_winner == "inconclusive"
    assert res.overall_speedup is None
    assert res.aa_noise_floor is not None
    assert res.aa_noise_floor >= 0.05


def test_regression_union_of_sides_overall_winner_stays_inconclusive() -> None:
    mem = MemoryStats(measured=True, current_bytes=0, peak_bytes=0, note="tracemalloc")

    def _stats(vals: list[float]) -> TimingStats:
        s = sorted(vals)
        mid = s[len(s) // 2]
        return TimingStats(
            samples=len(vals),
            median_ns=mid,
            iqr_ns=s[-1] - s[0],
            q25_ns=s[1],
            q75_ns=s[-2],
            min_ns=s[0],
            max_ns=s[-1],
            p95_ns=s[-1],
            raw_ns=list(vals),
            inner_reps=10,
        )

    noisy_a_win = _build_comparison_entry(
        size=100,
        stratum="random",
        stats_a=_stats([1000.0] * 10),
        stats_b=_stats([1500.0] * 10),
        memory_a=mem,
        memory_b=mem,
        noise_floor=0.05,
        bootstrap_seed=42,
    )
    assert noisy_a_win.statistically_meaningful is True
    assert noisy_a_win.faster == "A"

    tied_cell = _build_comparison_entry(
        size=400,
        stratum="random",
        stats_a=_stats([1000.0, 1020.0, 990.0, 1010.0, 1005.0, 995.0, 1015.0, 1002.0]),
        stats_b=_stats([1005.0, 995.0, 1010.0, 1000.0, 998.0, 1012.0, 992.0, 1004.0]),
        memory_a=mem,
        memory_b=mem,
        noise_floor=0.05,
        bootstrap_seed=43,
    )
    assert tied_cell.statistically_meaningful is False
    assert tied_cell.faster == "inconclusive"

    # 1 noisy "A" win + 3 inconclusive cells (3/4 inconclusive) -> overall "inconclusive"
    winner_4, speedup_4 = _compute_overall_verdict([noisy_a_win] + [tied_cell] * 3, 0.05)
    assert winner_4 == "inconclusive"
    assert speedup_4 is None

    # 1 noisy "A" win + 7 inconclusive cells (7/8 inconclusive) -> overall "inconclusive"
    winner_8, speedup_8 = _compute_overall_verdict([noisy_a_win] + [tied_cell] * 7, 0.05)
    assert winner_8 == "inconclusive"
    assert speedup_8 is None


def test_regression_batched_gc_disabled_during_timing_and_restored_on_exception(
    tmp_path: Path,
) -> None:
    gc_probe_sol = _write_py(
        tmp_path,
        "gc_probe.py",
        """
import gc

class Solution:
    def probe(self, x: int) -> int:
        assert gc.isenabled() is False, "GC must be disabled inside timed batch"
        return x + 1
""",
    )
    boom_sol = _write_py(
        tmp_path,
        "gc_boom.py",
        """
import gc

class Solution:
    def probe(self, x: int) -> int:
        assert gc.isenabled() is False
        raise RuntimeError("boom during timed batch")
""",
    )
    status_path = tmp_path / "status.json"
    was_enabled = gc.isenabled()
    gc.enable()
    try:
        sol_ok = load_solution(gc_probe_sol)
        avg_ns = _worker._time_batched_sample(
            sol_ok,
            (42,),
            8,
            label="solution",
            size=1,
            stratum="default",
            status_path=status_path,
        )
        assert avg_ns > 0.0
        assert gc.isenabled() is True

        sol_err = load_solution(boom_sol)
        with pytest.raises(_worker._WorkerRuntimeError, match="boom during timed batch"):
            _worker._time_batched_sample(
                sol_err,
                (42,),
                4,
                label="solution",
                size=1,
                stratum="default",
                status_path=status_path,
            )
        assert gc.isenabled() is True
    finally:
        if was_enabled:
            gc.enable()
        else:
            gc.disable()


def test_regression_opcode_determinism_c_builtin_caveat_and_wall_clock_precedence(
    tmp_path: Path,
) -> None:
    builtin_sol = _write_py(
        tmp_path,
        "builtin_sum.py",
        """
class Solution:
    def total(self, nums: list[int]) -> int:
        return sum(nums)
""",
    )
    loop_sol = _write_py(
        tmp_path,
        "py_loop_sum.py",
        """
class Solution:
    def total(self, nums: list[int]) -> int:
        s = 0
        for x in nums:
            s += x
        return s
""",
    )
    cfg = _write_py(
        tmp_path,
        "cfg_opcodes.py",
        """
from leetbench.generators import gen_list
SIZES = [1000, 10000, 100000, 400000]
STRATA = ["random"]
def generate(n, rng, stratum):
    return (gen_list(n, rng, stratum),)
""",
    )
    status_path = tmp_path / "status.json"
    op_10 = _worker._run_opcodes_single(
        {
            "solution_path": str(builtin_sol),
            "config_path": str(cfg),
            "size": 10,
            "stratum": "random",
            "seed": 42,
        },
        status_path,
    )
    op_1000 = _worker._run_opcodes_single(
        {
            "solution_path": str(builtin_sol),
            "config_path": str(cfg),
            "size": 1000,
            "stratum": "random",
            "seed": 42,
        },
        status_path,
    )
    assert op_10["agreed"] is True
    assert op_1000["agreed"] is True
    assert op_10["run1_opcodes"] == op_10["run2_opcodes"]
    # sum(nums) executes the same tiny constant number of Python opcodes in solution frame
    assert op_10["opcodes"] == op_1000["opcodes"]
    assert op_10["opcodes"] < 20

    loop_10 = _worker._run_opcodes_single(
        {
            "solution_path": str(loop_sol),
            "config_path": str(cfg),
            "size": 10,
            "stratum": "random",
            "seed": 42,
        },
        status_path,
    )
    loop_1000 = _worker._run_opcodes_single(
        {
            "solution_path": str(loop_sol),
            "config_path": str(cfg),
            "size": 1000,
            "stratum": "random",
            "seed": 42,
        },
        status_path,
    )
    assert loop_10["agreed"] is True and loop_1000["agreed"] is True
    assert loop_1000["opcodes"] > loop_10["opcodes"] + 1000

    # End-to-end: sum(nums) has O(1) Python opcodes over [1000..400000] while wall-clock scales O(N);
    # opcode scaling must NOT override wall-clock scaling.
    res = run_benchmark(builtin_sol, cfg, samples=6, warmup=2, profile=False)
    assert res.opcode_note == OPCODE_NOTE
    assert len(res.opcode_scaling) == 1
    assert res.opcode_scaling[0].classification == "O(1)"
    assert res.opcode_scaling[0].disclaimer == OPCODE_NOTE
    assert res.scaling[0].classification != "O(1)"


def test_regression_adaptive_ladder_budget_stops_cleanly_while_explicit_sizes_runs_all(
    tmp_path: Path,
) -> None:
    cubic_sol = _write_py(
        tmp_path,
        "cubic.py",
        """
class Solution:
    def work(self, n: int) -> int:
        total = 0
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    total += (i ^ j ^ k) & 1
        return total
""",
    )
    cfg_adaptive = _write_py(
        tmp_path,
        "cfg_adaptive.py",
        """
STRATA = ["default"]
def generate(n, rng, stratum):
    return (n,)
""",
    )
    res_adaptive = run_benchmark(
        cubic_sol,
        cfg_adaptive,
        samples=3,
        warmup=1,
        timeout=5.0,
        profile=False,
    )
    assert res_adaptive.config.sizes_explicit is False
    assert len(res_adaptive.config.sizes) >= 1
    assert len(res_adaptive.config.sizes) < len(DEFAULT_ADAPTIVE_SIZES)
    assert max(res_adaptive.config.sizes) < DEFAULT_ADAPTIVE_SIZES[-1]

    cfg_explicit = _write_py(
        tmp_path,
        "cfg_explicit.py",
        """
SIZES = [10, 20, 30, 40]
STRATA = ["default"]
def generate(n, rng, stratum):
    return (n,)
""",
    )
    res_explicit = run_benchmark(
        cubic_sol,
        cfg_explicit,
        samples=3,
        warmup=1,
        timeout=5.0,
        profile=False,
    )
    assert res_explicit.config.sizes_explicit is True
    assert res_explicit.config.sizes == [10, 20, 30, 40]
    assert [m.size for m in res_explicit.measurements] == [10, 20, 30, 40]


# ---------------------------------------------------------------------------
# Timeout isolation & orphan prevention + non-smallest size generator errors
# ---------------------------------------------------------------------------


def test_timeout_isolation_run_and_compare_no_orphans(tmp_path: Path) -> None:
    pid_file_run = tmp_path / "run_child.pid"
    inf_sol = _write_py(
        tmp_path,
        "infinite.py",
        f"""
import os
from pathlib import Path

class Solution:
    def loop(self, n: int) -> int:
        Path({str(pid_file_run)!r}).write_text(str(os.getpid()))
        while True:
            pass
""",
    )
    fast_sol = _write_py(
        tmp_path,
        "fast.py",
        """
class Solution:
    def loop(self, n: int) -> int:
        return n
""",
    )
    cfg = _write_py(
        tmp_path,
        "cfg_timeout.py",
        """
SIZES = [100]
STRATA = ["adversarial"]
def generate(n, rng, stratum):
    return (n,)
""",
    )

    t0 = time.monotonic()
    with pytest.raises(BenchmarkTimeoutError) as exc_run:
        run_benchmark(
            inf_sol, cfg, samples=2, warmup=0, timeout=0.4, profile=False
        )
    elapsed_run = time.monotonic() - t0
    assert elapsed_run < 3.0
    assert exc_run.value.solution_label == "solution"
    assert exc_run.value.size == 100
    assert exc_run.value.stratum == "adversarial"
    assert exc_run.value.timeout_s == pytest.approx(0.4)

    assert pid_file_run.exists()
    killed_pid = int(pid_file_run.read_text().strip())
    # Verify process is no longer alive
    check = subprocess.run(
        ["kill", "-0", str(killed_pid)],
        capture_output=True,
        check=False,
    )
    assert check.returncode != 0

    # Compare: fast solution_a vs infinite-loop solution_b
    pid_file_cmp = tmp_path / "cmp_b.pid"
    inf_sol_b = _write_py(
        tmp_path,
        "infinite_b.py",
        f"""
import os
from pathlib import Path

class Solution:
    def loop(self, n: int) -> int:
        Path({str(pid_file_cmp)!r}).write_text(str(os.getpid()))
        while True:
            pass
""",
    )
    with pytest.raises(BenchmarkTimeoutError) as exc_cmp:
        compare_solutions(
            fast_sol, inf_sol_b, cfg, samples=2, warmup=0, timeout=0.4, profile=False
        )
    assert exc_cmp.value.solution_label == "solution_b"
    assert exc_cmp.value.size == 100
    assert exc_cmp.value.stratum == "adversarial"
    assert exc_cmp.value.timeout_s == pytest.approx(0.4)
    if pid_file_cmp.exists():
        cmp_pid = int(pid_file_cmp.read_text().strip())
        assert (
            subprocess.run(
                ["kill", "-0", str(cmp_pid)], capture_output=True, check=False
            ).returncode
            != 0
        )


def test_runtime_generate_error_on_non_smallest_size(tmp_path: Path) -> None:
    sol = _write_py(
        tmp_path,
        "sol.py",
        """
class Solution:
    def solve(self, x: int) -> int:
        return x
""",
    )
    # Smallest size (10) returns valid 1-tuple, larger size (20) returns non-tuple
    cfg_nontuple = _write_py(
        tmp_path,
        "cfg_bad_large_nontuple.py",
        """
SIZES = [10, 20]
def generate(n, rng):
    if n == 10:
        return (n,)
    return n
""",
    )
    with pytest.raises(ConfigValidationError, match="tuple"):
        run_benchmark(sol, cfg_nontuple, samples=2, warmup=0, profile=False)

    # Smallest size (10) returns 1-tuple, larger size (20) returns wrong-arity 2-tuple
    cfg_bad_arity = _write_py(
        tmp_path,
        "cfg_bad_large_arity.py",
        """
SIZES = [10, 20]
def generate(n, rng):
    if n == 10:
        return (n,)
    return (n, n)
""",
    )
    with pytest.raises(ConfigValidationError, match="arity mismatch"):
        run_benchmark(sol, cfg_bad_arity, samples=2, warmup=0, profile=False)


def test_audit_regressions_majority_threshold_opcodes_and_aa_noise_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from leetbench import runner as runner_mod

    mem = MemoryStats(measured=True, current_bytes=0, peak_bytes=0, note="tracemalloc")

    def _entry(faster: str, meaningful: bool, speedup: float) -> Any:
        t_a = TimingStats(5, 1000.0, 10.0, 995.0, 1005.0, 990.0, 1010.0, 1010.0, [1000.0] * 5, 10)
        t_b = TimingStats(5, 1500.0, 10.0, 1495.0, 1505.0, 1490.0, 1510.0, 1510.0, [1500.0] * 5, 10)
        return runner_mod.ComparisonEntry(
            size=100,
            stratum="random",
            stats_a=t_a,
            stats_b=t_b,
            memory_a=mem,
            memory_b=mem,
            speedup_a_over_b=speedup,
            faster=faster,
            statistically_meaningful=meaningful,
            note="test",
        )

    win_a = _entry("A", True, 1.5)
    inc = _entry("inconclusive", False, 1.0)

    # Strict majority for even totals >= 4: 2/4 and 3/6 must be inconclusive
    assert _compute_overall_verdict([win_a, win_a, inc, inc], 0.05)[0] == "inconclusive"
    assert _compute_overall_verdict([win_a, win_a, win_a, inc], 0.05)[0] == "A"
    assert _compute_overall_verdict([win_a] * 3 + [inc] * 3, 0.05)[0] == "inconclusive"
    assert _compute_overall_verdict([win_a] * 4 + [inc] * 2, 0.05)[0] == "A"
    assert _compute_overall_verdict([win_a], 0.05)[0] == "A"
    assert _compute_overall_verdict([win_a, inc], 0.05)[0] == "inconclusive"
    assert _compute_overall_verdict([win_a, win_a], 0.05)[0] == "A"
    assert _compute_overall_verdict([win_a, win_a, inc], 0.05)[0] == "A"

    # _run_opcodes_nonfatal preserves non-timeout error reasons
    def _cfg_err(*a: Any, **kw: Any) -> dict[str, Any]:
        raise ConfigValidationError("missing config file")

    monkeypatch.setattr(runner_mod, "_invoke_worker", _cfg_err)
    op_stats, ran = runner_mod._run_opcodes_nonfatal(
        solution_path="s.py",
        method="solve",
        config_path="c.py",
        config_ref=None,
        recursion_limit=None,
        size=10,
        stratum="random",
        seed=42,
        timeout=5.0,
        median_ns=100.0,
        work_dir=tmp_path,
        seq_id=1,
        solution_label="solution",
    )
    assert ran is True and op_stats.measured is False
    assert "ConfigValidationError" in op_stats.note and "missing config file" in op_stats.note
    assert "settrace budget" not in op_stats.note

    # _measure_aa_noise_floor reports fallback via progress on LeetBenchError
    msgs: list[str] = []
    floor = runner_mod._measure_aa_noise_floor(
        sol_a_path="s.py",
        method_a="solve",
        config_path="c.py",
        config_ref=None,
        recursion_limit=None,
        size=10,
        stratum="random",
        samples=5,
        warmup=0,
        seed=42,
        timeout=5.0,
        work_dir=tmp_path,
        seq_id=2,
        progress=msgs.append,
    )
    assert floor == 0.05
    assert any("fallback" in m for m in msgs)


# ---------------------------------------------------------------------------
# Fixed-instance timing, multi-probe calibration, mutation probe, caches
# ---------------------------------------------------------------------------


def test_calibration_uses_multiple_probe_instances_not_first_alone(tmp_path: Path) -> None:
    sol_path = _write_py(
        tmp_path,
        "calib_sol.py",
        """
class Solution:
    def work(self, x: int) -> int:
        s = 0
        for i in range(x):
            s += i
        return s
""",
    )
    sol = load_solution(sol_path)
    status_path = tmp_path / "status.json"
    kwargs = {
        "label": "solution",
        "size": 1,
        "stratum": "default",
        "status_path": status_path,
    }
    reps_first_only, _, _ = _worker._calibrate_reps(sol, (0,), warmup=1, **kwargs)
    reps_multi, _, _ = _worker._calibrate_reps_for_instances(
        sol, [(0,), (60_000,), (60_000,)], warmup=1, **kwargs
    )
    # Instance 0 is an early-exit outlier; median across probes must not
    # inherit its tiny per-call estimate (which would demand max reps).
    assert reps_multi < reps_first_only
    assert reps_multi <= 2


def test_mutation_probe_and_batched_reuse(tmp_path: Path) -> None:
    status_path = tmp_path / "status.json"
    sorter = load_solution(
        _write_py(
            tmp_path,
            "probe_sorter.py",
            """
class Solution:
    def solve(self, nums: list[int]) -> None:
        nums.sort()
""",
        )
    )
    assert (
        _worker._probe_mutates_input(
            sorter,
            ([3, 1, 2],),
            label="solution",
            size=3,
            stratum="default",
            status_path=status_path,
        )
        is True
    )

    ids_log = tmp_path / "ids.log"
    summer = load_solution(
        _write_py(
            tmp_path,
            "probe_summer.py",
            f"""
from pathlib import Path

class Solution:
    def solve(self, nums: list[int]) -> int:
        with Path({str(ids_log)!r}).open("a") as fh:
            fh.write(str(id(nums)) + "\\n")
        return sum(nums)
""",
        )
    )
    assert (
        _worker._probe_mutates_input(
            summer,
            ([3, 1, 2],),
            label="solution",
            size=3,
            stratum="default",
            status_path=status_path,
        )
        is False
    )

    ids_log.write_text("", encoding="utf-8")
    common = {
        "label": "solution",
        "size": 3,
        "stratum": "default",
        "status_path": status_path,
    }
    _worker._time_batched_sample(summer, ([1, 2, 3],), 6, reuse_args=True, **common)
    reused_ids = ids_log.read_text(encoding="utf-8").split()
    assert len(reused_ids) == 6
    assert len(set(reused_ids)) == 1  # one shared clone for all reps

    ids_log.write_text("", encoding="utf-8")
    _worker._time_batched_sample(summer, ([1, 2, 3],), 6, reuse_args=False, **common)
    cloned_ids = ids_log.read_text(encoding="utf-8").split()
    assert len(cloned_ids) == 6
    assert len(set(cloned_ids)) == 6  # fresh clone per rep (all alive in batch)


def test_clear_method_caches_clears_cache_and_lru_cache() -> None:
    from functools import cache, lru_cache

    class Cached:
        @cache
        def m(self, x: int) -> int:
            return x

        @lru_cache(maxsize=None)
        def n(self, x: int) -> int:
            return x

    inst = Cached()
    inst.m(1)
    inst.n(2)
    assert inst.m.cache_info().currsize == 1
    assert inst.n.cache_info().currsize == 1
    _worker._clear_method_caches(Cached)
    assert inst.m.cache_info().currsize == 0
    assert inst.n.cache_info().currsize == 0


def test_measure_single_reuses_fixed_instance_for_timing_samples(tmp_path: Path) -> None:
    gen_log = tmp_path / "gen.log"
    cfg = _write_py(
        tmp_path,
        "fixed_cfg.py",
        f"""
from pathlib import Path

SIZES = [10]
STRATA = ["default"]

def generate(n, rng, stratum):
    marker = rng.randint(0, 10**9)
    with Path({str(gen_log)!r}).open("a") as fh:
        fh.write(str(marker) + "\\n")
    return ([marker % 97] * n,)

def validate(inputs, output):
    return output == sum(inputs[0])
""",
    )
    sol = _write_py(
        tmp_path,
        "fixed_sol.py",
        """
class Solution:
    def solve(self, nums: list[int]) -> int:
        return sum(nums)
""",
    )
    res = _worker._dispatch(
        {
            "mode": "measure_single",
            "solution_path": str(sol),
            "config_path": str(cfg),
            "size": 10,
            "stratum": "default",
            "samples": 5,
            "warmup": 1,
            "seed": 42,
        },
        tmp_path / "status.json",
    )
    assert res["ok"] is True and len(res["raw_ns"]) == 5
    markers = gen_log.read_text(encoding="utf-8").split()
    # base instance + 2 extra calibration probes; timing samples (5) do not
    # generate fresh instances.
    assert len(markers) == 3
    assert len(set(markers)) == 3


def test_opcode_pass_count_and_helper_discovery(tmp_path: Path) -> None:
    calls_log = tmp_path / "opcalls.log"
    sol = _write_py(
        tmp_path,
        "op_helper.py",
        f"""
from pathlib import Path

def _key(x):
    return -x

class Solution:
    def solve(self, nums: list[int]) -> list[int]:
        with Path({str(calls_log)!r}).open("a") as fh:
            fh.write("x\\n")
        return sorted(nums, key=_key) + [self._total(nums)]

    def _total(self, nums: list[int]) -> int:
        s = 0
        for v in nums:
            s += v
        return s
""",
    )
    cfg = _write_py(
        tmp_path,
        "op_cfg.py",
        """
SIZES = [3]
STRATA = ["default"]
def generate(n, rng, stratum):
    return ([3, 1, 2],)
""",
    )
    req = {
        "solution_path": str(sol),
        "config_path": str(cfg),
        "size": 3,
        "stratum": "default",
        "seed": 42,
    }
    op1 = _worker._run_opcodes_single(req, tmp_path / "status.json")
    op2 = _worker._run_opcodes_single(req, tmp_path / "status.json")
    assert op1["agreed"] is True and op2["agreed"] is True
    assert op1["opcodes"] is not None and op1["opcodes"] > 0
    assert op1["opcodes"] == op2["opcodes"]
    executions = calls_log.read_text(encoding="utf-8").split()
    if sys.version_info >= (3, 12) and hasattr(sys, "monitoring"):
        # sys.monitoring: two agreement passes, no priming pass.
        assert len(executions) == 4
    else:
        # settrace fallback: priming + two agreement passes per dispatch.
        assert len(executions) == 6


def test_bootstrap_ratio_ci_is_paired_for_equal_lengths() -> None:
    from leetbench.runner import _bootstrap_ratio_ci

    vals_a = [100.0, 200.0, 150.0, 300.0, 120.0, 250.0, 180.0, 220.0]
    vals_b = [2.0 * v for v in vals_a]
    low, high = _bootstrap_ratio_ci(vals_a, vals_b, iterations=200, seed=1)
    assert low is not None and high is not None
    # Pointwise b_i = 2*a_i: only a paired (common-index) resample keeps the
    # ratio pinned at 0.5 for every resample; independent resampling spreads.
    assert low == pytest.approx(0.5)
    assert high == pytest.approx(0.5)
