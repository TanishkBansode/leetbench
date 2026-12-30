from __future__ import annotations

import gc
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import pytest

from leetbench import analysis, bench_core, browser_runner, stats
from leetbench.discovery import load_solution
from leetbench.models import MemoryStats, SolutionDiscoveryError, TimingStats


def _make_coarse_clock(tick_ns: int):
    """Create a deterministic monotonic coarse clock wrapping real perf_counter_ns."""
    real_fn = time.perf_counter_ns
    base = real_fn()

    def _coarse() -> int:
        elapsed = max(0, real_fn() - base)
        return base + (elapsed // tick_ns) * tick_ns

    return _coarse


def _make_synthetic_coarse_clock(tick_ns: int, initial_ns: int = 1_000_000_000):
    """Fast deterministic virtual coarse clock with explicit virtual-work advancement."""
    now_ns = initial_ns

    def _clock() -> int:
        return (now_ns // tick_ns) * tick_ns

    def _advance(delta_ns: int) -> None:
        nonlocal now_ns
        now_ns += delta_ns

    return _clock, _advance


# ---------------------------------------------------------------------------
# 1. Lazy cache.py & web-bundle import isolation
# ---------------------------------------------------------------------------


def test_lazy_imports_never_pull_sqlite_or_urllib_request_on_core_import() -> None:
    script = """
import sys

# Block modules excluded from leetbench_web.zip
for blocked in (
    "sqlite3",
    "urllib.request",
    "subprocess",
    "leetbench.datasets.cache",
    "leetbench.runner",
    "leetbench._worker",
    "leetbench.cli",
):
    sys.modules[blocked] = None

import leetbench
import leetbench.datasets
import leetbench.datasets.spec
import leetbench.stats
import leetbench.bench_core
import leetbench.browser_runner

assert hasattr(leetbench, "Stratum")
assert hasattr(leetbench, "BenchmarkConfig")
assert hasattr(leetbench.datasets, "DatasetGenerator")
assert callable(leetbench.browser_runner.run_browser_benchmark)
assert callable(leetbench.browser_runner.compare_browser_solutions)
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_lazy_exports_still_accessible_in_cpython() -> None:
    script = """
import sys
import leetbench
import leetbench.datasets

assert "sqlite3" not in sys.modules
assert "leetbench.datasets.cache" not in sys.modules
assert "leetbench.runner" not in sys.modules

# Accessing lazy exports resolves them transparently
assert callable(leetbench.run_benchmark)
assert callable(leetbench.compare_solutions)
assert callable(leetbench.is_split_cached)
assert callable(leetbench.sync_dataset_cache)
assert leetbench.datasets.DATASET_REPO == "newfacade/LeetCodeDataset"
assert "run_benchmark" in leetbench.__all__
assert "is_split_cached" in leetbench.__all__
assert "sync_dataset_cache" in leetbench.datasets.__all__
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# 2. analysis.py additions: analyze_ast_source & min_span_ns
# ---------------------------------------------------------------------------


def test_analyze_ast_source_and_min_span_ns() -> None:
    src = """
class Solution:
    def solve(self, nums: list[int]) -> int:
        res = 0
        for x in nums:
            if x in nums:
                res += 1
        return res
"""
    warnings = analysis.analyze_ast_source(src, filename="<mem_solution>")
    assert any(w.code == "LOOP_LINEAR_MEMBERSHIP" for w in warnings)

    with pytest.raises(SolutionDiscoveryError):
        analysis.analyze_ast_source("def broken(:\n", filename="<bad>")

    # Non-flat growth with 500 ns span passes default 200 ns guard,
    # but is caught when min_span_ns=2000.0 (coarse browser clock).
    pts = [(10, 100.0), (40, 220.0), (160, 420.0), (640, 600.0)]
    res_default = analysis.fit_complexity(pts)
    assert res_default.is_inconclusive is False

    res_coarse = analysis.fit_complexity(pts, min_span_ns=2000.0)
    assert res_coarse.is_inconclusive is True
    assert "2000.0 ns" in res_coarse.reason

    # Flat O(1) remains O(1) even when min_span_ns is large.
    flat_pts = [(10, 100.0), (40, 105.0), (160, 102.0), (640, 108.0)]
    res_flat = analysis.fit_complexity(flat_pts, min_span_ns=2000.0)
    assert res_flat.is_inconclusive is False
    assert res_flat.classification == "O(1)"


# ---------------------------------------------------------------------------
# 3. bench_core.py timer resolution & sub-tick exponential-doubling calibration
# ---------------------------------------------------------------------------


def test_measure_timer_resolution_ns_uses_robust_median(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Simulate 100_000 ns ticks with occasional OS jitter spikes (500_000 ns)
    # and sub-tick alignment artifact (10_000 ns).
    seq = [0]
    cur = 0
    for idx in range(60):
        step = 10_000 if idx == 0 else (500_000 if idx % 10 == 0 else 100_000)
        cur += step
        seq.extend([cur, cur, cur])
    it = iter(seq)
    monkeypatch.setattr(bench_core.time, "perf_counter_ns", lambda: next(it, cur))
    tick = bench_core.measure_timer_resolution_ns()
    assert tick == pytest.approx(100_000.0)

    # Constant clock fallback -> 1_000_000.0
    monkeypatch.setattr(bench_core.time, "perf_counter_ns", lambda: 12345)
    assert bench_core.measure_timer_resolution_ns(max_calls=50) == pytest.approx(1_000_000.0)


def test_subtick_exponential_doubling_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sol_path = tmp_path / "fast_sol.py"
    sol_path.write_text(
        """
class Solution:
    def solve(self, x: int) -> int:
        s = 0
        for i in range(20):
            s += i ^ x
        return s
""",
        encoding="utf-8",
    )
    sol = load_solution(sol_path)

    # Virtual 100_000 ns clock where each solution execution advances virtual
    # time by 1_500 ns: single-call probe_once sees 0.0 ns (< 200_000 ns),
    # triggering _subtick_probe_call which doubles reps until call_elapsed >= 1_000_000 ns.
    vclock, advance_clock = _make_synthetic_coarse_clock(100_000)
    monkeypatch.setattr(bench_core.time, "perf_counter_ns", vclock)

    orig_solve = sol.solution_cls.solve

    def _timed_solve(self: Any, x: int) -> int:
        advance_clock(1_500)
        return orig_solve(self, x)

    monkeypatch.setattr(sol.solution_cls, "solve", _timed_solve)

    probe_results: list[float] = []
    subtick_results: list[float] = []
    orig_probe_once = bench_core.probe_once
    orig_subtick = bench_core._subtick_probe_call

    def _spy_probe_once(*args: Any, **kwargs: Any) -> tuple[float, float]:
        prep_ns, call_ns = orig_probe_once(*args, **kwargs)
        probe_results.append(call_ns)
        return prep_ns, call_ns

    def _spy_subtick(*args: Any, **kwargs: Any) -> tuple[float, float]:
        prep_ns, call_ns = orig_subtick(*args, **kwargs)
        subtick_results.append(call_ns)
        return prep_ns, call_ns

    monkeypatch.setattr(bench_core, "probe_once", _spy_probe_once)
    monkeypatch.setattr(bench_core, "_subtick_probe_call", _spy_subtick)

    reps, est_call_ns, _ = bench_core.calibrate_reps_for_instances(
        sol,
        [(1,), (2,), (3,)],
        warmup=1,
        label="solution",
        size=1,
        stratum="default",
        target_batch_ns=5_000_000.0,
        max_reps=8192,
        max_prep_ns_per_sample=40_000_000.0,
        tick_ns=100_000.0,
        reuse_args=True,
    )
    assert len(probe_results) == 3
    assert probe_results[0] == 0.0
    assert all(call_ns < 200_000.0 for call_ns in probe_results)
    assert len(subtick_results) == 3
    assert all(1_000.0 <= call_ns <= 2_000.0 for call_ns in subtick_results)
    assert est_call_ns > 0.0
    assert 1_000.0 <= est_call_ns <= 2_000.0
    assert reps > 1


def test_subtick_zero_elapsed_after_max_probe_reps_edge_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sol_path = tmp_path / "noop_sol.py"
    sol_path.write_text(
        """
class Solution:
    def solve(self, x: int) -> int:
        return x
""",
        encoding="utf-8",
    )
    sol_a = load_solution(sol_path)
    sol_b = load_solution(sol_path)

    # Ultra-fast O(1) call (< 50 ns) under a 1_000_000 ns clock: even 2048 reps
    # advance < 1_000_000 ns, so call_elapsed stays 0.0 after _MAX_SUBTICK_PROBE_REPS.
    vclock, advance_clock = _make_synthetic_coarse_clock(1_000_000)
    monkeypatch.setattr(bench_core.time, "perf_counter_ns", vclock)

    orig_solve = sol_a.solution_cls.solve

    def _fast_solve(self: Any, x: int) -> int:
        advance_clock(50)
        return orig_solve(self, x)

    monkeypatch.setattr(sol_a.solution_cls, "solve", _fast_solve)

    reps, est_call_ns, _ = bench_core.calibrate_reps(
        sol_a,
        (1,),
        warmup=1,
        label="solution",
        size=1,
        stratum="default",
        target_batch_ns=20_000_000.0,
        max_reps=8192,
        max_prep_ns_per_sample=40_000_000.0,
        tick_ns=1_000_000.0,
        reuse_args=True,
    )
    assert est_call_ns == 0.0
    assert reps == 8192

    # In pair calibration, two zero-measured solutions must share identical reps
    # even if one has slightly different prep cost.
    monkeypatch.setattr(
        bench_core,
        "_run_probe_with_subtick_fallback",
        lambda *_a, label, **_kw: (50_000.0 if label == "solution_a" else 100.0, 0.0),
    )
    reps_a, reps_b = bench_core.calibrate_pair_reps(
        sol_a,
        sol_b,
        [(1,), (2,)],
        warmup=1,
        size=1,
        stratum="default",
        target_batch_ns=20_000_000.0,
        max_reps=8192,
        max_prep_ns_per_sample=40_000_000.0,
        tick_ns=1_000_000.0,
    )
    assert reps_a == reps_b
    assert reps_a == 800  # 40_000_000 // 50_000


# ---------------------------------------------------------------------------
# 4. stats.py browser adaptive budget & min_resolvable_ns
# ---------------------------------------------------------------------------


def test_stats_browser_adaptive_budget_and_min_resolvable_ns() -> None:
    # Under browser min_completed_sizes=4, completed_sizes=1..3 must NOT stop early
    # for moderate WASM batch overhead.
    for completed in (1, 2, 3):
        assert (
            stats.exceeded_adaptive_budget(
                worker_elapsed=0.45,
                max_med=5_000.0,
                samples=15,
                warmup=3,
                timeout=10.0,
                target_batch_ns=5_000_000.0,
                completed_sizes=completed,
                min_completed_sizes=4,
                per_size_worker_budget_s=4.0,
            )
            is False
        )

    # Very slow single call (> 25 ms) stops early even before 4 sizes.
    assert (
        stats.exceeded_adaptive_budget(
            worker_elapsed=0.5,
            max_med=30_000_000.0,
            samples=15,
            warmup=3,
            timeout=10.0,
            target_batch_ns=5_000_000.0,
            completed_sizes=2,
            min_completed_sizes=4,
            per_size_worker_budget_s=4.0,
        )
        is True
    )

    # Sub-tick guard in build_comparison_entry when min_resolvable_ns > 85.0
    mem = MemoryStats(measured=True, current_bytes=0, peak_bytes=0, note="tracemalloc")
    st_a = TimingStats(8, 100.0, 2.0, 99.0, 101.0, 98.0, 102.0, 102.0, [100.0] * 8, inner_reps=100)
    st_b = TimingStats(8, 250.0, 2.0, 249.0, 251.0, 248.0, 252.0, 252.0, [250.0] * 8, inner_reps=100)
    entry = stats.build_comparison_entry(
        size=10,
        stratum="random",
        stats_a=st_a,
        stats_b=st_b,
        memory_a=mem,
        memory_b=mem,
        noise_floor=0.05,
        min_resolvable_ns=500.0,
    )
    assert entry.faster == "inconclusive"
    assert entry.statistically_meaningful is False
    assert "effective timer tick resolution" in entry.note


# ---------------------------------------------------------------------------
# 5. browser_runner.py: Tier-1, Tier-2, Tier-3, Custom, Coarse Clocks, Noise Reduction
# ---------------------------------------------------------------------------


def test_browser_runner_tier1_single_and_compare_with_coarse_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coarse_100us = _make_coarse_clock(100_000)
    monkeypatch.setattr(bench_core.time, "perf_counter_ns", coarse_100us)

    linear_code = """
class Solution:
    def twoSum(self, nums: list[int], target: int) -> list[int]:
        seen = {}
        for i, x in enumerate(nums):
            diff = target - x
            if diff in seen:
                return [seen[diff], i]
            seen[x] = i
        return []
"""
    quadratic_code = """
class Solution:
    def twoSum(self, nums: list[int], target: int) -> list[int]:
        n = len(nums)
        for i in range(n):
            for j in range(i + 1, n):
                if nums[i] + nums[j] == target:
                    return [i, j]
        return []
"""

    progress_events: list[dict[str, Any]] = []
    run_payload = json.dumps(
        {
            "id": "req-1",
            "type": "run",
            "source": {"kind": "tier1", "slug": "two-sum"},
            "solutionACode": linear_code,
            "options": {
                "sizes": [50, 150, 450, 1350],
                "strata": ["random"],
                "samples": 6,
                "warmup": 1,
                "seed": 42,
                "timeoutS": 10.0,
                "profile": True,
                "unordered": False,
            },
        }
    )
    res_raw = browser_runner.run_browser_benchmark(
        run_payload, progress_cb=progress_events.append
    )
    res = json.loads(res_raw)
    assert res["id"] == "req-1"
    assert res["kind"] == "result"
    assert progress_events[0]["stage"] == "init"
    assert any(e["stage"] == "measure" for e in progress_events)
    assert res["browserRuntime"]["tickNs"] >= 100_000.0
    assert res["browserRuntime"]["targetBatchNs"] >= 5_000_000.0
    assert res["report"]["schema_version"] == "1.0"
    assert res["report"]["report_type"] == "run"
    assert res["report"]["validation_passed"] is True
    assert len(res["report"]["measurements"]) == 4
    assert "1. Overview" in res["textReport"]

    # Compare O(N) vs O(N^2) under 100 us coarse clock
    cmp_payload = json.dumps(
        {
            "id": "req-cmp-1",
            "type": "compare",
            "source": {"kind": "tier1", "slug": "two-sum"},
            "solutionACode": linear_code,
            "solutionBCode": quadratic_code,
            "options": {
                "sizes": [100, 250, 600, 1200],
                "strata": ["random"],
                "samples": 7,
                "warmup": 1,
                "seed": 42,
                "timeoutS": 10.0,
                "profile": False,
            },
        }
    )
    cmp_res = json.loads(browser_runner.compare_browser_solutions(cmp_payload))
    assert cmp_res["kind"] == "result"
    report = cmp_res["report"]
    assert report["schema_version"] == "1.0"
    assert report["report_type"] == "compare"
    assert report["differential"]["passed"] is True
    assert report["overall_winner"] == "A"
    assert report["overall_speedup"] > 1.5
    assert report["aa_noise_floor"] >= 0.05


def test_browser_runner_aa_identical_inconclusive_under_coarse_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coarse_1ms = _make_coarse_clock(1_000_000)
    monkeypatch.setattr(bench_core.time, "perf_counter_ns", coarse_1ms)

    code = """
class Solution:
    def solve(self, nums: list[int]) -> int:
        total = 0
        for x in nums:
            total += x * x
        return total
"""
    payload = json.dumps(
        {
            "id": "req-aa",
            "type": "compare",
            "source": {"kind": "template", "name": "array"},
            "solutionACode": code,
            "solutionBCode": code,
            "options": {
                "sizes": [100, 400],
                "strata": ["random"],
                "samples": 8,
                "warmup": 1,
                "seed": 42,
                "timeoutS": 10.0,
                "profile": False,
            },
        }
    )
    res = json.loads(browser_runner.compare_browser_solutions(payload))
    assert res["kind"] == "result"
    assert res["browserRuntime"]["tickNs"] >= 1_000_000.0
    assert res["browserRuntime"]["targetBatchNs"] == 20_000_000.0
    assert res["report"]["overall_winner"] == "inconclusive"
    assert res["report"]["overall_speedup"] is None
    assert res["report"]["aa_noise_floor"] >= 0.05


def test_browser_runner_log_n_vs_n_separation_and_adaptive_min_4_sizes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coarse_100us = _make_coarse_clock(100_000)
    monkeypatch.setattr(bench_core.time, "perf_counter_ns", coarse_100us)

    binary_search = """
class Solution:
    def search(self, nums: list[int]) -> int:
        target = nums[-1] if nums else 0
        lo, hi = 0, len(nums) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if nums[mid] == target:
                return mid
            if nums[mid] < target:
                lo = mid + 1
            else:
                hi = mid - 1
        return -1
"""
    linear_search = """
class Solution:
    def search(self, nums: list[int]) -> int:
        target = nums[-1] if nums else 0
        for i, v in enumerate(nums):
            if v == target:
                return i
        return -1
"""
    # Explicit large sorted sizes: O(log N) vs O(N)
    cmp_payload = json.dumps(
        {
            "id": "req-logn",
            "type": "compare",
            "source": {"kind": "template", "name": "sorted-array"},
            "solutionACode": binary_search,
            "solutionBCode": linear_search,
            "options": {
                "sizes": [500, 1500, 4500, 13500],
                "strata": ["sorted"],
                "samples": 7,
                "warmup": 1,
                "seed": 42,
                "timeoutS": 10.0,
                "profile": False,
            },
        }
    )
    cmp_res = json.loads(browser_runner.compare_browser_solutions(cmp_payload))
    assert cmp_res["kind"] == "result"
    assert cmp_res["report"]["overall_winner"] == "A"
    assert cmp_res["report"]["overall_speedup"] > 2.0

    # Custom config with no SIZES (adaptive ladder): verify >= 4 sizes complete
    # under browser batching budget.
    custom_cfg = """
STRATA = ["default"]
def generate(n, rng, stratum):
    return (list(range(n)),)
def validate(inputs, output):
    return output == len(inputs[0]) - 1
"""
    adaptive_payload = json.dumps(
        {
            "id": "req-adaptive",
            "type": "run",
            "source": {"kind": "custom", "configCode": custom_cfg},
            "solutionACode": binary_search,
            "options": {
                "samples": 6,
                "warmup": 1,
                "seed": 42,
                "timeoutS": 10.0,
                "profile": False,
            },
        }
    )
    ad_res = json.loads(browser_runner.run_browser_benchmark(adaptive_payload))
    assert ad_res["kind"] == "result"
    assert len(ad_res["report"]["measurements"]) >= 4


def test_browser_runner_tier2_chunk_and_custom_config_and_errors() -> None:
    tier2_chunk = {
        "schema_version": "1.0",
        "tier": "dataset",
        "id": 42,
        "slug": "trapping-rain-water",
        "title": "Trapping Rain Water",
        "difficulty": "Hard",
        "tags": ["array", "two-pointers"],
        "method": "trap",
        "param_names": ["height"],
        "param_types": ["List[int]"],
        "return_type": "int",
        "prelude": [],
        "split": "train",
        "supported": True,
        "unsupported_reason": None,
        "has_cases": True,
        "total_case_count": 2,
        "cases": [
            {"args": [[0, 1, 0, 2, 1, 0, 1, 3, 2, 1, 2, 1]], "expected": 6, "compare_kind": "eq"},
            {"args": [[4, 2, 0, 3, 2, 5]], "expected": 9, "compare_kind": "eq"},
        ],
        "schema": {
            "param_specs": [{"name": "height", "type": "List[int]", "min_elem": 0, "max_elem": 1000}],
            "min_n": 1,
            "default_sizes": [25, 65, 160, 400],
        },
        "strata": ["random"],
    }
    trap_ok = """
class Solution:
    def trap(self, height: list[int]) -> int:
        if not height:
            return 0
        l, r = 0, len(height) - 1
        lm, rm = height[l], height[r]
        ans = 0
        while l < r:
            if lm < rm:
                l += 1
                lm = max(lm, height[l])
                ans += lm - height[l]
            else:
                r -= 1
                rm = max(rm, height[r])
                ans += rm - height[r]
        return ans
"""
    trap_bad = """
class Solution:
    def trap(self, height: list[int]) -> int:
        return 0
"""

    res_t2 = json.loads(
        browser_runner.run_browser_benchmark(
            json.dumps(
                {
                    "id": "t2-ok",
                    "type": "run",
                    "source": {"kind": "tier2", "chunk": tier2_chunk},
                    "solutionACode": trap_ok,
                    "options": {"samples": 5, "warmup": 1, "profile": False},
                }
            )
        )
    )
    assert res_t2["kind"] == "result"
    assert res_t2["report"]["validation_passed"] is True
    assert res_t2["report"]["cases_validated"] == 2

    res_t2_fail = json.loads(
        browser_runner.run_browser_benchmark(
            json.dumps(
                {
                    "id": "t2-fail",
                    "type": "run",
                    "source": {"kind": "tier2", "chunk": tier2_chunk},
                    "solutionACode": trap_bad,
                    "options": {"samples": 5, "warmup": 1, "profile": False},
                }
            )
        )
    )
    assert res_t2_fail["kind"] == "error"
    assert res_t2_fail["errorType"] == "DifferentialMismatchError"
    assert res_t2_fail["mismatch"]["case_index"] == 0

    # Custom config calling get_problem(<tier2_slug>) yields clear ConfigValidationError
    res_t2_custom = json.loads(
        browser_runner.run_browser_benchmark(
            json.dumps(
                {
                    "id": "t2-in-custom",
                    "type": "run",
                    "source": {
                        "kind": "custom",
                        "configCode": "from leetbench.problems import get_problem\nspec = get_problem('trapping-rain-water')\n",
                    },
                    "solutionACode": trap_ok,
                    "options": {"samples": 5, "warmup": 1, "profile": False},
                }
            )
        )
    )
    assert res_t2_custom["kind"] == "error"
    assert res_t2_custom["errorType"] == "ConfigValidationError"
    assert "Customize in config.py" in res_t2_custom["message"]

    # SolutionDiscoveryError
    res_no_sol = json.loads(
        browser_runner.run_browser_benchmark(
            json.dumps(
                {
                    "id": "no-sol",
                    "type": "run",
                    "source": {"kind": "template", "name": "array"},
                    "solutionACode": "def helper(): return 1\n",
                    "options": {"samples": 5, "warmup": 1, "profile": False},
                }
            )
        )
    )
    assert res_no_sol["kind"] == "error"
    assert res_no_sol["errorType"] == "SolutionDiscoveryError"

    # BenchmarkRuntimeError
    res_crash = json.loads(
        browser_runner.run_browser_benchmark(
            json.dumps(
                {
                    "id": "crash",
                    "type": "run",
                    "source": {"kind": "template", "name": "array"},
                    "solutionACode": "class Solution:\n    def solve(self, nums):\n        return 1 // 0\n",
                    "options": {"samples": 5, "warmup": 1, "profile": False},
                }
            )
        )
    )
    assert res_crash["kind"] == "error"
    assert res_crash["errorType"] == "BenchmarkRuntimeError"
    assert "ZeroDivisionError" in res_crash["tracebackText"]


def test_browser_runner_nonfatal_auxiliary_telemetry_and_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tmp_root = Path(tempfile.gettempdir())
    before_dirs = {p.name for p in tmp_root.glob("leetbench_web_*")}
    prev_limit = sys.getrecursionlimit()
    prev_gc = gc.isenabled()

    def _boom(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("restricted in wasm")

    monkeypatch.setattr(browser_runner, "measure_memory_single", _boom)
    monkeypatch.setattr(browser_runner, "run_opcodes_single_core", _boom)
    monkeypatch.setattr(browser_runner, "run_profile_single_core", _boom)

    dirty_sol = """
import sys

class Solution:
    def solve(self, nums: list[int]) -> int:
        print("noisy stdout " * 100)
        sys.setrecursionlimit(1500)
        return sum(nums)
"""
    res = json.loads(
        browser_runner.run_browser_benchmark(
            json.dumps(
                {
                    "id": "nonfatal",
                    "type": "run",
                    "source": {"kind": "template", "name": "array"},
                    "solutionACode": dirty_sol,
                    "options": {
                        "sizes": [25, 65, 160, 400],
                        "strata": ["random"],
                        "samples": 5,
                        "warmup": 1,
                        "profile": True,
                    },
                }
            )
        )
    )
    assert res["kind"] == "result"
    report = res["report"]
    assert len(report["measurements"]) == 4
    assert all(m["memory"]["measured"] is False for m in report["measurements"])
    assert all(m["opcodes"]["measured"] is False for m in report["measurements"])
    assert report["profile"]["enabled"] is True
    assert "restricted in wasm" in (report["profile"]["error"] or "")

    # Verify full interpreter & temp dir cleanup
    after_dirs = {p.name for p in tmp_root.glob("leetbench_web_*")}
    assert after_dirs == before_dirs
    assert sys.getrecursionlimit() == prev_limit
    assert gc.isenabled() == prev_gc
    assert not any(k.startswith("_leetbench_") for k in sys.modules)


def test_browser_runner_restores_sys_path_cwd_gc_threshold_and_stderr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel_stderr = io.StringIO()
    monkeypatch.setattr(sys, "stderr", sentinel_stderr)

    orig_sys_path = list(sys.path)
    orig_cwd = os.getcwd()
    orig_gc_threshold = gc.get_threshold()

    dirty_cfg = """
import gc
import os
import sys

sys.path.insert(0, "/nonexistent/leetbench_dirty_cfg_path")
os.chdir(os.path.dirname(__file__))
gc.set_threshold(10, 2, 2)
sys.stderr.write("noisy config stderr\\n")

STRATA = ["random"]
SIZES = [25, 65, 160, 400]

def generate(n, rng, stratum):
    return ([rng.randint(0, 100) for _ in range(n)],)

def validate(inputs, output):
    return output == sum(inputs[0])
"""

    dirty_sol = """
import gc
import io
import os
import sys

sys.path.append("/nonexistent/leetbench_dirty_sol_path")
os.chdir(os.path.dirname(__file__))
gc.set_threshold(15, 3, 3)
print("noisy solution stderr", file=sys.stderr)
sys.stderr = io.StringIO()

class Solution:
    def solve(self, nums: list[int]) -> int:
        sys.stderr.write("call stderr\\n")
        return sum(nums)
"""

    res1 = json.loads(
        browser_runner.run_browser_benchmark(
            json.dumps(
                {
                    "id": "dirty-state-1",
                    "type": "run",
                    "source": {"kind": "custom", "configCode": dirty_cfg},
                    "solutionACode": dirty_sol,
                    "options": {
                        "samples": 5,
                        "warmup": 1,
                        "seed": 42,
                        "profile": False,
                    },
                }
            )
        )
    )
    assert res1["kind"] == "result"
    assert res1["report"]["validation_passed"] is True
    assert sys.path == orig_sys_path
    assert os.getcwd() == orig_cwd
    assert gc.get_threshold() == orig_gc_threshold
    assert sys.stderr is sentinel_stderr
    assert sentinel_stderr.getvalue() == ""

    # Subsequent run in the same interpreter process succeeds with intact state
    clean_sol = """
class Solution:
    def twoSum(self, nums: list[int], target: int) -> list[int]:
        seen = {}
        for i, x in enumerate(nums):
            diff = target - x
            if diff in seen:
                return [seen[diff], i]
            seen[x] = i
        return []
"""
    res2 = json.loads(
        browser_runner.run_browser_benchmark(
            json.dumps(
                {
                    "id": "clean-state-2",
                    "type": "run",
                    "source": {"kind": "tier1", "slug": "two-sum"},
                    "solutionACode": clean_sol,
                    "options": {
                        "sizes": [25, 65, 160, 400],
                        "strata": ["random"],
                        "samples": 5,
                        "warmup": 1,
                        "seed": 42,
                        "profile": False,
                    },
                }
            )
        )
    )
    assert res2["kind"] == "result"
    assert res2["report"]["validation_passed"] is True
    assert len(res2["report"]["measurements"]) == 4
    assert sys.path == orig_sys_path
    assert os.getcwd() == orig_cwd
    assert gc.get_threshold() == orig_gc_threshold
    assert sys.stderr is sentinel_stderr
    assert sentinel_stderr.getvalue() == ""
