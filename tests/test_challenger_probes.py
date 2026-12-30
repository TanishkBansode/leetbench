from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from leetbench import bench_core, browser_runner
from leetbench.discovery import load_solution
from leetbench.models import LoadedConfig


def test_browser_runner_recursion_limit_50_edge_and_restore() -> None:
    orig_limit = sys.getrecursionlimit()

    bad = json.loads(
        browser_runner.run_browser_benchmark(
            json.dumps(
                {
                    "id": "rec-49",
                    "type": "run",
                    "source": {"kind": "template", "name": "array"},
                    "solutionACode": "class Solution:\n    def solve(self, nums):\n        return sum(nums)\n",
                    "options": {"recursionLimit": 49},
                }
            )
        )
    )
    assert bad["kind"] == "error"
    assert bad["errorType"] == "ConfigValidationError"

    deep = json.loads(
        browser_runner.run_browser_benchmark(
            json.dumps(
                {
                    "id": "rec-50-deep",
                    "type": "run",
                    "source": {"kind": "template", "name": "array"},
                    "solutionACode": (
                        "class Solution:\n"
                        "    def solve(self, nums):\n"
                        "        def f(k):\n"
                        "            return 0 if k <= 0 else 1 + f(k - 1)\n"
                        "        return f(100)\n"
                    ),
                    "options": {
                        "sizes": [10, 20, 40, 80],
                        "strata": ["random"],
                        "samples": 3,
                        "warmup": 1,
                        "recursionLimit": 50,
                        "profile": False,
                    },
                }
            )
        )
    )
    assert deep["kind"] == "error"
    assert deep["errorType"] == "BenchmarkRuntimeError"
    assert "RecursionError" in deep["message"]
    assert sys.getrecursionlimit() == orig_limit


def test_browser_runner_non_ascii_large_stdout_and_tier2_no_cases() -> None:
    noisy = browser_runner.run_browser_benchmark(
        json.dumps(
            {
                "id": "noisy-nonascii",
                "type": "run",
                "source": {"kind": "template", "name": "array"},
                "solutionACode": (
                    "class Solution:\n"
                    "    def solve(self, nums):\n"
                    "        print('x' * 10000)\n"
                    "        print('🚀 café naïve 日本語 ' * 100)\n"
                    "        return sum(nums)\n"
                ),
                "options": {
                    "sizes": [25, 65, 160, 400],
                    "strata": ["random"],
                    "samples": 4,
                    "warmup": 1,
                    "profile": False,
                },
            }
        )
    )
    parsed = json.loads(noisy)
    assert parsed["kind"] == "result"
    assert "🚀" not in noisy
    assert ("x" * 100) not in noisy

    tier2_nocase = {
        "schema_version": "1.0",
        "tier": "dataset",
        "id": 42,
        "slug": "trapping-rain-water",
        "title": "Trapping Rain Water",
        "difficulty": "Hard",
        "tags": ["array"],
        "method": "trap",
        "param_names": ["height"],
        "param_types": ["List[int]"],
        "return_type": "int",
        "prelude": [],
        "split": "train",
        "supported": True,
        "unsupported_reason": None,
        "has_cases": False,
        "total_case_count": 0,
        "cases": [],
        "schema": {
            "param_specs": [{"name": "height", "type": "List[int]", "min_elem": 0, "max_elem": 1000}],
            "min_n": 1,
            "default_sizes": [25, 65, 160, 400],
        },
        "strata": ["random"],
    }
    res_t2 = json.loads(
        browser_runner.run_browser_benchmark(
            json.dumps(
                {
                    "id": "t2-nocase",
                    "type": "run",
                    "source": {"kind": "tier2", "chunk": tier2_nocase},
                    "solutionACode": "class Solution:\n    def trap(self, height):\n        return sum(height)\n",
                    "options": {"samples": 4, "warmup": 1, "profile": False},
                }
            )
        )
    )
    assert res_t2["kind"] == "result"
    assert res_t2["report"]["validation_passed"] is None
    assert res_t2["report"]["cases_validated"] == 0


def test_aa_noise_floor_subtick_zero_median_does_not_explode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: 1ms coarse clock sub-tick 0.0 vs 122.07ns samples must not blow up A/A noise floor to ~1.22e14."""
    sol_path = tmp_path / "sol.py"
    sol_path.write_text("class Solution:\n    def solve(self, nums):\n        return len(nums)\n", encoding="utf-8")
    sol = load_solution(sol_path)
    cfg = LoadedConfig(
        file_path="<test>",
        sizes=[50, 200, 800, 3200],
        strata=["random"],
        generate_arity=3,
        has_validate=False,
        has_compare_outputs=False,
        input_type="integer_list",
        generate_fn=lambda n, _rng, _st: (list(range(n)),),
        validate_fn=None,
        compare_outputs_fn=None,
        sizes_explicit=True,
    )

    # Simulate realistic 1ms-quantized 8192-rep batches (~40% 1-tick, ~60% 0-tick)
    # where one interleaved group has 6/10 zeros and the other has 5/10 zeros,
    # yielding med_aa1 = 122.07 ns and med_aa2 = 0.0 ns.
    tick_val = 1_000_000.0 / 8192.0
    raw_aa1 = [tick_val, 0.0, tick_val, 0.0, tick_val, tick_val, 0.0, tick_val, 0.0, tick_val]
    raw_aa2 = [0.0, tick_val, 0.0, 0.0, tick_val, 0.0, 0.0, tick_val, 0.0, tick_val]

    monkeypatch.setattr(
        browser_runner,
        "run_compare_pair_core",
        lambda *_a, **_kw: {
            "raw_a_ns": raw_aa1,
            "raw_b_ns": raw_aa2,
            "inner_reps_a": 8192,
            "inner_reps_b": 8192,
        },
    )

    floor = browser_runner._measure_aa_noise_floor_browser(
        sol,
        cfg,
        size=200,
        stratum="random",
        samples=10,
        warmup=1,
        seed=42,
        target_batch_ns=20_000_000.0,
        early_exit_ns=80_000_000.0,
        tick_ns=1_000_000.0,
        status_cb=lambda *_a: None,
    )
    assert floor <= 10.0, f"A/A noise floor exploded on sub-tick zero-median samples: {floor}"


def test_subtick_o1_vs_on_under_coarse_clock_avoids_1e15_speedup_and_inconclusive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: O(1) vs O(N) under 1ms coarse clock must pick O(1) without 1e15x bogus speedups or 1e14 A/A floor."""
    tick_ns = 1_000_000
    now_ns = 1_000_000_000

    def vclock() -> int:
        return (now_ns // tick_ns) * tick_ns

    monkeypatch.setattr(bench_core.time, "perf_counter_ns", vclock)
    monkeypatch.setattr(browser_runner, "measure_timer_resolution_ns", lambda: float(tick_ns))
    monkeypatch.setattr(
        bench_core,
        "probe_once",
        lambda _sol, _args, *, label, size, **_kw: (
            200.0,
            0.0 if label == "solution_a" else float(20 * max(1, size)),
        ),
    )
    monkeypatch.setattr(
        bench_core,
        "_subtick_probe_call",
        lambda _sol, _args, *, label, size, **_kw: (
            200.0,
            0.0 if label == "solution_a" else float(20 * max(1, size)),
        ),
    )

    def _det_tbs(
        _sol: Any,
        _args: Any,
        reps: int,
        *,
        label: str,
        size: int,
        stratum: str,
        status_cb: Any = None,
        reuse_args: bool = False,
    ) -> float:
        nonlocal now_ns
        t0 = vclock()
        if label == "solution_a":
            # ~51 ns/call * 8192 = 420_000 ns (< 1 ms, alternates 0 and 1 ticks)
            now_ns += 420_000
        else:
            now_ns += reps * 20 * max(1, size)
        t1 = vclock()
        # Slight phase jitter between batches (e.g. prep/GC)
        now_ns += 75_000
        return float(t1 - t0) / reps

    monkeypatch.setattr(bench_core, "time_batched_sample", _det_tbs)

    o1_code = "class Solution:\n    def solve(self, nums):\n        return len(nums)\n"
    on_code = (
        "class Solution:\n"
        "    def solve(self, nums):\n"
        "        c = 0\n"
        "        for _ in nums:\n"
        "            c += 1\n"
        "        return c\n"
    )
    res = json.loads(
        browser_runner.compare_browser_solutions(
            json.dumps(
                {
                    "id": "det-1ms-o1-on",
                    "type": "compare",
                    "source": {"kind": "template", "name": "array"},
                    "solutionACode": o1_code,
                    "solutionBCode": on_code,
                    "options": {
                        "sizes": [50, 200, 800, 3200],
                        "strata": ["random"],
                        "samples": 10,
                        "warmup": 1,
                        "seed": 42,
                        "profile": False,
                    },
                }
            )
        )
    )
    assert res["kind"] == "result"
    rep = res["report"]
    assert rep["aa_noise_floor"] <= 10.0, f"A/A noise floor exploded: {rep['aa_noise_floor']}"
    assert rep["overall_winner"] == "A", f"Expected A to beat O(N), got {rep['overall_winner']}"
    assert rep["overall_speedup"] is not None and rep["overall_speedup"] < 1e9, (
        f"Unphysical sub-tick speedup from 0.0 ns division: {rep['overall_speedup']}"
    )
