from __future__ import annotations

import math
from pathlib import Path

import pytest

from leetbench.analysis import SCALING_DISCLAIMER, analyze_ast, fit_complexity


def _write_py(tmp_path: Path, name: str, code: str) -> Path:
    path = tmp_path / name
    path.write_text(code, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Complexity model fitting (all 7 classes + inconclusive conditions)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expected_label", "sizes", "fn"),
    [
        ("O(1)", [100, 400, 1600, 6400, 25600], lambda n: 2500.0),
        (
            "O(log N)",
            [16, 256, 4096, 65536, 1048576],
            lambda n: 500.0 * math.log2(n) + 100.0,
        ),
        (
            "O(sqrt N)",
            [100, 400, 1600, 6400, 25600],
            lambda n: 200.0 * math.sqrt(n) + 50.0,
        ),
        (
            "O(N)",
            [100, 400, 1600, 6400, 25600],
            lambda n: 50.0 * n + 100.0,
        ),
        (
            "O(N log N)",
            [100, 1000, 10000, 100000, 1000000],
            lambda n: 20.0 * n * math.log2(n) + 500.0,
        ),
        (
            "O(N^2)",
            [100, 200, 400, 800, 1600],
            lambda n: 3.0 * (n**2) + 100.0,
        ),
        (
            "O(N^3)",
            [10, 20, 40, 80, 160],
            lambda n: 2.0 * (n**3) + 50.0,
        ),
    ],
)
def test_fit_complexity_all_seven_models(
    expected_label: str, sizes: list[int], fn
) -> None:
    # Deliberately pass unsorted points to verify internal sorting
    points = [(n, fn(n)) for n in reversed(sizes)]
    result = fit_complexity(points, stratum="synthetic")
    assert result.is_inconclusive is False
    assert result.classification == expected_label
    assert result.sizes_used == sorted(sizes)
    assert result.disclaimer == SCALING_DISCLAIMER
    assert result.best_fit is not None
    assert result.best_fit.complexity == expected_label


def test_fit_complexity_log_n_narrow_sizes_not_misclassified_as_o1() -> None:
    """O(log N) over [1000, 2000, 4000, 8000] must NOT be misclassified as O(1)."""
    sizes = [1000, 2000, 4000, 8000]
    points = [(n, 100.0 * math.log2(n) + 20.0) for n in sizes]
    result = fit_complexity(points, stratum="log_narrow")
    assert result.classification != "O(1)"
    assert result.best_fit is not None
    assert result.best_fit.complexity == "O(log N)"
    assert result.disclaimer == SCALING_DISCLAIMER


def test_fit_complexity_inconclusive_preconditions() -> None:
    # 1. Empty points
    res_empty = fit_complexity([])
    assert res_empty.is_inconclusive is True
    assert res_empty.classification == "inconclusive"
    assert res_empty.disclaimer == SCALING_DISCLAIMER

    # 2. Fewer than 4 distinct sizes
    res_few = fit_complexity([(100, 1000.0), (400, 4000.0), (1600, 16000.0)])
    assert res_few.is_inconclusive is True
    assert res_few.classification == "inconclusive"

    # 3. Dynamic range < 4x
    res_narrow = fit_complexity(
        [(100, 1000.0), (150, 1500.0), (200, 2000.0), (300, 3000.0)]
    )
    assert res_narrow.is_inconclusive is True
    assert res_narrow.classification == "inconclusive"

    # 4. Mean <= 0
    res_zero = fit_complexity([(10, 0.0), (20, 0.0), (40, 0.0), (80, 0.0)])
    assert res_zero.is_inconclusive is True
    assert res_zero.classification == "inconclusive"

    # 5. High IQR noise ratio (> 0.35)
    pts = [(100, 1000.0), (400, 4000.0), (1600, 16000.0), (6400, 64000.0)]
    iqrs = [500.0, 2000.0, 8000.0, 30000.0]  # ratio ~ 0.50
    res_noisy_iqr = fit_complexity(pts, iqrs_ns=iqrs)
    assert res_noisy_iqr.is_inconclusive is True
    assert res_noisy_iqr.classification == "inconclusive"

    # 6. Non-monotonic / poor R^2 / NRMSE data
    res_bad_fit = fit_complexity(
        [(100, 5000.0), (400, 1000.0), (1600, 9000.0), (6400, 2000.0)]
    )
    assert res_bad_fit.is_inconclusive is True
    assert res_bad_fit.classification == "inconclusive"
    assert res_bad_fit.disclaimer == SCALING_DISCLAIMER


def test_fit_complexity_ambiguous_n_vs_nlogn_inconclusive() -> None:
    # Over [100, 200, 400, 800], N * log2(N)^0.3 yields a close tie between O(N log N) and O(N).
    sizes = [100, 200, 400, 800]
    pts = [(n, float(n) * (math.log2(n) ** 0.3) * 100.0) for n in sizes]
    res = fit_complexity(pts)
    assert res.is_inconclusive is True
    assert res.classification == "inconclusive"
    assert "Ambiguous" in res.reason
    assert res.disclaimer == SCALING_DISCLAIMER


def test_fit_complexity_sub_microsecond_quantization_guard() -> None:
    # Sub-microsecond timer quantization artifacts (span < 200 ns, non-flat) -> inconclusive
    res_q1 = fit_complexity([(10, 42.0), (100, 42.0), (1000, 42.0), (10000, 83.0)])
    assert res_q1.is_inconclusive is True
    assert res_q1.classification == "inconclusive"
    assert res_q1.disclaimer == SCALING_DISCLAIMER

    res_q2 = fit_complexity([(10, 125.0), (100, 125.0), (1000, 166.0), (10000, 208.0)])
    assert res_q2.is_inconclusive is True
    assert res_q2.classification == "inconclusive"
    assert res_q2.disclaimer == SCALING_DISCLAIMER

    # Flat sub-microsecond O(1) still classifies as O(1)
    res_flat = fit_complexity([(10, 100.0), (100, 105.0), (1000, 100.0), (10000, 110.0)])
    assert res_flat.is_inconclusive is False
    assert res_flat.classification == "O(1)"
    assert res_flat.disclaimer == SCALING_DISCLAIMER


# ---------------------------------------------------------------------------
# Static AST Analyzer
# ---------------------------------------------------------------------------


def test_analyze_ast_triggers_all_warning_codes(tmp_path: Path) -> None:
    sol_path = _write_py(
        tmp_path,
        "pitfalls.py",
        """
import copy

class Solution:
    def helper_outside(self, arr: list[int]) -> int:
        return arr.pop(0)  # info outside loop

    def buggy(self, arr: list[int], target: int) -> int:
        for i in range(len(arr)):
            x = arr.pop(0)                 # LOOP_POP_ZERO (warning)
            sub = arr[1:3]                 # LOOP_SLICE (warning)
            if target in arr:              # LOOP_LINEAR_MEMBERSHIP (warning)
                pass
            s1 = sorted(arr)               # LOOP_REPEATED_SORT (warning)
            arr.sort()                     # LOOP_REPEATED_SORT (warning)
            c1 = arr[:]                    # LOOP_COPY ONLY (no duplicate LOOP_SLICE)
            c2 = copy.copy(arr)            # LOOP_COPY
            c3 = copy.deepcopy(arr)        # LOOP_COPY
            c4 = arr.copy()                # LOOP_COPY
            c5 = list(arr)                 # LOOP_COPY
            alloc1 = [v for v in arr]      # LOOP_ALLOCATION
            alloc2 = [0] * 10              # LOOP_ALLOCATION
        return 0

    def recurse(self, arr: list[int]) -> int:
        if not arr:
            return 0
        return arr[0] + self.recurse(arr[1:])  # RECURSIVE_SLICE
""",
    )
    warnings = analyze_ast(sol_path)
    codes = [w.code for w in warnings]

    assert "LOOP_POP_ZERO" in codes
    pop_warnings = [w for w in warnings if w.code == "LOOP_POP_ZERO"]
    assert any(w.severity == "info" for w in pop_warnings)
    assert any(w.severity == "warning" for w in pop_warnings)

    assert "LOOP_SLICE" in codes
    assert "LOOP_LINEAR_MEMBERSHIP" in codes
    assert codes.count("LOOP_REPEATED_SORT") == 2
    # c1..c5 => 5 LOOP_COPY warnings
    assert codes.count("LOOP_COPY") == 5
    # Only arr[1:3] inside loop should emit LOOP_SLICE, NOT arr[:]
    slice_warnings = [w for w in warnings if w.code == "LOOP_SLICE"]
    assert len(slice_warnings) == 1
    assert "1:3" in slice_warnings[0].symbol

    assert "RECURSIVE_SLICE" in codes
    assert codes.count("LOOP_ALLOCATION") >= 2


def test_analyze_ast_no_false_positives_for_hash_membership_or_range(
    tmp_path: Path,
) -> None:
    sol_path = _write_py(
        tmp_path,
        "clean_hash.py",
        """
from collections import Counter, defaultdict

class Solution:
    def check(self, nums: list[int], allowed: set[int], lookup: dict[int, int]) -> int:
        seen_set = set(nums)
        seen_lit = {1, 2, 3}
        seen_comp = {x for x in nums}
        seen_dict = {x: True for x in nums}
        counts = Counter(nums)
        dd = defaultdict(int)
        alias = seen_set.copy()
        hits = 0
        for i in range(len(nums)):
            if i in range(10):
                hits += 1
            if i in {4, 5, 6}:
                hits += 1
            if i in {"a": 1}:
                hits += 1
            if i in allowed:
                hits += 1
            if i in lookup:
                hits += 1
            if i in seen_set:
                hits += 1
            if i in seen_lit:
                hits += 1
            if i in seen_comp:
                hits += 1
            if i in seen_dict:
                hits += 1
            if i in counts:
                hits += 1
            if i in dd:
                hits += 1
            if i in alias:
                hits += 1
            if i in seen_dict.keys():
                hits += 1
        return hits
""",
    )
    warnings = analyze_ast(sol_path)
    linear_membership = [w for w in warnings if w.code == "LOOP_LINEAR_MEMBERSHIP"]
    assert linear_membership == []
