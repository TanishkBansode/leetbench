from __future__ import annotations

import math
from pathlib import Path

import pytest

from leetbench.analysis import (
    OPCODE_NOTE,
    SCALING_DISCLAIMER,
    _fit_growth_model,
    analyze_ast,
    fit_complexity,
    fit_opcode_scaling,
)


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
    # Over [100, 200, 400, 800], N * log2(N)^0.22 yields a close tie between O(N log N) and O(N) under k=2 BIC.
    sizes = [100, 200, 400, 800]
    pts = [(n, float(n) * (math.log2(n) ** 0.22) * 100.0) for n in sizes]
    res = fit_complexity(pts)
    assert res.is_inconclusive is True
    assert res.classification == "inconclusive"
    assert "Ambiguous" in res.reason
    assert res.disclaimer == SCALING_DISCLAIMER


def test_regression_clamped_intercept_bic_charges_k_2() -> None:
    # Choose y where unconstrained OLS has b < 0, triggering clamp to b = 0.0.
    x = [100.0, 200.0, 400.0, 800.0]
    y = [950.0, 2000.0, 4000.0, 8050.0]
    m = len(y)
    mean_y = sum(y) / m
    ss_tot = sum((yi - mean_y) ** 2 for yi in y)
    fit = _fit_growth_model("O(N)", x, y, mean_y, ss_tot, allow=True)
    assert fit.valid is True
    assert fit.b_coeff == 0.0
    mse = sum((yi - fit.a_coeff * xi) ** 2 for xi, yi in zip(x, y)) / m
    expected_bic_k2 = m * math.log(max(mse, 1e-18)) + 2 * math.log(m)
    expected_bic_k1 = m * math.log(max(mse, 1e-18)) + 1 * math.log(m)
    assert math.isclose(fit.bic, expected_bic_k2, rel_tol=1e-9, abs_tol=1e-9)
    assert not math.isclose(fit.bic, expected_bic_k1, rel_tol=1e-6, abs_tol=1e-6)

    # Also verify via fit_complexity that an O(N) curve whose runner-up is clamped has k=2 BIC.
    res = fit_complexity(list(zip([int(v) for v in x], y)))
    assert res.best_fit is not None
    assert res.best_fit.complexity == "O(N)"
    assert res.best_fit.b_coeff == 0.0
    assert math.isclose(res.best_fit.bic, expected_bic_k2, rel_tol=1e-9, abs_tol=1e-9)


def test_regression_o1_outright_win_omits_runner_up() -> None:
    pts = [(100, 2500.0), (400, 2520.0), (1600, 2490.0), (6400, 2510.0)]
    res = fit_complexity(pts, stratum="o1_flat")
    assert res.is_inconclusive is False
    assert res.classification == "O(1)"
    assert res.best_fit is not None
    assert res.best_fit.complexity == "O(1)"
    assert res.runner_up is None


def test_regression_o1_sub_200ns_drift_not_vetoed_by_strong_growth() -> None:
    # Real O(1) batched timings (e.g. nums[0]) can drift by ~8.5 ns across sizes due to cache
    # pressure (growth_ratio=1.23 <= 1.30, O(1) NRMSE=0.081 <= 0.12, span=8.5 ns < 200 ns).
    # Sub-200 ns drift must classify as O(1) rather than letting strong_growth veto O(1)
    # and fall into the span_ns < 200 ns inconclusive guard.
    pts = [(20, 36.29), (80, 37.68), (320, 40.28), (1280, 44.76)]
    res = fit_complexity(pts, stratum="o1_cache_drift")
    assert res.is_inconclusive is False
    assert res.classification == "O(1)"
    assert res.runner_up is None


def test_regression_bootstrap_scaling_uncertainty_and_tight_stability() -> None:
    sizes = [100, 200, 400, 800]

    # Unstable overlapping distribution at largest size: 6 samples at O(N) (80_000) and
    # 5 samples shifted slightly upward (100_000), so bootstrap flips between O(N) and O(N log N).
    unstable_samples = [
        [float(n) * 100.0] * 5 for n in sizes[:-1]
    ] + [[80_000.0] * 6 + [100_000.0] * 5]
    unstable_points = [(n, float(n) * 100.0) for n in sizes]
    res_unstable = fit_complexity(
        unstable_points,
        stratum="unstable",
        raw_samples_ns=unstable_samples,
        bootstrap_iterations=300,
        bootstrap_seed=42,
    )
    assert res_unstable.is_inconclusive is True
    assert res_unstable.classification == "inconclusive"
    assert res_unstable.bootstrap_support is not None
    assert res_unstable.bootstrap_support < 0.75
    assert res_unstable.bootstrap_distribution is not None
    assert "O(N)" in res_unstable.reason
    assert "O(N log N)" in res_unstable.reason

    # Tight clean per-size distributions retain concrete classification and high support.
    tight_samples = [
        [float(n) * 100.0 + 500.0 + delta for delta in (-20.0, -10.0, 0.0, 10.0, 20.0)]
        for n in sizes
    ]
    tight_points = [(n, float(n) * 100.0 + 500.0) for n in sizes]
    res_tight = fit_complexity(
        tight_points,
        stratum="tight",
        raw_samples_ns=tight_samples,
        bootstrap_iterations=300,
        bootstrap_seed=42,
    )
    assert res_tight.is_inconclusive is False
    assert res_tight.classification == "O(N)"
    assert res_tight.bootstrap_support is not None
    assert res_tight.bootstrap_support >= 0.75


def test_fit_opcode_scaling_constant_and_linear() -> None:
    # Constant small Python opcode count (e.g. sum(nums)) without hitting 200 ns span guard.
    res_const = fit_opcode_scaling(
        [(10, 4), (100, 4), (1000, 4), (10000, 4)],
        stratum="random",
    )
    assert res_const.is_inconclusive is False
    assert res_const.classification == "O(1)"
    assert res_const.runner_up is None
    assert res_const.disclaimer == OPCODE_NOTE

    # Linear opcode loop
    res_lin = fit_opcode_scaling(
        [(100, 505), (400, 2005), (1600, 8005), (6400, 32005)],
        stratum="random",
    )
    assert res_lin.is_inconclusive is False
    assert res_lin.classification == "O(N)"
    assert res_lin.disclaimer == OPCODE_NOTE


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


def test_fit_complexity_applies_iqr_guard_when_bootstrap_is_skipped() -> None:
    pts = [(100, 1000.0), (200, 2000.0), (400, 4000.0), (800, 8000.0)]
    noisy_iqrs = [600.0, 1200.0, 2400.0, 4800.0]

    # < 3 raw samples per size skips bootstrap -> IQR noise guard must still fire
    res_small = fit_complexity(
        pts,
        iqrs_ns=noisy_iqrs,
        raw_samples_ns=[[900.0, 1100.0]] * 4,
    )
    assert res_small.is_inconclusive is True
    assert "noise" in res_small.reason.lower()

    # bootstrap_iterations=0 skips bootstrap -> IQR noise guard must still fire
    res_noboot = fit_complexity(
        pts,
        iqrs_ns=noisy_iqrs,
        raw_samples_ns=[[900.0, 1000.0, 1100.0]] * 4,
        bootstrap_iterations=0,
    )
    assert res_noboot.is_inconclusive is True
    assert "noise" in res_noboot.reason.lower()

