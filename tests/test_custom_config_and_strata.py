from __future__ import annotations

import ast
import importlib.util
import inspect
import math
import random
from pathlib import Path
from typing import Any

import pytest

from leetbench import BenchmarkConfig, Stratum, validators
from leetbench.generators import (
    DEFAULT_STRATA,
    STRATA_GENERATORS,
    gen_binary_tree,
    gen_char_grid,
    gen_dag_edges,
    gen_graph,
    gen_intervals,
    gen_linked_list,
    gen_parens_string,
    gen_rotated_sorted_list,
    gen_string,
    gen_string_list,
    gen_unique_sorted_list,
)
from leetbench.models import ConfigValidationError
from leetbench.runner import compare_solutions, run_benchmark
from leetbench.structures import (
    ListNode,
    linked_list_to_list,
    list_to_linked_list,
    tree_to_list,
    values_equal,
)


def _write_py(tmp_path: Path, name: str, code: str) -> Path:
    path = tmp_path / name
    path.write_text(code, encoding="utf-8")
    return path


# Top-level helpers in tests/test_custom_config_and_strata.py for serialization tests
def top_level_non_tuple_list(n: int, rng: random.Random) -> list[int]:
    return [rng.randint(1, 20) for _ in range(n)]


def top_level_gen_capturing_kwargs(n: int, rng: random.Random, low: Any = None, high: Any = None, nested: Any = None) -> tuple[Any, Any, Any]:
    return (low, high, nested)


def top_level_two_sum_tuple(n: int, rng: random.Random) -> tuple[list[int], int]:
    nums = [1] * n
    nums[0] = 400_000_001
    nums[-1] = 400_000_003
    return (nums, 800_000_004)


def top_level_validate_sum(
    orig_inputs: tuple[list[int]],
    output: Any,
    final_inputs: tuple[list[int]],
) -> bool:
    assert orig_inputs == final_inputs
    return isinstance(output, int) and not isinstance(output, bool) and output == sum(orig_inputs[0])


def top_level_compare_sum(
    orig_inputs: tuple[list[int]],
    out_a: Any,
    final_a: tuple[list[int]],
    out_b: Any,
    final_b: tuple[list[int]],
) -> bool:
    return top_level_validate_sum(orig_inputs, out_a, final_a) and top_level_validate_sum(
        orig_inputs, out_b, final_b
    )


# ---------------------------------------------------------------------------
# BenchmarkConfig & Stratum API + serialization + end-to-end execution
# ---------------------------------------------------------------------------


def test_benchmark_config_from_preset_modifiers_and_non_custom_ref(
    tmp_path: Path,
) -> None:
    base = BenchmarkConfig.from_preset("two-sum")
    assert base.problem_slug == "two-sum"
    assert base.min_n == 2
    assert base.official_max_n == 10_000
    assert base.has_custom_overrides() is False

    narrowed = base.with_sizes([10, 4]).with_strata(["random", "adversarial"])
    assert narrowed.sizes == (4, 10)
    assert [s.name for s in narrowed.strata] == ["random", "adversarial"]
    assert narrowed.has_custom_overrides() is False

    loaded = narrowed.to_loaded_config()
    assert loaded.file_path == "<BenchmarkConfig>"
    assert loaded.sizes == [4, 10]
    assert loaded.strata == ["random", "adversarial"]
    assert loaded.config_ref == {
        "kind": "preset",
        "problem": "two-sum",
        "sizes": [4, 10],
        "strata": ["random", "adversarial"],
    }

    sol = _write_py(
        tmp_path,
        "sol.py",
        """
class Solution:
    def twoSum(self, nums: list[int], target: int) -> list[int]:
        seen = {}
        for i, v in enumerate(nums):
            if target - v in seen:
                return [seen[target - v], i]
            seen[v] = i
        return []
""",
    )
    res = run_benchmark(sol, narrowed, samples=3, warmup=1, profile=False)
    assert res.validation_passed is True
    assert res.config.file_path == "<preset:two-sum>"
    assert res.config.config_ref is not None
    assert res.config.config_ref["kind"] == "preset"
    assert res.config.problem_id == 1
    assert res.config.problem_slug == "two-sum"


def test_benchmark_config_from_strata_non_tuple_wrapping_and_file_backed_run_compare(
    tmp_path: Path,
) -> None:
    ext_mod = _write_py(
        tmp_path,
        "ext_gens.py",
        """
import random

def ext_gen_list(n: int, rng: random.Random) -> list[int]:
    return [rng.randint(-10, 10) for _ in range(n)]
""",
    )
    spec = importlib.util.spec_from_file_location("ext_gens_test_mod", ext_mod)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules["ext_gens_test_mod"] = mod
    try:
        spec.loader.exec_module(mod)
        cfg = BenchmarkConfig.from_strata(
            [
                Stratum("from_test_file", top_level_non_tuple_list),
                Stratum("from_ext_file", mod.ext_gen_list),
                Stratum("from_key", "list.sorted", kwargs={"low": 5, "high": 15}),
            ],
            sizes=[12, 6],
            input_type="integer_list",
            validate=top_level_validate_sum,
            compare_outputs=top_level_compare_sum,
        )
        assert cfg.sizes == (6, 12)

        # In-memory generate auto-wraps non-tuple returns
        for st in ("from_test_file", "from_ext_file", "from_key"):
            out = cfg.generate(6, random.Random(1), st)
            assert isinstance(out, tuple) and len(out) == 1
            assert isinstance(out[0], list) and len(out[0]) == 6
        key_vals = cfg.generate(6, random.Random(1), "from_key")[0]
        assert all(5 <= x <= 15 for x in key_vals)
        assert key_vals == sorted(key_vals)

        cfg_py_path = cfg.write_config(tmp_path / "exported_cfg.py", overwrite=True)
        assert cfg_py_path.is_file()
        with pytest.raises(FileExistsError):
            cfg.write_config(cfg_py_path, overwrite=False)

        sol_a = _write_py(
            tmp_path,
            "sol_a.py",
            """
class Solution:
    def sumAll(self, nums: list[int]) -> int:
        return sum(nums)
""",
        )
        sol_b = _write_py(
            tmp_path,
            "sol_b.py",
            """
class Solution:
    def sumAll(self, nums: list[int]) -> int:
        acc = 0
        for x in nums:
            acc += x
        return acc
""",
        )

        run_res = run_benchmark(sol_a, cfg, samples=3, warmup=1, profile=False)
        assert run_res.validation_passed is True
        assert run_res.config.file_path == "<BenchmarkConfig>"
        assert run_res.config.config_ref is None
        assert "_generated_config.py" not in run_res.config.file_path

        cmp_res = compare_solutions(
            sol_a, sol_b, cfg, samples=3, warmup=1, profile=False
        )
        assert cmp_res.differential.passed is True
        assert cmp_res.config.file_path == "<BenchmarkConfig>"
        assert cmp_res.config.config_ref is None
    finally:
        sys.modules.pop("ext_gens_test_mod", None)


def test_benchmark_config_preset_with_custom_stratum_override_and_standalone(
    tmp_path: Path,
) -> None:
    cfg = BenchmarkConfig.from_preset("two-sum").with_strata(
        [
            "random",
            Stratum("planted", top_level_two_sum_tuple),
        ]
    ).with_sizes([4, 8])
    assert cfg.has_custom_overrides() is True

    thin_py = cfg.to_config_py(standalone=False)
    assert "from leetbench.problems import get_problem" in thin_py
    assert "elif stratum in ['random']:" in thin_py

    standalone_py = cfg.to_config_py(standalone=True)
    assert "leetbench.problems" not in standalone_py
    compile(standalone_py, "<standalone_mixed>", "exec")

    sol = _write_py(
        tmp_path,
        "sol.py",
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
    res = run_benchmark(sol, cfg, samples=3, warmup=1, profile=False)
    assert res.validation_passed is True
    assert res.config.strata == ["random", "planted"]
    assert res.config.file_path == "<BenchmarkConfig>"
    assert res.config.config_ref is None


def test_benchmark_config_non_serializable_lambda_and_closure_raise(
    tmp_path: Path,
) -> None:
    def local_gen(n: int, rng: random.Random) -> tuple[list[int]]:
        return ([1] * n,)

    def local_validate(inputs: tuple[list[int]], output: Any) -> bool:
        return True

    cfg_lambda = BenchmarkConfig.from_strata({"lam": lambda n, rng: ([1] * n,)})
    with pytest.raises(ConfigValidationError, match="lambdas, local closures"):
        cfg_lambda.to_config_py()

    cfg_closure = BenchmarkConfig.from_strata({"loc": local_gen})
    with pytest.raises(ConfigValidationError, match="lambdas, local closures"):
        cfg_closure.to_config_py()

    cfg_val_closure = BenchmarkConfig.from_strata(
        ["list.random"], validate=local_validate
    )
    with pytest.raises(ConfigValidationError, match="lambdas, local closures"):
        cfg_val_closure.to_config_py()

    sol = _write_py(
        tmp_path,
        "sol.py",
        """
class Solution:
    def solve(self, nums: list[int]) -> int:
        return len(nums)
""",
    )
    with pytest.raises(ConfigValidationError):
        run_benchmark(sol, cfg_lambda, samples=2, warmup=1, profile=False)


def test_stratum_and_benchmark_config_validation_errors() -> None:
    with pytest.raises(ConfigValidationError):
        Stratum("")
    with pytest.raises(ConfigValidationError):
        Stratum("bad", generator="does.not.exist")
    with pytest.raises(ConfigValidationError):
        Stratum("bad_arity", generator=lambda n: n)  # type: ignore[arg-type]
    with pytest.raises(ConfigValidationError):
        Stratum("bad_kw_key", generator="list.random", kwargs={"not-id": 1})
    with pytest.raises(ConfigValidationError):
        Stratum("bad_kw_val", generator="list.random", kwargs={"x": object()})
    with pytest.raises(ConfigValidationError, match="reserved"):
        Stratum("bad_kw_n", generator="list.random", kwargs={"n": 1})
    with pytest.raises(ConfigValidationError, match="reserved"):
        Stratum("bad_kw_rng", generator="list.random", kwargs={"rng": 1})

    with pytest.raises(ConfigValidationError):
        BenchmarkConfig.from_strata([])
    with pytest.raises(ConfigValidationError):
        BenchmarkConfig.from_strata("list.random")  # type: ignore[arg-type]
    with pytest.raises(ConfigValidationError):
        BenchmarkConfig.from_strata(["list.random", "list.random"])
    with pytest.raises(ConfigValidationError):
        BenchmarkConfig.from_strata(["unknown_stratum"])

    preset_cfg = BenchmarkConfig.from_preset("two-sum")
    with pytest.raises(ConfigValidationError):
        preset_cfg.with_sizes([1])  # below min_n=2
    with pytest.raises(ConfigValidationError):
        preset_cfg.with_sizes([0, 2])
    with pytest.raises(ConfigValidationError):
        preset_cfg.with_sizes([True, 2])  # type: ignore[list-item]
    with pytest.raises(ConfigValidationError):
        preset_cfg.with_sizes([4, 4])
    with pytest.raises(ConfigValidationError):
        preset_cfg.with_validate(lambda x: True)  # type: ignore[arg-type]
    with pytest.raises(ConfigValidationError):
        preset_cfg.with_compare_outputs(lambda a, b: True)  # type: ignore[arg-type]


def test_benchmark_config_non_finite_kwargs_serialize_and_roundtrip(tmp_path: Path) -> None:
    from leetbench.discovery import load_config

    cfg = BenchmarkConfig.from_strata(
        [
            Stratum(
                "cap",
                top_level_gen_capturing_kwargs,
                kwargs={
                    "low": float("-inf"),
                    "high": float("inf"),
                    "nested": {
                        "v": [float("nan"), (float("inf"),)],
                        "s": {float("-inf")},
                        "t": (1,),
                    },
                },
            )
        ],
        sizes=[4],
    )
    src = cfg.to_config_py()
    assert "float('inf')" in src and "float('-inf')" in src and "float('nan')" in src
    loaded = load_config(_write_py(tmp_path, "gen_cfg.py", src))
    low, high, nested = loaded.generate_fn(3, random.Random(1), "cap")
    assert low == float("-inf") and high == float("inf")
    assert math.isnan(nested["v"][0]) and nested["v"][1] == (float("inf"),)
    assert nested["s"] == {float("-inf")} and nested["t"] == (1,)


# ---------------------------------------------------------------------------
# New generators.py helpers, bounds, STRATA_GENERATORS, & gen_graph cleanup
# ---------------------------------------------------------------------------


def test_gen_graph_dead_branch_removed() -> None:
    src = inspect.getsource(gen_graph)
    tree = ast.parse(src)
    pass_nodes = [node for node in ast.walk(tree) if isinstance(node, ast.Pass)]
    assert pass_nodes == [], "Dead `pass` branch still exists in gen_graph"


@pytest.mark.parametrize("stratum", DEFAULT_STRATA)
def test_new_generators_determinism_and_invariants(stratum: str) -> None:
    n = 24
    u1 = gen_unique_sorted_list(n, random.Random(5), stratum, low=-50, high=50)
    u2 = gen_unique_sorted_list(n, random.Random(5), stratum, low=-50, high=50)
    assert u1 == u2
    assert len(u1) == n
    assert all(-50 <= x <= 50 and u1[i] < u1[i + 1] for i, x in enumerate(u1[:-1]))

    r1 = gen_rotated_sorted_list(n, random.Random(5), stratum, low=-50, high=50)
    assert r1 == gen_rotated_sorted_list(n, random.Random(5), stratum, low=-50, high=50)
    assert len(r1) == n and len(set(r1)) == n
    drops = sum(1 for i in range(n) if r1[i] > r1[(i + 1) % n])
    assert drops <= 1

    s1 = gen_string(n, random.Random(5), stratum, alphabet="xyz")
    assert s1 == gen_string(n, random.Random(5), stratum, alphabet="xyz")
    assert len(s1) == n and all(ch in "xyz" for ch in s1)

    sl1 = gen_string_list(n, random.Random(5), stratum, word_len=4, alphabet="ab")
    assert sl1 == gen_string_list(n, random.Random(5), stratum, word_len=4, alphabet="ab")
    assert len(sl1) == n and all(len(w) == 4 and set(w) <= {"a", "b"} for w in sl1)

    ps1 = gen_parens_string(n, random.Random(5), stratum)
    assert ps1 == gen_parens_string(n, random.Random(5), stratum)
    assert len(ps1) == n and all(ch in "()[]{}" for ch in ps1)

    iv1 = gen_intervals(n, random.Random(5), stratum, low=0, high=100)
    assert iv1 == gen_intervals(n, random.Random(5), stratum, low=0, high=100)
    assert len(iv1) == n and all(0 <= a <= b <= 100 for a, b in iv1)

    dag = gen_dag_edges(n, random.Random(5), stratum, edge_factor=2, max_edges=20)
    assert dag == gen_dag_edges(n, random.Random(5), stratum, edge_factor=2, max_edges=20)
    assert len(dag) <= 20
    assert all(0 <= c < n and 0 <= p < n and c != p for c, p in dag)

    grid = gen_char_grid(100_000, random.Random(5), stratum, max_dim=300)
    assert 1 <= len(grid) <= 300
    assert 1 <= len(grid[0]) <= 300
    assert all(cell in ("0", "1") for row in grid for cell in row)

    head = gen_linked_list(10, random.Random(5), stratum, low=-50, high=-10)
    ll_vals = linked_list_to_list(head)
    assert len(ll_vals) == 10 and all(-50 <= v <= -10 for v in ll_vals)

    tree = gen_binary_tree(10, random.Random(5), stratum, low=-50, high=-10)
    t_vals = [v for v in tree_to_list(tree) if v is not None]
    assert len(t_vals) == 10 and all(-50 <= v <= -10 for v in t_vals)


def test_strata_generators_registry_all_entries() -> None:
    expected_keys = {
        "list.random",
        "list.sorted",
        "list.reverse_sorted",
        "list.repeated",
        "list.degenerate",
        "list.adversarial",
        "linked_list.random",
        "linked_list.cycle",
        "binary_tree.random",
        "binary_tree.skewed",
        "bst.random",
        "bst.skewed",
        "graph.random",
        "graph.dag",
        "matrix.random",
        "intervals.random",
        "string.lowercase",
        "string.parens",
        "char_grid.random",
    }
    assert expected_keys <= set(STRATA_GENERATORS.keys())
    for key in expected_keys:
        fn = STRATA_GENERATORS[key]
        out1 = fn(10, random.Random(9))
        out2 = fn(10, random.Random(9))
        assert values_equal(out1, out2), f"STRATA_GENERATORS[{key!r}] not deterministic"


# ---------------------------------------------------------------------------
# validators.py helpers & cycle ValueError handling
# ---------------------------------------------------------------------------


def test_validators_helpers_and_cycle_handling() -> None:
    assert validators.is_strict_int(1) is True
    assert validators.is_strict_int(True) is False
    assert validators.is_int_list([1, 2, -3]) is True
    assert validators.is_int_list([1, True]) is False

    assert validators.compare_unordered_elements((), [1, 2, 1], [1, 1, 2]) is True
    assert validators.compare_unordered_elements((), [1, 2], [1, 3]) is False
    assert (
        validators.compare_unordered_lists_of_lists(
            (), [["eat", "tea"], ["tan"]], [["tan"], ["tea", "eat"]]
        )
        is True
    )
    assert (
        validators.compare_unordered_lists_of_lists(
            (), [["a", "b"]], [["a", "c"]]
        )
        is False
    )

    # Cycle ValueError handling in #21 and #206 validators
    cyc = ListNode(1)
    cyc.next = cyc
    l1 = list_to_linked_list([1, 2])
    l2 = list_to_linked_list([3])
    assert validators.validate_merge_two_sorted_lists((l1, l2), cyc, (l1, l2)) is False
    assert validators.validate_reverse_linked_list((l1,), cyc, (l1,)) is False

    # Bool rejected in two_sum & move_zeroes & in-place prefix
    assert validators.validate_two_sum(([1, 2, 3], 3), [False, True]) is False
    assert validators.validate_in_place_unique_prefix(([1, 1, 2],), 2, ([1, 2, 2],)) is True
    assert validators.validate_in_place_unique_prefix(([1, 1, 2],), True, ([1, 2, 2],)) is False
    assert validators.validate_move_zeroes(([0, 1, 0, 3],), None, ([1, 3, 0, 0],)) is True
    assert validators.validate_move_zeroes(([0, 1, 0, 3],), [1, 3, 0, 0], ([1, 3, 0, 0],)) is False
