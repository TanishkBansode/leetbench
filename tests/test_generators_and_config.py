from __future__ import annotations

import random
from pathlib import Path

import pytest

from leetbench.discovery import (
    DEFAULT_ADAPTIVE_SIZES,
    discover_config,
    load_config,
    load_solution,
    validate_generator_compatibility,
)
from leetbench.generators import (
    DEFAULT_STRATA,
    gen_binary_tree,
    gen_bst,
    gen_graph,
    gen_linked_list,
    gen_list,
    gen_matrix,
    supported_strata,
    validate_stratum,
)
from leetbench.models import ConfigValidationError
from leetbench.structures import (
    linked_list_has_cycle,
    linked_list_to_list,
    tree_to_list,
    values_equal,
)


def _write_py(tmp_path: Path, name: str, code: str) -> Path:
    path = tmp_path / name
    path.write_text(code, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Reproducibility across runs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stratum", DEFAULT_STRATA)
@pytest.mark.parametrize("n", [0, 1, 2, 25])
def test_generators_reproducible_same_seed(stratum: str, n: int) -> None:
    seed = 12345
    assert gen_list(n, random.Random(seed), stratum) == gen_list(
        n, random.Random(seed), stratum
    )
    assert values_equal(
        gen_linked_list(n, random.Random(seed), stratum),
        gen_linked_list(n, random.Random(seed), stratum),
    )
    assert values_equal(
        gen_binary_tree(n, random.Random(seed), stratum),
        gen_binary_tree(n, random.Random(seed), stratum),
    )
    assert values_equal(
        gen_bst(n, random.Random(seed), stratum),
        gen_bst(n, random.Random(seed), stratum),
    )
    assert gen_graph(n, random.Random(seed), stratum) == gen_graph(
        n, random.Random(seed), stratum
    )
    assert gen_matrix(n, random.Random(seed), stratum) == gen_matrix(
        n, random.Random(seed), stratum
    )


def test_generators_different_seeds_diverge_on_random() -> None:
    assert gen_list(50, random.Random(1), "random") != gen_list(
        50, random.Random(2), "random"
    )
    assert gen_graph(30, random.Random(1), "random") != gen_graph(
        30, random.Random(2), "random"
    )


# ---------------------------------------------------------------------------
# Structural validity across all 6 strata (including n = 0, 1, 2)
# ---------------------------------------------------------------------------


def test_supported_and_validate_stratum() -> None:
    assert supported_strata() == DEFAULT_STRATA
    assert len(DEFAULT_STRATA) == 6
    for s in DEFAULT_STRATA:
        assert validate_stratum(s) == s
    with pytest.raises(ValueError):
        validate_stratum("unknown_stratum")


@pytest.mark.parametrize("n", [0, 1, 2, 16])
@pytest.mark.parametrize("stratum", DEFAULT_STRATA)
def test_gen_list_strata_valid(n: int, stratum: str) -> None:
    res = gen_list(n, random.Random(42), stratum, low=5, high=50)
    assert len(res) == n
    assert all(5 <= x <= 50 for x in res)
    if stratum == "sorted":
        assert res == sorted(res)
    elif stratum == "reverse_sorted":
        assert res == sorted(res, reverse=True)
    elif stratum == "degenerate":
        assert res == [5] * n
    elif stratum == "repeated" and n >= 8:
        assert len(set(res)) <= 5
    elif stratum == "adversarial" and n >= 2:
        assert res[0] >= res[1]


@pytest.mark.parametrize("n", [0, 1, 2, 12])
@pytest.mark.parametrize("stratum", DEFAULT_STRATA)
def test_gen_linked_list_strata_valid(n: int, stratum: str) -> None:
    head = gen_linked_list(n, random.Random(7), stratum, cycle=False)
    assert linked_list_has_cycle(head) is False
    vals = linked_list_to_list(head)
    assert len(vals) == n

    if n > 0:
        cyc = gen_linked_list(n, random.Random(7), stratum, cycle=True)
        assert linked_list_has_cycle(cyc) is True


@pytest.mark.parametrize("n", [0, 1, 2, 15])
@pytest.mark.parametrize("stratum", DEFAULT_STRATA)
def test_gen_binary_tree_and_bst_strata_valid(n: int, stratum: str) -> None:
    bt = gen_binary_tree(n, random.Random(11), stratum)
    bt_vals = [v for v in tree_to_list(bt) if v is not None]
    assert len(bt_vals) == n

    bst = gen_bst(n, random.Random(11), stratum)
    bst_vals = [v for v in tree_to_list(bst) if v is not None]
    assert len(bst_vals) == n

    # Verify BST ordering invariant via iterative inorder traversal
    inorder: list[int] = []
    stack = []
    curr = bst
    while curr is not None or stack:
        while curr is not None:
            stack.append(curr)
            curr = curr.left
        curr = stack.pop()
        inorder.append(curr.val)
        curr = curr.right
    assert inorder == sorted(inorder)


@pytest.mark.parametrize("n", [0, 1, 2, 12])
@pytest.mark.parametrize("stratum", DEFAULT_STRATA)
def test_gen_graph_strata_valid(n: int, stratum: str) -> None:
    adj = gen_graph(n, random.Random(9), stratum)
    assert len(adj) == n
    for u, nbrs in enumerate(adj):
        for v in nbrs:
            assert 0 <= v < n
            assert v != u
    if stratum == "degenerate":
        assert all(len(nbrs) == 0 for nbrs in adj)
    elif stratum in ("sorted", "reverse_sorted") and n >= 2:
        edge_count = sum(len(nbrs) for nbrs in adj) // 2
        assert edge_count == n - 1
    elif stratum == "repeated" and n >= 2:
        assert len(adj[0]) == n - 1


@pytest.mark.parametrize("n", [0, 1, 2, 16])
@pytest.mark.parametrize("stratum", DEFAULT_STRATA)
def test_gen_matrix_strata_valid(n: int, stratum: str) -> None:
    mat = gen_matrix(n, random.Random(3), stratum)
    if n == 0:
        assert mat == []
        return
    assert len(mat) >= 1
    row_len = len(mat[0])
    assert row_len >= 1
    assert all(len(row) == row_len for row in mat)
    if stratum == "degenerate":
        assert len(mat) == 1
        assert len(mat[0]) == n


# ---------------------------------------------------------------------------
# Config validation errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "config_body",
    [
        "SIZES = 123\ndef generate(n, rng): return ([],)",  # non-list SIZES
        "SIZES = []\ndef generate(n, rng): return ([],)",  # empty SIZES
        "SIZES = [True, 10]\ndef generate(n, rng): return ([],)",  # bool in SIZES
        "SIZES = [10.5]\ndef generate(n, rng): return ([],)",  # float in SIZES
        "SIZES = [0, 10]\ndef generate(n, rng): return ([],)",  # <= 0
        "SIZES = [-5, 10]\ndef generate(n, rng): return ([],)",  # negative
        "SIZES = [10, 10]\ndef generate(n, rng): return ([],)",  # duplicate
        "SIZES = [10, 20]",  # missing generate
        "SIZES = [10]\ngenerate = 123",  # non-callable generate
        "SIZES = [10]\ndef generate(n): return ([],)",  # too few args
        "SIZES = [10]\ndef generate(a, b, c, d): return ([],)",  # too many required args
        "SIZES = [10]\ndef generate(n, rng, *, s): return ([],)",  # req kw-only
        "SIZES = [10]\nSTRATA = []\ndef generate(n, rng, s): return ([],)",  # empty STRATA
        "SIZES = [10]\nSTRATA = ['']\ndef generate(n, rng, s): return ([],)",  # blank stratum
        "SIZES = [10]\nSTRATA = ['random', 'random']\ndef generate(n, rng, s): return ([],)",  # dup STRATA
        "SIZES = [10]\nSTRATA = [123]\ndef generate(n, rng, s): return ([],)",  # non-str STRATA
        "SIZES = [10]\ndef generate(n, rng): return ([],)\nvalidate = 'nope'",
        "SIZES = [10]\ndef generate(n, rng): return ([],)\ndef validate(x): return True",
        "SIZES = [10]\ndef generate(n, rng): return ([],)\ndef validate(a, b, c, d): return True",
        "SIZES = [10]\ndef generate(n, rng): return ([],)\ncompare_outputs = 42",
        "SIZES = [10]\ndef generate(n, rng): return ([],)\ndef compare_outputs(a, b): return True",
        "SIZES = [10]\ndef generate(n, rng): return ([],)\ndef compare_outputs(a, b, c, d): return True",
        "SIZES = [10]\nINPUT_TYPE = 99\ndef generate(n, rng): return ([],)",
    ],
)
def test_invalid_configs_raise_config_validation_error(
    tmp_path: Path, config_body: str
) -> None:
    cfg_path = _write_py(tmp_path, "bad_cfg.py", config_body)
    with pytest.raises(ConfigValidationError):
        load_config(cfg_path)


def test_optional_sizes_falls_back_to_adaptive_ladder(tmp_path: Path) -> None:
    cfg_omitted = _write_py(
        tmp_path,
        "cfg_omitted.py",
        "def generate(n, rng):\n    return (list(range(n)),)\n",
    )
    loaded_omitted = load_config(cfg_omitted)
    assert loaded_omitted.sizes == list(DEFAULT_ADAPTIVE_SIZES)
    assert loaded_omitted.sizes_explicit is False

    cfg_none = _write_py(
        tmp_path,
        "cfg_none.py",
        "SIZES = None\ndef generate(n, rng):\n    return (list(range(n)),)\n",
    )
    loaded_none = load_config(cfg_none)
    assert loaded_none.sizes == list(DEFAULT_ADAPTIVE_SIZES)
    assert loaded_none.sizes_explicit is False

    cfg_explicit = _write_py(
        tmp_path,
        "cfg_explicit.py",
        "SIZES = [50, 10]\ndef generate(n, rng):\n    return (list(range(n)),)\n",
    )
    loaded_explicit = load_config(cfg_explicit)
    assert loaded_explicit.sizes == [10, 50]
    assert loaded_explicit.sizes_explicit is True


def test_discover_config_priority_conflicts_git_boundary_and_missing(
    tmp_path: Path,
) -> None:
    # 1. Solution-dir priority beats cwd config.py
    sol_dir = tmp_path / "prob"
    cwd_dir = tmp_path / "cwd"
    sol_dir.mkdir()
    cwd_dir.mkdir()
    sol_file = _write_py(sol_dir, "sol.py", "class Solution:\n    def f(self, x): return x\n")
    sol_cfg = _write_py(sol_dir, "config.py", "def generate(n, rng): return (n,)\n")
    cwd_cfg = _write_py(cwd_dir, "config.py", "def generate(n, rng): return (n,)\n")
    assert discover_config([sol_file], start_dir=cwd_dir) == sol_cfg.resolve()

    # 2. Multi-dir conflict raises ConfigValidationError
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    other_sol = _write_py(other_dir, "sol_b.py", "class Solution:\n    def f(self, x): return x\n")
    _write_py(other_dir, "config.py", "def generate(n, rng): return (n,)\n")
    with pytest.raises(ConfigValidationError, match=r"Multiple config\.py"):
        discover_config([sol_file, other_sol], start_dir=cwd_dir)

    # 3. CWD fallback when solution dir has no config.py
    no_cfg_dir = tmp_path / "no_cfg"
    no_cfg_dir.mkdir()
    lonely_sol = _write_py(no_cfg_dir, "lonely.py", "class Solution:\n    def f(self, x): return x\n")
    assert discover_config([lonely_sol], start_dir=cwd_dir) == cwd_cfg.resolve()

    # 4. Upward walk finds config.py at .git root, but stops at .git root and does not escape above it
    outer_dir = tmp_path / "outer"
    repo_root = outer_dir / "repo"
    nested_sub = repo_root / "a" / "b"
    empty_cwd = tmp_path / "empty_cwd"
    nested_sub.mkdir(parents=True)
    empty_cwd.mkdir()
    (repo_root / ".git").mkdir()
    _write_py(outer_dir, "config.py", "def generate(n, rng): return (n,)\n")
    nested_sol = _write_py(nested_sub, "sol.py", "class Solution:\n    def f(self, x): return x\n")

    # Without repo_root/config.py, upward walk stops at .git root and must NOT pick outer_dir/config.py
    with pytest.raises(FileNotFoundError):
        discover_config([nested_sol], start_dir=empty_cwd)

    # With repo_root/config.py, upward walk checks and returns repo_root/config.py
    repo_cfg = _write_py(repo_root, "config.py", "def generate(n, rng): return (n,)\n")
    assert discover_config([nested_sol], start_dir=empty_cwd) == repo_cfg.resolve()


def test_missing_config_file_and_strata_override_errors(tmp_path: Path) -> None:
    with pytest.raises(ConfigValidationError):
        load_config(tmp_path / "missing_config.py")

    # 2-arg generate rejects non-"default" --strata override
    cfg_2arg = _write_py(
        tmp_path,
        "cfg_2arg.py",
        """
SIZES = [10, 20]
def generate(n, rng):
    return (list(range(n)),)
""",
    )
    loaded_2 = load_config(cfg_2arg)
    assert loaded_2.generate_arity == 2
    assert loaded_2.strata == ["default"]
    assert load_config(cfg_2arg, strata=["default"]).strata == ["default"]

    with pytest.raises(ConfigValidationError):
        load_config(cfg_2arg, strata=["random"])

    # Declared STRATA rejects unknown --strata override
    cfg_declared = _write_py(
        tmp_path,
        "cfg_declared.py",
        """
SIZES = [10, 20]
STRATA = ["random", "sorted"]
def generate(n, rng, stratum):
    return (list(range(n)),)
""",
    )
    with pytest.raises(ConfigValidationError):
        load_config(cfg_declared, strata=["adversarial"])
    with pytest.raises(ConfigValidationError):
        load_config(cfg_declared, strata=[])


def test_generator_compatibility_errors(tmp_path: Path) -> None:
    sol_path = _write_py(
        tmp_path,
        "sol.py",
        """
class Solution:
    def twoSum(self, nums: list[int], target: int) -> list[int]:
        return [0, 1]
""",
    )
    sol_info = load_solution(sol_path).info

    # Non-tuple return from generate()
    cfg_nontuple = _write_py(
        tmp_path,
        "cfg_nontuple.py",
        """
SIZES = [10]
def generate(n, rng):
    return list(range(n))
""",
    )
    with pytest.raises(ConfigValidationError, match="tuple"):
        validate_generator_compatibility(sol_info, load_config(cfg_nontuple))

    # Arity mismatch: returns 1-tuple for 2-arg method
    cfg_arity_low = _write_py(
        tmp_path,
        "cfg_arity_low.py",
        """
SIZES = [10]
def generate(n, rng):
    return (list(range(n)),)
""",
    )
    with pytest.raises(ConfigValidationError, match="arity mismatch"):
        validate_generator_compatibility(sol_info, load_config(cfg_arity_low))

    # Arity mismatch: returns 3-tuple for 2-arg method
    cfg_arity_high = _write_py(
        tmp_path,
        "cfg_arity_high.py",
        """
SIZES = [10]
def generate(n, rng):
    return (list(range(n)), 5, 9)
""",
    )
    with pytest.raises(ConfigValidationError, match="arity mismatch"):
        validate_generator_compatibility(sol_info, load_config(cfg_arity_high))
