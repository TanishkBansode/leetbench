from __future__ import annotations

import ast
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10: tomllib was added in 3.11
    try:
        import tomli as tomllib
    except ModuleNotFoundError:
        tomllib = None  # type: ignore[assignment]

from leetbench.config_api import BenchmarkConfig
from leetbench.datasets import (
    DATASET_REPO,
    ensure_split_cached,
    get_cache_db_path,
    get_cache_dir,
    get_cached_problem,
    is_split_cached,
    load_dataset_catalog,
    load_dataset_runtime,
    parse_test_cases,
    sync_dataset_cache,
    validate_dataset_cases,
    validate_supported_param_types,
)
from leetbench.datasets.cache import _validate_download_url
from leetbench.generators import DEFAULT_STRATA
from leetbench.models import ConfigValidationError, DifferentialMismatchError
from leetbench.problems import get_problem
from leetbench.runner import compare_solutions, run_benchmark
from leetbench.templates import TemplateNotFoundError, get_template, list_templates

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
_SCRIPTS_ROOT = _REPO_ROOT / "scripts"


def _write_py(path: Path, code: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(code, encoding="utf-8")
    return path


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r) for r in rows) + "\n"
    path.write_text(text, encoding="utf-8")
    return path


def _make_sample_dataset_dir(base_dir: Path) -> Path:
    """Create deterministic offline JSONL splits using real catalog slugs."""
    train_rows = [
        {
            "task_id": "trapping-rain-water",
            "question_id": 42,
            "starter_code": "class Solution:\n    def trap(self, height: List[int]) -> int:\n        pass\n",
            "entry_point": "Solution().trap",
            "test": (
                "def check(candidate):\n"
                "    assert candidate([0,1,0,2,1,0,1,3,2,1,2,1]) == 6\n"
                "    assert candidate([4,2,0,3,2,5]) == 9\n"
                "    assert candidate([1,2,3]) == 0\n"
            ),
        },
        {
            "task_id": "sort-colors",
            "question_id": 75,
            "starter_code": "class Solution:\n    def sortColors(self, nums: List[int]) -> None:\n        pass\n",
            "entry_point": "Solution().sortColors",
            "test": (
                "def check(candidate):\n"
                "    assert candidate([2,0,2,1,1,0]) == None\n"
                "    assert candidate([2,0,1]) == None\n"
            ),
        },
        {
            "task_id": "majority-element-ii",
            "question_id": 229,
            "starter_code": "class Solution:\n    def majorityElement(self, nums: List[int]) -> List[int]:\n        pass\n",
            "entry_point": "Solution().majorityElement",
            "test": (
                "def check(candidate):\n"
                "    assert candidate([1,2]) == [1,2]\n"
                "    assert candidate([3,2,3]) == [3]\n"
            ),
        },
    ]
    test_rows = [
        {
            "task_id": "number-of-subsequences-with-odd-sum",
            "question_id": 3247,
            "starter_code": "class Solution:\n    def subsequenceCount(self, nums: List[int]) -> int:\n        pass\n",
            "entry_point": "Solution().subsequenceCount",
            "test": (
                "def check(candidate):\n"
                "    assert candidate([1,1,1]) == 4\n"
                "    assert candidate([1,2,2]) == 4\n"
            ),
        },
    ]
    ds_dir = base_dir / "dataset_dir"
    _write_jsonl(ds_dir / "LeetCodeDataset-train.jsonl", train_rows)
    _write_jsonl(ds_dir / "LeetCodeDataset-test.jsonl", test_rows)
    return ds_dir


def _setup_isolated_dataset_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path]:
    ds_dir = _make_sample_dataset_dir(tmp_path)
    cache_dir = tmp_path / "cache_dir"
    monkeypatch.setenv("LEETBENCH_DATASET_DIR", str(ds_dir))
    monkeypatch.setenv("LEETBENCH_CACHE_DIR", str(cache_dir))
    monkeypatch.delenv("LEETBENCH_OFFLINE", raising=False)
    return ds_dir, cache_dir


def _run_cli(
    args: list[str],
    *,
    cwd: Path | None = None,
    env_overrides: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{_SRC_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(_SRC_ROOT)
    )
    return subprocess.run(
        [sys.executable, "-m", "leetbench.cli", *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(cwd) if cwd is not None else None,
        check=False,
    )


# ---------------------------------------------------------------------------
# 1. Bundled _dataset_catalog.json.gz & pyproject.toml package-data integrity
# ---------------------------------------------------------------------------


def test_bundled_dataset_catalog_and_package_data_integrity() -> None:
    if tomllib is not None:
        pyproject_data = tomllib.loads(
            (_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        )
        assert pyproject_data["project"]["dependencies"] == []
        pkg_data = pyproject_data["tool"]["setuptools"]["package-data"]
        assert pkg_data.get("leetbench.datasets") == ["_dataset_catalog.json.gz"]

    catalog = load_dataset_catalog()
    assert len(catalog) == 2869

    forbidden_fields = {
        "problem_description",
        "query",
        "response",
        "completion",
        "test",
        "input_output",
    }
    required_fields = {
        "id",
        "slug",
        "title",
        "difficulty",
        "kind",
        "tags",
        "method",
        "param_names",
        "param_types",
        "return_type",
        "prelude",
        "split",
        "case_count",
    }
    for entry in catalog:
        assert required_fields.issubset(entry.keys())
        assert forbidden_fields.isdisjoint(entry.keys())
        assert isinstance(entry["id"], int) and entry["id"] > 0
        assert isinstance(entry["slug"], str) and entry["slug"]
        assert entry["split"] in ("train", "test")
        assert isinstance(entry["case_count"], int) and entry["case_count"] >= 0


# ---------------------------------------------------------------------------
# 2. SQLite cache, offline guard, corruption recovery, and missing HOME
# ---------------------------------------------------------------------------


def test_sqlite_cache_sync_offline_corruption_and_missing_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A. Missing HOME RuntimeError fallback
    monkeypatch.delenv("LEETBENCH_CACHE_DIR", raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.delenv("HOME", raising=False)

    def _raise_home(cls: type[Path]) -> Path:
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(Path, "home", classmethod(_raise_home))
    fallback_dir = get_cache_dir()
    expected_prefix = Path(tempfile.gettempdir()) / "leetbench_cache"
    assert fallback_dir.is_relative_to(expected_prefix)

    # B. LEETBENCH_OFFLINE error + hint when split not cached & no local dataset dir
    empty_cache = tmp_path / "empty_cache"
    monkeypatch.setenv("LEETBENCH_CACHE_DIR", str(empty_cache))
    monkeypatch.delenv("LEETBENCH_DATASET_DIR", raising=False)
    monkeypatch.setenv("LEETBENCH_OFFLINE", "1")
    assert is_split_cached("train") is False

    with pytest.raises(ConfigValidationError) as offline_exc:
        ensure_split_cached("train")
    offline_msg = str(offline_exc.value)
    assert "not cached locally" in offline_msg
    assert "leetbench problems sync" in offline_msg
    assert "--template" in offline_msg

    # C. Sync from LEETBENCH_DATASET_DIR & schema caching
    _setup_isolated_dataset_env(tmp_path, monkeypatch)
    counts = sync_dataset_cache(splits=("train", "test"))
    assert counts == {"train": 3, "test": 1}
    assert is_split_cached("train") is True
    assert is_split_cached("test") is True

    row = get_cached_problem("trapping-rain-water", split="train")
    assert row["question_id"] == 42
    assert row["inferred_schema_json"] is None

    gen, schema, cases = load_dataset_runtime(
        "trapping-rain-water",
        split="train",
        param_names=("height",),
        param_types=("List[int]",),
        include_cases=False,
    )
    assert cases is None
    assert schema["param_specs"][0]["type"] == "List[int]"
    assert len(gen(5, random.Random(1), "random")[0]) == 5

    row_after = get_cached_problem("trapping-rain-water", split="train")
    assert row_after["inferred_schema_json"] is not None

    # D. sqlite3.DatabaseError corruption detection & sync --force rebuild
    db_path = get_cache_db_path()
    db_path.write_bytes(b"corrupted-not-sqlite-header")
    with pytest.raises(ConfigValidationError) as corrupt_exc:
        get_cached_problem("trapping-rain-water", split="train")
    assert "corrupted" in str(corrupt_exc.value).lower()
    assert "leetbench problems sync --force" in str(corrupt_exc.value)

    rebuilt = sync_dataset_cache(splits=("train",), force=True)
    assert rebuilt == {"train": 3}
    assert is_split_cached("train") is True
    assert get_cached_problem("trapping-rain-water", split="train")["question_id"] == 42


# ---------------------------------------------------------------------------
# 3. Pure-AST parse_test_cases & supported parameter type checks
# ---------------------------------------------------------------------------


def test_parse_test_cases_ast_literals_nodes_ellipsis_and_no_exec() -> None:
    test_code = """
def check(candidate):
    assert candidate(float('inf'), float('-inf')) == float('nan')
    assert candidate(set(), set([1, 2])) == {1, 2}
    assert candidate(tuple([1, 2]), dict([('a', 1)])) == (1, 2)
    assert is_same_list(candidate(list_node([1, 2, 3]), list_node()), list_node([3, 2, 1]))
    assert is_same_tree(candidate(tree_node([1, None, 2]), tree_node()), tree_node([1, 2]))
    assert candidate(...) == 1
    assert candidate(1) == Ellipsis
    assert candidate(exec("raise RuntimeError('MUST_NOT_EXEC')")) == 0
"""
    cases = parse_test_cases(test_code, param_names=("a", "b"))
    assert len(cases) == 5

    # float('inf'), float('-inf'), float('nan')
    assert math.isinf(cases[0]["args"][0]) and cases[0]["args"][0] > 0
    assert math.isinf(cases[0]["args"][1]) and cases[0]["args"][1] < 0
    assert math.isnan(cases[0]["expected"])

    # set(), set([1, 2]), {1, 2}
    assert cases[1]["args"] == [set(), {1, 2}]
    assert cases[1]["expected"] == {1, 2}

    # tuple(...) and dict(...)
    assert cases[2]["args"] == [(1, 2), {"a": 1}]
    assert cases[2]["expected"] == (1, 2)

    # list_node(...) and is_same_list(...)
    assert cases[3]["compare_kind"] == "list_node"
    assert cases[3]["args"] == [
        {"__type__": "list_node", "values": [1, 2, 3]},
        {"__type__": "list_node", "values": []},
    ]
    assert cases[3]["expected"] == {"__type__": "list_node", "values": [3, 2, 1]}

    # tree_node(...) and is_same_tree(...)
    assert cases[4]["compare_kind"] == "tree_node"
    assert cases[4]["args"] == [
        {"__type__": "tree_node", "values": [1, None, 2]},
        {"__type__": "tree_node", "values": []},
    ]
    assert cases[4]["expected"] == {"__type__": "tree_node", "values": [1, 2]}

    # Only unsafe exec/eval assertions -> raises ConfigValidationError without executing
    unsafe_only = """
def check(candidate):
    assert candidate(eval("1/0")) == 1
    assert candidate(exec("raise RuntimeError('BOOM')")) == 1
"""
    with pytest.raises(ConfigValidationError):
        parse_test_cases(unsafe_only, param_names=("x",))

    # Unsupported exotic types fail fast with --template hint
    with pytest.raises(ConfigValidationError) as exc_info:
        validate_supported_param_types(["NestedInteger"], slug="flatten-nested-list")
    assert "--template" in str(exc_info.value)


# ---------------------------------------------------------------------------
# 4. `-> None` in-place non-passing policy
# ---------------------------------------------------------------------------


def test_tier2_in_place_none_return_never_falsely_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_isolated_dataset_env(tmp_path, monkeypatch)

    # Direct unit check on validate_dataset_cases
    passed, count, detail = validate_dataset_cases(
        lambda nums: None,
        [{"args": [[2, 0, 1]], "expected": None, "compare_kind": "eq"}],
        param_types=("List[int]",),
        return_type="None",
    )
    assert passed is None
    assert count == 0
    assert detail is not None and "-> None" in detail["note"]

    # End-to-end run_benchmark against #75 sort-colors (`-> None`)
    sol_path = _write_py(
        tmp_path / "sort_colors_noop.py",
        """
class Solution:
    def sortColors(self, nums: list[int]) -> None:
        return None
""",
    )
    spec = get_problem("sort-colors")
    result = run_benchmark(
        sol_path,
        spec,
        sizes=[8, 16],
        strata=["random"],
        samples=2,
        warmup=0,
        profile=False,
    )
    assert result.validation_passed is None
    assert result.cases_validated == 0
    assert any("-> None" in c and "Validation skipped" in c for c in result.conclusions)


# ---------------------------------------------------------------------------
# 5. `--unordered` validation & ordering hint
# ---------------------------------------------------------------------------


def test_tier2_unordered_validation_and_ordering_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_isolated_dataset_env(tmp_path, monkeypatch)

    sol_path = _write_py(
        tmp_path / "majority_reversed.py",
        """
class Solution:
    def majorityElement(self, nums: list[int]) -> list[int]:
        counts: dict[int, int] = {}
        for x in nums:
            counts[x] = counts.get(x, 0) + 1
        thresh = len(nums) // 3
        res = [k for k, v in counts.items() if v > thresh]
        res.sort(reverse=True)
        return res
""",
    )

    spec_ordered = get_problem("majority-element-ii", unordered=False)
    with pytest.raises(DifferentialMismatchError) as exc_info:
        run_benchmark(
            sol_path,
            spec_ordered,
            sizes=[6],
            strata=["random"],
            samples=2,
            warmup=0,
            profile=False,
        )
    assert "--unordered" in str(exc_info.value)

    spec_unordered = get_problem("majority-element-ii", unordered=True)
    result = run_benchmark(
        sol_path,
        spec_unordered,
        sizes=[6, 12],
        strata=["random"],
        samples=2,
        warmup=0,
        profile=False,
        unordered=True,
    )
    assert result.validation_passed is True
    assert result.cases_validated == 2


# ---------------------------------------------------------------------------
# 6. Tier-2 `run` and `compare` e2e (incl. A vs B failure attribution)
# ---------------------------------------------------------------------------


def test_tier2_run_and_compare_e2e_and_failure_attribution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_isolated_dataset_env(tmp_path, monkeypatch)

    sol_good_a = _write_py(
        tmp_path / "trap_a.py",
        """
class Solution:
    def trap(self, height: list[int]) -> int:
        if not height:
            return 0
        lo, hi = 0, len(height) - 1
        lmax = rmax = ans = 0
        while lo < hi:
            if height[lo] < height[hi]:
                lmax = max(lmax, height[lo])
                ans += lmax - height[lo]
                lo += 1
            else:
                rmax = max(rmax, height[hi])
                ans += rmax - height[hi]
                hi -= 1
        return ans
""",
    )
    sol_good_b = _write_py(
        tmp_path / "trap_b.py",
        """
class Solution:
    def trap(self, height: list[int]) -> int:
        n = len(height)
        if n == 0:
            return 0
        left = [0] * n
        right = [0] * n
        left[0] = height[0]
        for i in range(1, n):
            left[i] = max(left[i - 1], height[i])
        right[-1] = height[-1]
        for i in range(n - 2, -1, -1):
            right[i] = max(right[i + 1], height[i])
        return sum(min(left[i], right[i]) - height[i] for i in range(n))
""",
    )
    sol_bad = _write_py(
        tmp_path / "trap_bad.py",
        """
class Solution:
    def trap(self, height: list[int]) -> int:
        return 0
""",
    )

    spec = get_problem("trapping-rain-water")
    run_res = run_benchmark(
        sol_good_a,
        spec,
        sizes=[10, 20],
        strata=["random", "sorted"],
        samples=2,
        warmup=0,
        profile=False,
    )
    assert run_res.validation_passed is True
    assert run_res.cases_validated == 3
    assert run_res.config.tier == "dataset"
    assert run_res.config.source == DATASET_REPO

    cmp_res = compare_solutions(
        sol_good_a,
        sol_good_b,
        spec,
        sizes=[10, 20],
        strata=["random", "sorted"],
        samples=2,
        warmup=0,
        profile=False,
    )
    assert cmp_res.differential.passed is True
    # 3 static cases + (2 sizes * 2 strata * 3 generated cases) = 15
    assert cmp_res.differential.cases_checked == 3 + (2 * 2 * 3)

    # Failure attribution: solution_a fails static case
    with pytest.raises(DifferentialMismatchError) as exc_a:
        compare_solutions(
            sol_bad,
            sol_good_b,
            spec,
            sizes=[10],
            strata=["random"],
            samples=2,
            warmup=0,
            profile=False,
        )
    assert "solution_a" in str(exc_a.value)

    # Failure attribution: solution_b fails static case
    with pytest.raises(DifferentialMismatchError) as exc_b:
        compare_solutions(
            sol_good_a,
            sol_bad,
            spec,
            sizes=[10],
            strata=["random"],
            samples=2,
            warmup=0,
            profile=False,
        )
    assert "solution_b" in str(exc_b.value)


# ---------------------------------------------------------------------------
# 7. `init -p <tier2> [--standalone]` & BenchmarkConfig.from_preset(<tier2>)
# ---------------------------------------------------------------------------


def test_tier2_init_and_benchmark_config_standalone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds_dir, cache_dir = _setup_isolated_dataset_env(tmp_path, monkeypatch)

    cfg = BenchmarkConfig.from_preset("trapping-rain-water")
    sa_src = cfg.to_config_py(standalone=True)
    assert "leetbench.problems" not in sa_src
    assert "leetbench.datasets" not in sa_src
    assert "PROBLEM_SLUG = 'trapping-rain-water'" in sa_src

    ns: dict[str, Any] = {}
    exec(compile(sa_src, "<standalone:trapping-rain-water>", "exec"), ns)
    for stratum in DEFAULT_STRATA:
        args = ns["generate"](8, random.Random(12), stratum)
        assert isinstance(args, tuple) and len(args) == 1 and len(args[0]) == 8

    env_overrides = {
        "LEETBENCH_DATASET_DIR": str(ds_dir),
        "LEETBENCH_CACHE_DIR": str(cache_dir),
    }

    # Thin `init -p <tier2>`
    thin_dir = tmp_path / "init_tier2_thin"
    init_thin = _run_cli(
        ["init", str(thin_dir), "-p", "42", "--no-color"],
        env_overrides=env_overrides,
    )
    assert init_thin.returncode == 0, init_thin.stderr
    thin_cfg = (thin_dir / "config.py").read_text(encoding="utf-8")
    thin_sol = (thin_dir / "solution.py").read_text(encoding="utf-8")
    assert "from leetbench.problems import get_problem" in thin_cfg
    assert "def trap(self, height: List[int]) -> int:" in thin_sol

    # Standalone `init -p <tier2> --standalone` & immediate run
    sa_dir = tmp_path / "init_tier2_sa"
    init_sa = _run_cli(
        ["init", str(sa_dir), "-p", "trapping-rain-water", "--standalone", "--no-color"],
        env_overrides=env_overrides,
    )
    assert init_sa.returncode == 0, init_sa.stderr
    sa_cfg_text = (sa_dir / "config.py").read_text(encoding="utf-8")
    assert "leetbench.problems" not in sa_cfg_text
    assert "leetbench.datasets" not in sa_cfg_text
    (sa_dir / "solution.py").write_text(
        """
class Solution:
    def trap(self, height: list[int]) -> int:
        return sum(height)
""",
        encoding="utf-8",
    )
    run_sa = _run_cli(
        [
            "run",
            "solution.py",
            "--sizes",
            "8,16",
            "--strata",
            "random",
            "--samples",
            "2",
            "--warmup",
            "0",
            "--no-profile",
            "--json",
        ],
        cwd=sa_dir,
        env_overrides=env_overrides,
    )
    assert run_sa.returncode == 0, run_sa.stderr
    assert json.loads(run_sa.stdout)["config"]["problem_slug"] == "trapping-rain-water"


# ---------------------------------------------------------------------------
# 8. Tier-3 `--template`: all 17 templates, errors, run/compare/init
# ---------------------------------------------------------------------------


def test_tier3_all_17_templates_closure_free_and_not_found() -> None:
    metas = list_templates()
    assert len(metas) == 17

    for meta in metas:
        cfg = get_template(meta.name)
        assert len(cfg.strata) == 6
        for st in cfg.strata:
            if callable(st.generator):
                qn = getattr(st.generator, "__qualname__", "")
                assert "<lambda>" not in qn and "<locals>" not in qn

        sa_src = cfg.to_config_py(standalone=True)
        assert "leetbench.problems" not in sa_src
        ns: dict[str, Any] = {}
        exec(compile(sa_src, f"<template:{meta.name}>", "exec"), ns)
        n_test = meta.default_sizes[0]
        for stratum in meta.strata:
            out = ns["generate"](n_test, random.Random(19), stratum)
            assert isinstance(out, tuple) and len(out) == len(meta.param_names)

    with pytest.raises(TemplateNotFoundError):
        get_template("does-not-exist-template")


def test_tier3_cli_run_compare_unordered_and_init(tmp_path: Path) -> None:
    # 1. `run --template array`
    arr_sol = _write_py(
        tmp_path / "arr_sum.py",
        """
class Solution:
    def solve(self, nums: list[int]) -> int:
        return sum(nums)
""",
    )
    run_proc = _run_cli(
        [
            "run",
            str(arr_sol),
            "--template",
            "array",
            "--sizes",
            "8,16",
            "--strata",
            "random",
            "--samples",
            "2",
            "--warmup",
            "0",
            "--no-profile",
            "--json",
        ]
    )
    assert run_proc.returncode == 0, run_proc.stderr
    assert json.loads(run_proc.stdout)["validation_passed"] is None

    # 2. `compare --template array-target --unordered`
    sol_a = _write_py(
        tmp_path / "pair_a.py",
        """
class Solution:
    def solve(self, nums: list[int], target: int) -> list[int]:
        return [0, 1]
""",
    )
    sol_b = _write_py(
        tmp_path / "pair_b.py",
        """
class Solution:
    def solve(self, nums: list[int], target: int) -> list[int]:
        return [1, 0]
""",
    )
    cmp_ordered = _run_cli(
        [
            "compare",
            str(sol_a),
            str(sol_b),
            "--template",
            "array-target",
            "--sizes",
            "8",
            "--strata",
            "random",
            "--samples",
            "2",
            "--warmup",
            "0",
            "--no-profile",
        ]
    )
    assert cmp_ordered.returncode == 5

    cmp_unordered = _run_cli(
        [
            "compare",
            str(sol_a),
            str(sol_b),
            "--template",
            "array-target",
            "--unordered",
            "--sizes",
            "8,16",
            "--strata",
            "random",
            "--samples",
            "2",
            "--warmup",
            "0",
            "--no-profile",
            "--json",
        ]
    )
    assert cmp_unordered.returncode == 0, cmp_unordered.stderr
    assert json.loads(cmp_unordered.stdout)["differential"]["passed"] is True

    # 3. `init --template` (thin and --standalone)
    tpl_thin_dir = tmp_path / "tpl_thin"
    proc_thin = _run_cli(["init", str(tpl_thin_dir), "--template", "tree", "--no-color"])
    assert proc_thin.returncode == 0, proc_thin.stderr
    assert "from leetbench.structures import TreeNode" in (
        tpl_thin_dir / "solution.py"
    ).read_text(encoding="utf-8")

    tpl_sa_dir = tmp_path / "tpl_sa"
    proc_sa = _run_cli(
        ["init", str(tpl_sa_dir), "--template", "graph-dag", "--standalone", "--no-color"]
    )
    assert proc_sa.returncode == 0, proc_sa.stderr
    sa_cfg = (tpl_sa_dir / "config.py").read_text(encoding="utf-8")
    assert "leetbench.problems" not in sa_cfg
    (tpl_sa_dir / "solution.py").write_text(
        """
class Solution:
    def solve(self, n: int, edges: list[list[int]]) -> list[int]:
        return [len(edges)]
""",
        encoding="utf-8",
    )
    run_sa = _run_cli(
        [
            "run",
            "solution.py",
            "--sizes",
            "6,12",
            "--strata",
            "random",
            "--samples",
            "2",
            "--warmup",
            "0",
            "--no-profile",
            "--json",
        ],
        cwd=tpl_sa_dir,
    )
    assert run_sa.returncode == 0, run_sa.stderr


# ---------------------------------------------------------------------------
# 9. R3 compliance audit across src/ and scripts/
# ---------------------------------------------------------------------------


def test_r3_compliance_no_leetcode_scraping_or_non_hf_dataset_urls() -> None:
    url_re = re.compile(r"https?://[^\s'\"`<>)]+", re.IGNORECASE)
    lc_domain_re = re.compile(r"leetcode\.(?:com|cn)", re.IGNORECASE)
    network_import_re = re.compile(r"\b(?:urllib\.request|http\.client|urlopen)\b")
    hf_prefix = "https://huggingface.co/datasets/newfacade/LeetCodeDataset/resolve/main"

    py_files = sorted(
        [*_SRC_ROOT.rglob("*.py"), *_SCRIPTS_ROOT.rglob("*.py")]
    )
    assert len(py_files) > 0

    for path in py_files:
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(_REPO_ROOT).as_posix()

        # Any module that performs HTTP/network calls must never reference leetcode.com / leetcode.cn
        if network_import_re.search(text):
            assert lc_domain_re.search(text) is None, (
                f"Network-capable file {rel} references leetcode.com/leetcode.cn"
            )

        # Verify every HTTP(S) URL string literal in AST
        tree = ast.parse(text, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for found_url in url_re.findall(node.value):
                    # cli.py epilog contains a CLI usage example URL for `problems show`
                    if rel == "src/leetbench/cli.py" and "problems show " in node.value:
                        continue
                    assert found_url.startswith(hf_prefix), (
                        f"Disallowed URL {found_url!r} in {rel}"
                    )

    # Runtime guard enforcement
    _validate_download_url(f"{hf_prefix}/LeetCodeDataset-train.jsonl")
    for bad_url in (
        "https://leetcode.com/problems/two-sum/",
        "https://leetcode.cn/graphql",
        "http://huggingface.co/datasets/newfacade/LeetCodeDataset/resolve/main/LeetCodeDataset-train.jsonl",
        "https://example.com/LeetCodeDataset-train.jsonl",
    ):
        with pytest.raises(ConfigValidationError):
            _validate_download_url(bad_url)


def test_audit_regressions_tier2_config_spec_cache_and_tier3_standalone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import urllib.request

    from leetbench.config_api import Stratum
    from leetbench.datasets.cache import _SafeHFRedirectHandler
    from leetbench.datasets.spec import (
        DatasetGenerator,
        infer_schema_from_cases,
        is_in_place_none_return,
    )
    from leetbench.templates import get_template

    ds_dir, cache_dir = _setup_isolated_dataset_env(tmp_path, monkeypatch)
    env_overrides = {
        "LEETBENCH_DATASET_DIR": str(ds_dir),
        "LEETBENCH_CACHE_DIR": str(cache_dir),
    }

    # 1. init -p <tier2> without --standalone works offline without downloading
    empty_cache = tmp_path / "empty_offline_cache"
    offline_dir = tmp_path / "init_offline_thin"
    init_off = _run_cli(
        ["init", str(offline_dir), "-p", "42", "--offline", "--no-color"],
        env_overrides={
            "LEETBENCH_CACHE_DIR": str(empty_cache),
            "LEETBENCH_OFFLINE": "1",
        },
    )
    assert init_off.returncode == 0, init_off.stderr
    thin_cfg_text = (offline_dir / "config.py").read_text(encoding="utf-8")
    assert "TIER = 'dataset'" in thin_cfg_text
    assert "RETURN_TYPE = 'int'" in thin_cfg_text

    # 2. Running from init -p <tier2> thin wrapper preserves static dataset validation
    thin_run_dir = tmp_path / "init_run_thin"
    assert (
        _run_cli(
            ["init", str(thin_run_dir), "-p", "42", "--no-color"],
            env_overrides=env_overrides,
        ).returncode
        == 0
    )
    (thin_run_dir / "solution.py").write_text(
        "class Solution:\n    def trap(self, height: list[int]) -> int:\n        return 0\n",
        encoding="utf-8",
    )
    run_bad = _run_cli(
        [
            "run",
            "solution.py",
            "--sizes",
            "8,16",
            "--strata",
            "random",
            "--samples",
            "2",
            "--warmup",
            "0",
            "--no-profile",
        ],
        cwd=thin_run_dir,
        env_overrides=env_overrides,
    )
    assert run_bad.returncode == 5
    assert "expected=" in run_bad.stderr and "actual=" in run_bad.stderr
    assert "output_a=" not in run_bad.stderr and "output_b=" not in run_bad.stderr
    assert "Both solutions must produce equivalent outputs" not in run_bad.stderr

    # 3. Customized Tier-2 BenchmarkConfig preserves tier="dataset" validation
    custom_tier2 = BenchmarkConfig.from_preset("trapping-rain-water").with_strata(
        [Stratum("random", "list.random")]
    )
    bad_sol = _write_py(
        tmp_path / "trap_zero.py",
        "class Solution:\n    def trap(self, height: list[int]) -> int:\n        return 0\n",
    )
    with pytest.raises(DifferentialMismatchError, match="dataset case"):
        run_benchmark(
            bad_sol,
            custom_tier2,
            sizes=[8],
            samples=2,
            warmup=0,
            profile=False,
        )

    # 4. Tier-3 metadata & standalone configs contain neither leetbench.problems nor leetbench.templates
    for meta in list_templates():
        tpl_cfg = get_template(meta.name)
        assert tpl_cfg.tier == "template"
        assert tpl_cfg.source == "leetbench.templates"
        sa_src = tpl_cfg.to_config_py(standalone=True)
        assert "leetbench.problems" not in sa_src
        assert "leetbench.templates" not in sa_src

    # 5. _ast_eval_literal unhashable Dict/Set/set(...) skipped cleanly
    unhash_cases = parse_test_cases(
        """
def check(candidate):
    assert candidate({[1, 2]}) == 1
    assert candidate({[1]: 2}) == 1
    assert candidate(set([[1]])) == 1
    assert candidate(1) == 2
""",
        param_names=("x",),
    )
    assert len(unhash_cases) == 1 and unhash_cases[0]["args"] == [1]

    # 6. _extract_candidate_args skips middle-omitted defaults & unknown kwargs
    kw_cases = parse_test_cases(
        """
def check(candidate):
    assert candidate(a=1, c=3) == 0
    assert candidate(unknown=9) == 0
    assert candidate(a=1, b=2) == 3
    assert candidate(a=1) == 1
""",
        param_names=("a", "b", "c"),
    )
    assert kw_cases == [
        {"args": [1, 2], "expected": 3, "compare_kind": "eq"},
        {"args": [1], "expected": 1, "compare_kind": "eq"},
    ]

    # 7. all_sorted is False for empty/1-elem-only lists; bool excluded from ints
    empty_schema = infer_schema_from_cases(
        ("nums",), ("List[int]",), [{"args": [[]], "expected": 0}, {"args": [[1]], "expected": 0}]
    )
    assert empty_schema["param_specs"][0]["all_sorted"] is False
    bool_iv_schema = infer_schema_from_cases(
        ("intervals",),
        ("List[List[int]]",),
        [{"args": [[[True, False]]], "expected": []}],
    )
    assert bool_iv_schema["param_specs"][0]["is_intervals"] is False

    # 8. exponential problem conservative default_sizes & is_in_place_none_return strictness
    exp_schema = infer_schema_from_cases(
        ("nums",), ("List[int]",), [{"args": [[1, 2, 3]], "expected": [[]]}], slug="subsets"
    )
    assert exp_schema["default_sizes"] == [2, 4, 6, 8]
    assert is_in_place_none_return("Optional[ListNode]", [{"expected": None}]) is False
    assert is_in_place_none_return("None", [{"expected": None}]) is True

    # 9. validate_dataset_cases unwraps sentinel repr & handles List[List[...]] unordered vs intervals
    ok, _, detail = validate_dataset_cases(
        lambda head: None,
        [{"args": [{"__type__": "list_node", "values": [1, 2]}], "expected": {"__type__": "list_node", "values": [1, 2]}, "compare_kind": "list_node"}],
        param_types=("Optional[ListNode]",),
        return_type="Optional[ListNode]",
    )
    assert ok is False and detail is not None
    assert detail["expected_repr"] == "ListNode([1, 2])"
    assert "__type__" not in detail["expected_repr"]

    # Unordered inner+outer works for subsets/groups, rejected for intervals
    ok_grp, _, _ = validate_dataset_cases(
        lambda x: [[2, 1], [3]],
        [{"args": [[1, 2, 3]], "expected": [[3], [1, 2]], "compare_kind": "eq"}],
        param_types=("List[int]",),
        return_type="List[List[int]]",
        unordered=True,
        slug="subsets",
    )
    assert ok_grp is True
    ok_iv, _, det_iv = validate_dataset_cases(
        lambda x: [[6, 2], [3, 1]],
        [{"args": [[[1, 3], [2, 6]]], "expected": [[1, 3], [2, 6]], "compare_kind": "eq"}],
        param_types=("List[List[int]]",),
        return_type="List[List[int]]",
        unordered=True,
        slug="merge-intervals",
        input_type="interval_list",
    )
    assert ok_iv is False and det_iv is not None

    # Hint fires for List[List[...]] inner+outer reordering on non-interval problem
    ok_hint, _, det_hint = validate_dataset_cases(
        lambda x: [[2, 1], [3]],
        [{"args": [[1, 2, 3]], "expected": [[3], [1, 2]], "compare_kind": "eq"}],
        param_types=("List[int]",),
        return_type="List[List[int]]",
        unordered=False,
        slug="subsets",
    )
    assert ok_hint is False and det_hint is not None and "--unordered" in det_hint["reason"]

    # 10. DatasetGenerator.to_standalone_source handles stratum=None and float('inf')
    dg = DatasetGenerator(
        schema={"param_specs": [{"name": "x", "type": "float", "min_val": float("-inf"), "max_val": float("inf")}]}
    )
    _, dg_src = dg.to_standalone_source()
    ns_dg: dict[str, Any] = {"random": random, "Any": Any, "validate_stratum": lambda s: s}
    exec(compile(dg_src, "<dg_inf>", "exec"), ns_dg)
    out_inf = ns_dg["generate"](4, random.Random(1), None)
    assert isinstance(out_inf, tuple) and len(out_inf) == 1

    # 11. LEETBENCH_DATASET_DIR explicit with missing split raises instead of hitting HF
    partial_dir = tmp_path / "partial_ds"
    partial_dir.mkdir()
    monkeypatch.setenv("LEETBENCH_DATASET_DIR", str(partial_dir))
    monkeypatch.setenv("LEETBENCH_CACHE_DIR", str(tmp_path / "partial_cache"))
    monkeypatch.delenv("LEETBENCH_OFFLINE", raising=False)
    with pytest.raises(ConfigValidationError, match="LEETBENCH_DATASET_DIR"):
        ensure_split_cached("train")

    # 12. Redirect handler enforces HTTPS + HF hosts (including apex hf.co)
    handler = _SafeHFRedirectHandler()
    req = urllib.request.Request("https://huggingface.co/datasets/newfacade/LeetCodeDataset/resolve/main/a.jsonl")
    assert handler.redirect_request(req, None, 302, "Found", {}, "https://cas-bridge.xethub.hf.co/obj") is not None
    assert handler.redirect_request(req, None, 302, "Found", {}, "https://hf.co/datasets/x") is not None
    with pytest.raises(ConfigValidationError):
        handler.redirect_request(req, None, 302, "Found", {}, "http://huggingface.co/insecure")
    with pytest.raises(ConfigValidationError):
        handler.redirect_request(req, None, 302, "Found", {}, "https://evil.example.com/payload")

    # 13. _is_ordered_inner_list protects ordered-pair/path/range/image problems without blocking unordered groups
    from leetbench.problems.spec import _is_ordered_inner_list

    for ordered_slug in (
        "merge-intervals",
        "missing-ranges",
        "find-k-pairs-with-smallest-sums",
        "the-skyline-problem",
        "path-sum-ii",
        "flipping-an-image",
    ):
        assert _is_ordered_inner_list("List[List[int]]", slug=ordered_slug) is True
    for unordered_slug in ("group-anagrams", "3sum", "4sum", "subsets", "combination-sum"):
        assert _is_ordered_inner_list("List[List[int]]", slug=unordered_slug) is False

    # 14. Customized Tier-2 BenchmarkConfig with offline=True propagates offline to validate_dataset
    import dataclasses as _dataclasses

    from leetbench import runner as runner_mod

    seen_ds_offline: list[bool] = []
    orig_invoke = runner_mod._invoke_worker

    def _spy_invoke(req_dict: dict[str, Any], *a: Any, **kw: Any) -> dict[str, Any]:
        if req_dict.get("mode") == "validate_dataset":
            seen_ds_offline.append(bool(req_dict.get("offline")))
        return orig_invoke(req_dict, *a, **kw)

    monkeypatch.setattr(runner_mod, "_invoke_worker", _spy_invoke)
    _setup_isolated_dataset_env(tmp_path, monkeypatch)
    custom_off = BenchmarkConfig.from_preset(
        "trapping-rain-water", offline=False
    ).with_strata([Stratum("random", "list.random")])
    custom_off_true = _dataclasses.replace(custom_off, offline=True)
    with pytest.raises(DifferentialMismatchError, match="dataset case"):
        run_benchmark(bad_sol, custom_off_true, sizes=[8], samples=2, warmup=0, profile=False)
    assert seen_ds_offline == [True]

    # 15. _ingest_jsonl_into_db closes probe connection on corrupt SQLite with force=True
    import json as _json
    import sqlite3 as _sqlite3

    from leetbench.datasets.cache import _ingest_jsonl_into_db

    corrupt_db = tmp_path / "corrupt.sqlite"
    corrupt_db.write_bytes(b"NOT A SQLITE DATABASE" * 50)
    sample_jsonl = tmp_path / "sample.jsonl"
    sample_jsonl.write_text(
        _json.dumps(
            {
                "question_id": 1,
                "task_id": "two-sum",
                "entry_point": "twoSum",
                "starter_code": "class Solution:\n    def twoSum(self, nums: list[int], target: int) -> list[int]:\n        pass\n",
                "test": "def check(candidate): assert candidate([2, 7], 9) == [0, 1]\n",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    opened_ids: list[int] = []
    closed_ids: list[int] = []
    real_sq_connect = _sqlite3.connect

    class _TrackedConn:
        def __init__(self, c: _sqlite3.Connection) -> None:
            self._c = c
            opened_ids.append(id(c))

        def close(self) -> None:
            closed_ids.append(id(self._c))
            self._c.close()

        def __getattr__(self, name: str) -> Any:
            return getattr(self._c, name)

    monkeypatch.setattr(
        _sqlite3,
        "connect",
        lambda *a, **kw: _TrackedConn(real_sq_connect(*a, **kw)),
    )
    _ingest_jsonl_into_db(corrupt_db, sample_jsonl, split="test", force=True)
    assert opened_ids and set(opened_ids) == set(closed_ids)
