from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tests.preset_oracles import ORACLES
from tests.preset_oracles.oracles import USER_784_SOLUTION_SOURCE

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _REPO_ROOT / "src"


def _write_py(tmp_path: Path, name: str, code: str) -> Path:
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(code, encoding="utf-8")
    return path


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
# `leetbench problems list` and `leetbench problems show`
# ---------------------------------------------------------------------------


def test_cli_problems_list_filters_and_json() -> None:
    proc_curated = _run_cli(["problems", "list", "--tier", "curated", "--no-color"])
    assert proc_curated.returncode == 0
    assert "two-sum" in proc_curated.stdout
    assert "letter-case-permutation" in proc_curated.stdout
    assert "Total: 26 preset(s) (26 curated, 0 dataset)" in proc_curated.stdout

    proc_curated_json = _run_cli(["problems", "list", "--tier", "curated", "--json"])
    assert proc_curated_json.returncode == 0
    curated_items = json.loads(proc_curated_json.stdout)
    assert len(curated_items) == 26
    assert curated_items[0]["id"] == 1 and curated_items[0]["slug"] == "two-sum"
    assert any(
        item["id"] == 784
        and item["slug"] == "letter-case-permutation"
        and item["tier"] == "curated"
        for item in curated_items
    )

    proc_all = _run_cli(["problems", "list", "--no-color"])
    assert proc_all.returncode == 0
    assert "two-sum" in proc_all.stdout
    assert "letter-case-permutation" in proc_all.stdout
    footer_match = re.search(
        r"Total:\s+(\d+)\s+preset\(s\)\s+\(26 curated,\s+(\d+)\s+dataset\)",
        proc_all.stdout,
    )
    assert footer_match is not None, proc_all.stdout
    assert int(footer_match.group(1)) >= 2869

    proc_json = _run_cli(["problems", "list", "--json"])
    assert proc_json.returncode == 0
    items = json.loads(proc_json.stdout)
    assert len(items) >= 2869
    assert items[0]["id"] == 1 and items[0]["slug"] == "two-sum"

    proc_diff = _run_cli(
        ["problems", "list", "--tier", "curated", "--difficulty", "medium", "--json"]
    )
    assert proc_diff.returncode == 0
    diff_items = json.loads(proc_diff.stdout)
    assert len(diff_items) > 0
    assert all(m["difficulty"] == "Medium" for m in diff_items)
    assert any(m["slug"] == "letter-case-permutation" for m in diff_items)

    proc_search_784 = _run_cli(
        ["problems", "list", "--search", "letter-case-permutation", "--json"]
    )
    assert proc_search_784.returncode == 0
    assert [m["id"] for m in json.loads(proc_search_784.stdout)] == [784]

    proc_search_42 = _run_cli(
        ["problems", "list", "--search", "trapping-rain-water", "--json"]
    )
    assert proc_search_42.returncode == 0
    assert [m["id"] for m in json.loads(proc_search_42.stdout)] == [42, 407]

    proc_limit = _run_cli(["problems", "list", "--limit", "5", "--no-color"])
    assert proc_limit.returncode == 0
    assert re.search(r"Showing 5 of \d+ preset\(s\)", proc_limit.stdout)

    proc_limit_json = _run_cli(["problems", "list", "--limit", "5", "--json"])
    assert proc_limit_json.returncode == 0
    assert len(json.loads(proc_limit_json.stdout)) == 5

    proc_bad_limit = _run_cli(["problems", "list", "--limit", "0"])
    assert proc_bad_limit.returncode == 2

    proc_filtered = _run_cli(
        [
            "problems",
            "list",
            "--list",
            "neetcode-150",
            "--tag",
            "topological-sort",
            "--kind",
            "graph",
            "--json",
        ]
    )
    assert proc_filtered.returncode == 0
    filtered = json.loads(proc_filtered.stdout)
    assert [m["slug"] for m in filtered] == ["course-schedule", "course-schedule-ii"]

    proc_empty = _run_cli(["problems", "list", "--tag", "no-such-tag-xyz"])
    assert proc_empty.returncode == 0
    assert "No curated presets matched" in proc_empty.stdout


@pytest.mark.parametrize(
    "ref",
    [
        "1",
        "two-sum",
        "twoSum",
        "https://leetcode.com/problems/two-sum/description/",
    ],
)
def test_cli_problems_show_valid_and_json(ref: str) -> None:
    proc_text = _run_cli(["problems", "show", ref, "--no-color"])
    assert proc_text.returncode == 0
    assert "#1 Two Sum (two-sum)" in proc_text.stdout
    assert "Signature: def twoSum(" in proc_text.stdout

    proc_json = _run_cli(["problems", "show", ref, "--json"])
    assert proc_json.returncode == 0
    data = json.loads(proc_json.stdout)
    assert data["id"] == 1
    assert data["slug"] == "two-sum"
    assert data["method"] == "twoSum"
    assert data["min_n"] == 2
    assert data["official_max_n"] == 10_000


def test_cli_problems_show_unknown_exits_2() -> None:
    proc = _run_cli(["problems", "show", "not-a-real-preset"])
    assert proc.returncode == 2
    assert "Error:" in proc.stderr
    assert "leetbench problems list" in proc.stderr


def test_cli_problems_show_784_tier2_offline_and_templates_list(
    tmp_path: Path,
) -> None:
    # 1. `problems show 784`
    proc_784_text = _run_cli(["problems", "show", "784", "--no-color"])
    assert proc_784_text.returncode == 0, proc_784_text.stderr
    assert "#784 Letter Case Permutation (letter-case-permutation)" in proc_784_text.stdout
    assert "Tier: curated" in proc_784_text.stdout
    assert "Signature: def letterCasePermutation(s: str) -> List[str]" in proc_784_text.stdout

    proc_784_json = _run_cli(["problems", "show", "784", "--json"])
    assert proc_784_json.returncode == 0, proc_784_json.stderr
    data_784 = json.loads(proc_784_json.stdout)
    assert data_784["id"] == 784
    assert data_784["slug"] == "letter-case-permutation"
    assert data_784["method"] == "letterCasePermutation"
    assert data_784["tier"] == "curated"
    assert data_784["min_n"] == 1
    assert data_784["official_max_n"] == 12

    # 2. `problems show 42 --offline` in isolated cache dir (non-fetching)
    isolated_cache = tmp_path / "isolated_cache"
    cache_env = {"LEETBENCH_CACHE_DIR": str(isolated_cache), "LEETBENCH_OFFLINE": "1"}
    proc_42_text = _run_cli(
        ["problems", "show", "42", "--offline", "--no-color"],
        env_overrides=cache_env,
    )
    assert proc_42_text.returncode == 0, proc_42_text.stderr
    assert "#42 Trapping Rain Water (trapping-rain-water)" in proc_42_text.stdout
    assert "Tier: dataset" in proc_42_text.stdout
    assert "Cached locally: no" in proc_42_text.stdout
    assert not isolated_cache.exists()

    proc_42_json = _run_cli(
        ["problems", "show", "42", "--offline", "--json"],
        env_overrides=cache_env,
    )
    assert proc_42_json.returncode == 0, proc_42_json.stderr
    data_42 = json.loads(proc_42_json.stdout)
    assert data_42["id"] == 42
    assert data_42["slug"] == "trapping-rain-water"
    assert data_42["tier"] == "dataset"
    assert data_42["cached_locally"] is False
    assert data_42["method"] == "trap"
    assert not isolated_cache.exists()

    # 3. `templates list`
    proc_tpl_text = _run_cli(["templates", "list", "--no-color"])
    assert proc_tpl_text.returncode == 0, proc_tpl_text.stderr
    assert "Total: 17 template(s)" in proc_tpl_text.stdout
    assert "string-exp" in proc_tpl_text.stdout

    proc_tpl_json = _run_cli(["templates", "list", "--json"])
    assert proc_tpl_json.returncode == 0, proc_tpl_json.stderr
    tpl_items = json.loads(proc_tpl_json.stdout)
    assert len(tpl_items) == 17


def test_cli_run_user_784_solution_json(tmp_path: Path) -> None:
    sol_path = _write_py(tmp_path, "user_784.py", USER_784_SOLUTION_SOURCE)
    proc = _run_cli(
        [
            "run",
            str(sol_path),
            "-p",
            "letter-case-permutation",
            "--samples",
            "2",
            "--warmup",
            "0",
            "--no-profile",
            "--json",
        ]
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["schema_version"] == "1.0"
    assert payload["validation_passed"] is True
    assert payload["solution"]["method_name"] == "letterCasePermutation"
    assert payload["config"]["problem_id"] == 784
    assert payload["config"]["problem_slug"] == "letter-case-permutation"
    assert payload["config"]["tier"] == "curated"
    assert payload["config"]["sizes"] == [2, 4, 8, 12]
    assert payload["config"]["strata"] == [
        "random",
        "sorted",
        "reverse_sorted",
        "repeated",
        "degenerate",
        "adversarial",
    ]


# ---------------------------------------------------------------------------
# `leetbench run` & `leetbench compare` with `-p/--problem`
# ---------------------------------------------------------------------------


def test_cli_run_and_compare_with_problem_refs_method_default_and_json(
    tmp_path: Path,
) -> None:
    # Multiple public methods on Solution: omitted --method must default to spec.method ("twoSum")
    sol_a = _write_py(
        tmp_path,
        "sol_a.py",
        """
class Solution:
    def helperMethod(self, x: int) -> int:
        return x

    def twoSum(self, nums: list[int], target: int) -> list[int]:
        seen = {}
        for i, v in enumerate(nums):
            if target - v in seen:
                return [seen[target - v], i]
            seen[v] = i
        return []
""",
    )
    sol_b = _write_py(
        tmp_path,
        "sol_b.py",
        """
class Solution:
    def anotherHelper(self) -> int:
        return 0

    def twoSum(self, nums: list[int], target: int) -> list[int]:
        for i in range(len(nums)):
            for j in range(i + 1, len(nums)):
                if nums[i] + nums[j] == target:
                    return [i, j]
        return []
""",
    )

    for ref in ("1", "two-sum", "twoSum", "https://leetcode.com/problems/two-sum/"):
        run_proc = _run_cli(
            [
                "run",
                str(sol_a),
                "-p",
                ref,
                "--sizes",
                "8,16",
                "--strata",
                "random",
                "--samples",
                "3",
                "--warmup",
                "1",
                "--no-profile",
                "--json",
            ]
        )
        assert run_proc.returncode == 0, run_proc.stderr
        payload = json.loads(run_proc.stdout)
        assert payload["schema_version"] == "1.0"
        assert payload["solution"]["method_name"] == "twoSum"
        assert payload["config"]["problem_slug"] == "two-sum"
        assert payload["config"]["sizes"] == [8, 16]

    cmp_proc = _run_cli(
        [
            "compare",
            str(sol_a),
            str(sol_b),
            "--problem",
            "two-sum",
            "--sizes",
            "8,16",
            "--strata",
            "random",
            "--samples",
            "3",
            "--warmup",
            "1",
            "--no-profile",
            "--json",
        ]
    )
    assert cmp_proc.returncode == 0, cmp_proc.stderr
    cmp_payload = json.loads(cmp_proc.stdout)
    assert cmp_payload["schema_version"] == "1.0"
    assert cmp_payload["differential"]["passed"] is True
    assert cmp_payload["solution_a"]["method_name"] == "twoSum"
    assert cmp_payload["solution_b"]["method_name"] == "twoSum"


def test_cli_problem_error_codes_resolution_order_and_size_bounds(
    tmp_path: Path,
) -> None:
    sol = _write_py(
        tmp_path,
        "sol.py",
        ORACLES["house-robber"].valid_source,
    )
    sol_b = _write_py(
        tmp_path,
        "sol_b.py",
        ORACLES["house-robber"].valid_source,
    )

    # 1. No --config, no -p, no nearby config.py -> exit 2
    no_cfg = _run_cli(["run", str(sol)], cwd=tmp_path)
    assert no_cfg.returncode == 2
    assert "Error:" in no_cfg.stderr
    assert "Hint:" in no_cfg.stderr

    # 2. Unknown -p on run and compare -> exit 2 (not 3)
    bad_p_run = _run_cli(["run", str(sol), "-p", "nonexistent-preset"])
    assert bad_p_run.returncode == 2
    bad_p_cmp = _run_cli(["compare", str(sol), str(sol_b), "-p", "nonexistent-preset"])
    assert bad_p_cmp.returncode == 2

    # 3. Mutual exclusion --config and -p -> exit 2
    nearby_cfg = _write_py(
        tmp_path,
        "config.py",
        """
SIZES = [4]
STRATA = ["random"]
def generate(n, rng, stratum):
    return ([1] * n,)
def validate(inputs, output):
    return output == 999999  # intentionally impossible to prove resolution order!
""",
    )
    both = _run_cli(["run", str(sol), "--config", str(nearby_cfg), "-p", "house-robber"])
    assert both.returncode == 2
    assert "mutually exclusive" in both.stderr

    # 4. Resolution order:
    # - omitting both picks nearby config.py (whose validate fails -> exit 5)
    via_nearby = _run_cli(
        ["run", str(sol), "--samples", "2", "--warmup", "0", "--no-profile"],
        cwd=tmp_path,
    )
    assert via_nearby.returncode == 5

    # - passing -p overrides nearby config.py (succeeds -> exit 0)
    via_problem = _run_cli(
        [
            "run",
            str(sol),
            "-p",
            "house-robber",
            "--sizes",
            "5",
            "--strata",
            "random",
            "--samples",
            "2",
            "--warmup",
            "0",
            "--no-profile",
            "--json",
        ],
        cwd=tmp_path,
    )
    assert via_problem.returncode == 0
    assert json.loads(via_problem.stdout)["config"]["problem_slug"] == "house-robber"

    # - passing --config overrides nearby config.py
    good_cfg = _write_py(
        tmp_path,
        "explicit_cfg.py",
        """
SIZES = [5]
STRATA = ["random"]
def generate(n, rng, stratum):
    return ([2] * n,)
def validate(inputs, output):
    return isinstance(output, int)
""",
    )
    via_explicit = _run_cli(
        [
            "run",
            str(sol),
            "--config",
            str(good_cfg),
            "--samples",
            "2",
            "--warmup",
            "0",
            "--no-profile",
            "--json",
        ],
        cwd=tmp_path,
    )
    assert via_explicit.returncode == 0
    assert Path(json.loads(via_explicit.stdout)["config"]["file_path"]).name == "explicit_cfg.py"

    # 5. s < spec.min_n -> exit 3 (two-sum has min_n=2)
    sol_two_sum = _write_py(tmp_path, "two_sum.py", ORACLES["two-sum"].valid_source)
    below_min = _run_cli(
        ["run", str(sol_two_sum), "-p", "two-sum", "--sizes", "1", "--strata", "random"]
    )
    assert below_min.returncode == 3

    # 6. s > spec.official_max_n -> warning on stderr, exit 0 (house-robber official_max_n=100)
    above_max = _run_cli(
        [
            "run",
            str(sol),
            "-p",
            "house-robber",
            "--sizes",
            "10,120",
            "--strata",
            "random",
            "--samples",
            "2",
            "--warmup",
            "0",
            "--no-profile",
            "--no-color",
        ]
    )
    assert above_max.returncode == 0, above_max.stderr
    assert "exceeds official LeetCode constraint max_n=100" in above_max.stderr


def test_cli_recursion_limit_flag(tmp_path: Path) -> None:
    deep_sol = _write_py(
        tmp_path,
        "deep_tree.py",
        """
class Solution:
    def maxDepth(self, root: Optional[TreeNode]) -> int:
        if root is None:
            return 0
        return 1 + max(self.maxDepth(root.left), self.maxDepth(root.right))
""",
    )
    proc_fail = _run_cli(
        [
            "run",
            str(deep_sol),
            "-p",
            "maximum-depth-of-binary-tree",
            "--sizes",
            "1500",
            "--strata",
            "sorted",
            "--samples",
            "2",
            "--warmup",
            "0",
            "--no-profile",
        ]
    )
    assert proc_fail.returncode == 7  # BenchmarkRuntimeError (RecursionError)

    proc_ok = _run_cli(
        [
            "run",
            str(deep_sol),
            "-p",
            "maximum-depth-of-binary-tree",
            "--sizes",
            "1500",
            "--strata",
            "sorted",
            "--samples",
            "2",
            "--warmup",
            "0",
            "--recursion-limit",
            "3000",
            "--no-profile",
            "--no-color",
        ]
    )
    assert proc_ok.returncode == 0, proc_ok.stderr

    proc_bad_lim = _run_cli(
        [
            "run",
            str(deep_sol),
            "-p",
            "maximum-depth-of-binary-tree",
            "--recursion-limit",
            "10",
        ]
    )
    assert proc_bad_lim.returncode == 2


# ---------------------------------------------------------------------------
# `leetbench init --problem <ref> [--standalone]`
# ---------------------------------------------------------------------------


def test_cli_init_problem_thin_and_standalone_immediate_run(tmp_path: Path) -> None:
    # 1. Unknown --problem -> exit 2
    bad_init = _run_cli(["init", str(tmp_path / "bad_dir"), "-p", "no-such-problem"])
    assert bad_init.returncode == 2
    assert "leetbench problems list" in bad_init.stderr

    # 2. Thin wrapper for merge-two-sorted-lists (verifies Optional + ListNode imports & immediate run)
    thin_dir = tmp_path / "thin_merge"
    init_thin = _run_cli(
        ["init", str(thin_dir), "-p", "21", "--no-color"]
    )
    assert init_thin.returncode == 0, init_thin.stderr
    thin_cfg = (thin_dir / "config.py").read_text(encoding="utf-8")
    thin_sol = (thin_dir / "solution.py").read_text(encoding="utf-8")
    assert "from leetbench.problems import get_problem" in thin_cfg
    assert "PROBLEM_SLUG = 'merge-two-sorted-lists'" in thin_cfg
    assert "from typing import Optional" in thin_sol
    assert "from leetbench.structures import ListNode" in thin_sol
    assert "def mergeTwoLists(self, list1: Optional[ListNode], list2: Optional[ListNode]) -> Optional[ListNode]:" in thin_sol

    # Fill in valid oracle and run immediately via auto-discovery (no --config)
    (thin_dir / "solution.py").write_text(
        ORACLES["merge-two-sorted-lists"].valid_source,
        encoding="utf-8",
    )
    run_thin = _run_cli(
        [
            "run",
            "solution.py",
            "--sizes",
            "10,20",
            "--strata",
            "random",
            "--samples",
            "2",
            "--warmup",
            "0",
            "--no-profile",
            "--json",
        ],
        cwd=thin_dir,
    )
    assert run_thin.returncode == 0, run_thin.stderr
    assert json.loads(run_thin.stdout)["validation_passed"] is True

    # 3. Standalone wrapper for two-sum (verifies List import, zero leetbench.problems import, immediate run)
    standalone_dir = tmp_path / "standalone_two_sum"
    init_sa = _run_cli(
        [
            "init",
            str(standalone_dir),
            "-p",
            "two-sum",
            "--standalone",
            "--solution-name",
            "my_two_sum.py",
            "--no-color",
        ]
    )
    assert init_sa.returncode == 0, init_sa.stderr
    sa_cfg = (standalone_dir / "config.py").read_text(encoding="utf-8")
    sa_sol = (standalone_dir / "my_two_sum.py").read_text(encoding="utf-8")
    assert "leetbench.problems" not in sa_cfg
    assert "PROBLEM_SLUG = 'two-sum'" in sa_cfg
    assert "from typing import List" in sa_sol
    assert "def twoSum(self, nums: List[int], target: int) -> List[int]:" in sa_sol

    (standalone_dir / "my_two_sum.py").write_text(
        ORACLES["two-sum"].valid_source,
        encoding="utf-8",
    )
    run_sa = _run_cli(
        [
            "run",
            "my_two_sum.py",
            "--sizes",
            "10,20",
            "--strata",
            "random",
            "--samples",
            "2",
            "--warmup",
            "0",
            "--no-profile",
            "--json",
        ],
        cwd=standalone_dir,
    )
    assert run_sa.returncode == 0, run_sa.stderr
    assert json.loads(run_sa.stdout)["validation_passed"] is True
