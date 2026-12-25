from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

import pytest

from leetbench import _worker
from leetbench.cli import _CONFIG_TEMPLATE
from leetbench.config_api import BenchmarkConfig
from leetbench.discovery import load_config, load_config_ref, parse_module_attr_ref
from leetbench.models import (
    BenchmarkRuntimeError,
    ConfigSummary,
    ConfigValidationError,
    LoadedConfig,
)
from leetbench.reporting import to_json_dict
from leetbench.runner import compare_solutions, run_benchmark
from tests.preset_oracles import check_official_constraints

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_py(tmp_path: Path, name: str, code: str) -> Path:
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(code, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# VAR_POSITIONAL (*args) handling in _worker.py
# ---------------------------------------------------------------------------


def test_worker_positional_arity_info_and_varargs_routing() -> None:
    def val_star(*args: Any) -> tuple[Any, ...]:
        return args

    def val_two_plus_star(orig: Any, out: Any, *rest: Any) -> tuple[Any, ...]:
        return (orig, out, *rest)

    def val_two(inputs: Any, output: Any) -> tuple[Any, ...]:
        return (inputs, output)

    def val_four(a: Any, b: Any, c: Any, d: Any) -> bool:
        return True

    assert _worker._positional_arity_info(val_star) == (0, None)
    assert _worker._positional_arity_info(val_two_plus_star) == (2, None)
    assert _worker._positional_arity_info(val_two) == (2, 2)
    assert _worker._positional_arity_info(val_four) == (4, 4)

    assert _worker._accepts_arity(0, None, 3) is True
    assert _worker._accepts_arity(2, None, 3) is True
    assert _worker._accepts_arity(2, 2, 3) is False
    assert _worker._accepts_arity(2, 2, 2) is True

    seen_calls: list[tuple[str, tuple[Any, ...]]] = []

    def cap_val_star(*args: Any) -> bool:
        seen_calls.append(("val_star", args))
        return len(args) == 3

    def cap_val_two_star(orig: Any, out: Any, *rest: Any) -> bool:
        seen_calls.append(("val_two_star", (orig, out, *rest)))
        return len(rest) == 1

    def cap_val_two(inputs: Any, out: Any) -> bool:
        seen_calls.append(("val_two", (inputs, out)))
        return True

    def cap_cmp_star(*args: Any) -> bool:
        seen_calls.append(("cmp_star", args))
        return len(args) == 5

    def cap_cmp_two_star(orig: Any, out_a: Any, *rest: Any) -> bool:
        seen_calls.append(("cmp_two_star", (orig, out_a, *rest)))
        return len(rest) == 3

    def cap_cmp_three(orig: Any, out_a: Any, out_b: Any) -> bool:
        seen_calls.append(("cmp_three", (orig, out_a, out_b)))
        return True

    orig = ([1, 2],)
    final_a = ([2, 1],)
    final_b = ([2, 1],)

    assert _worker._call_validate(cap_val_star, orig, 42, final_a) is True
    assert _worker._call_validate(cap_val_two_star, orig, 42, final_a) is True
    assert _worker._call_validate(cap_val_two, orig, None, final_a) is True
    assert _worker._call_validate(cap_val_two, orig, 42, final_a) is True

    assert _worker._call_compare_outputs(cap_cmp_star, orig, 1, final_a, 1, final_b) is True
    assert _worker._call_compare_outputs(cap_cmp_two_star, orig, 1, final_a, 1, final_b) is True
    assert _worker._call_compare_outputs(cap_cmp_three, orig, 1, final_a, 1, final_b) is True

    assert seen_calls == [
        ("val_star", (orig, 42, final_a)),
        ("val_two_star", (orig, 42, final_a)),
        ("val_two", (final_a, None)),
        ("val_two", (orig, 42)),
        ("cmp_star", (orig, 1, final_a, 1, final_b)),
        ("cmp_two_star", (orig, 1, final_a, 1, final_b)),
        ("cmp_three", (orig, 1, 1)),
    ]

    with pytest.raises(ConfigValidationError):
        _worker._call_validate(val_four, orig, 1, final_a)
    with pytest.raises(ConfigValidationError):
        _worker._call_compare_outputs(val_two, orig, 1, final_a, 1, final_b)


def test_varargs_validate_and_compare_outputs_e2e(tmp_path: Path) -> None:
    cfg = _write_py(
        tmp_path,
        "varargs_cfg.py",
        """
SIZES = [4, 8]
STRATA = ["random"]

def generate(n, rng, stratum):
    return ([rng.randint(1, 50) for _ in range(n)],)

def validate(*args):
    assert len(args) == 3, f"Expected 3 args, got {len(args)}"
    orig_inputs, output, final_inputs = args
    return output is None and final_inputs[0] == sorted(orig_inputs[0])

def compare_outputs(orig_inputs, out_a, *rest):
    assert len(rest) == 3, f"Expected 5 total args (3 in *rest), got {2 + len(rest)}"
    final_a, out_b, final_b = rest
    return out_a is None and out_b is None and final_a[0] == final_b[0]
""",
    )
    sol_a = _write_py(
        tmp_path,
        "sol_a.py",
        """
class Solution:
    def sortInPlace(self, nums: list[int]) -> None:
        nums.sort()
""",
    )
    sol_b = _write_py(
        tmp_path,
        "sol_b.py",
        """
class Solution:
    def sortInPlace(self, nums: list[int]) -> None:
        nums[:] = sorted(nums)
""",
    )

    run_res = run_benchmark(sol_a, cfg, samples=3, warmup=1, profile=False)
    assert run_res.validation_passed is True

    cmp_res = compare_solutions(sol_a, sol_b, cfg, samples=3, warmup=1, profile=False)
    assert cmp_res.differential.passed is True
    assert cmp_res.differential.used_validator is True
    assert cmp_res.differential.used_custom_comparator is True


# ---------------------------------------------------------------------------
# Tagged config_ref transport across all 6 worker modes & legacy config_path
# ---------------------------------------------------------------------------


def test_parse_module_attr_ref_rsplit_colon_and_errors(tmp_path: Path) -> None:
    # Importable module path
    spec = parse_module_attr_ref("leetbench.problems.p0001_two_sum:PROBLEM_SPEC")
    assert spec.slug == "two-sum"

    # File path containing a colon in parent directory name (tests rsplit(":", 1))
    colon_dir = tmp_path / "dir:with:colon"
    cfg_file = _write_py(
        colon_dir,
        "mod_cfg.py",
        """
from leetbench import BenchmarkConfig
MY_CFG = BenchmarkConfig.from_preset("two-sum").with_sizes([4, 8]).with_strata(["random"])
BAD_OBJ = 123
""",
    )
    loaded = parse_module_attr_ref(f"{cfg_file}:MY_CFG")
    assert isinstance(loaded, BenchmarkConfig)
    assert loaded.sizes == (4, 8)

    for bad in (
        "no_colon",
        ":MY_CFG",
        f"{cfg_file}:",
        f"{cfg_file}:123bad",
        f"{cfg_file}:MISSING",
        f"{cfg_file}:BAD_OBJ",
    ):
        with pytest.raises(ConfigValidationError):
            parse_module_attr_ref(bad)


def test_worker_all_six_modes_with_config_ref_and_legacy_config_path(
    tmp_path: Path,
) -> None:
    sol_a = _write_py(
        tmp_path,
        "sol_a.py",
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
    sol_b = _write_py(
        tmp_path,
        "sol_b.py",
        """
class Solution:
    def twoSum(self, nums: list[int], target: int) -> list[int]:
        for i in range(len(nums)):
            for j in range(i + 1, len(nums)):
                if nums[i] + nums[j] == target:
                    return [i, j]
        return []
""",
    )
    cfg_file = _write_py(
        tmp_path,
        "cfg.py",
        """
from leetbench import BenchmarkConfig
from leetbench.generators import DEFAULT_STRATA
from leetbench.validators import validate_two_sum

SIZES = [6, 12]
STRATA = ["random"]

def generate(n, rng, stratum):
    nums = [1] * n
    nums[0] = 400_000_001
    nums[-1] = 400_000_003
    return (nums, 800_000_004)

validate = validate_two_sum
MOD_CFG = BenchmarkConfig.from_preset("two-sum").with_sizes([6, 12]).with_strata(["random"])
""",
    )

    refs: list[dict[str, Any]] = [
        {"config_ref": {"kind": "preset", "problem": "two-sum", "sizes": [6], "strata": ["random"]}},
        {"config_ref": {"kind": "module", "target": f"{cfg_file}:MOD_CFG"}},
        {"config_ref": {"kind": "file", "path": str(cfg_file)}},
        {"config_path": str(cfg_file)},  # legacy config_path-only worker request
    ]

    for idx, cfg_kw in enumerate(refs):
        status_path = tmp_path / f"status_{idx}.json"

        val_res = _worker._dispatch(
            {
                "mode": "validate_single",
                "solution_path": str(sol_a),
                "size": 6,
                "stratum": "random",
                "seed": 42,
                "cases_per_stratum": 2,
                **cfg_kw,
            },
            status_path,
        )
        assert val_res == {"ok": True, "cases_validated": 2}

        meas_res = _worker._dispatch(
            {
                "mode": "measure_single",
                "solution_path": str(sol_a),
                "size": 6,
                "stratum": "random",
                "samples": 3,
                "warmup": 1,
                "seed": 42,
                **cfg_kw,
            },
            status_path,
        )
        assert meas_res["ok"] is True and len(meas_res["raw_ns"]) == 3

        op_res = _worker._dispatch(
            {
                "mode": "opcodes_single",
                "solution_path": str(sol_a),
                "size": 6,
                "stratum": "random",
                "seed": 42,
                **cfg_kw,
            },
            status_path,
        )
        assert op_res["ok"] is True and op_res["agreed"] is True

        prof_res = _worker._dispatch(
            {
                "mode": "profile_single",
                "solution_path": str(sol_a),
                "size": 6,
                "stratum": "random",
                "seed": 42,
                **cfg_kw,
            },
            status_path,
        )
        assert prof_res["ok"] is True

        diff_res = _worker._dispatch(
            {
                "mode": "differential_pair",
                "solution_a_path": str(sol_a),
                "solution_b_path": str(sol_b),
                "size": 6,
                "stratum": "random",
                "seed": 42,
                "cases_per_stratum": 2,
                **cfg_kw,
            },
            status_path,
        )
        assert diff_res == {"ok": True, "cases_checked": 2}

        cmp_res = _worker._dispatch(
            {
                "mode": "compare_pair",
                "solution_a_path": str(sol_a),
                "solution_b_path": str(sol_b),
                "size": 6,
                "stratum": "random",
                "samples": 3,
                "warmup": 1,
                "seed": 42,
                **cfg_kw,
            },
            status_path,
        )
        assert cmp_res["ok"] is True and len(cmp_res["raw_a_ns"]) == 3


def test_runner_e2e_preset_and_module_config_ref_with_opcodes_profile_aa_and_schema(
    tmp_path: Path,
) -> None:
    sol_a = _write_py(
        tmp_path,
        "sol_a.py",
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
    sol_b = _write_py(
        tmp_path,
        "sol_b.py",
        """
class Solution:
    def twoSum(self, nums: list[int], target: int) -> list[int]:
        for i in range(len(nums)):
            for j in range(i + 1, len(nums)):
                if nums[i] + nums[j] == target:
                    return [i, j]
        return []
""",
    )

    run_res = run_benchmark(
        sol_a,
        "preset:two-sum",
        sizes=[10, 40, 160, 640],
        strata=["random"],
        samples=5,
        warmup=1,
        profile=True,
    )
    assert run_res.validation_passed is True
    assert run_res.profile.enabled is True and run_res.profile.error is None
    assert all(m.opcodes is not None and m.opcodes.measured for m in run_res.measurements)
    assert run_res.config.config_ref is not None
    assert run_res.config.config_ref["kind"] == "preset"
    assert run_res.config.problem_id == 1
    assert run_res.config.problem_slug == "two-sum"
    run_json = to_json_dict(run_res)
    assert run_json["schema_version"] == "1.0"
    assert json.loads(json.dumps(run_json))["schema_version"] == "1.0"

    cmp_res = compare_solutions(
        sol_a,
        sol_b,
        "leetbench.problems.p0001_two_sum:PROBLEM_SPEC",
        sizes=[10, 40],
        strata=["random"],
        samples=5,
        warmup=1,
        profile=True,
    )
    assert cmp_res.differential.passed is True
    assert cmp_res.aa_noise_floor is not None and cmp_res.aa_noise_floor >= 0.05
    assert cmp_res.profile_a.enabled is True and cmp_res.profile_b.enabled is True
    assert cmp_res.config.config_ref is not None
    assert cmp_res.config.config_ref["kind"] == "module"
    cmp_json = to_json_dict(cmp_res)
    assert cmp_json["schema_version"] == "1.0"


def test_models_additive_fields_backward_compatible_construction() -> None:
    lc = LoadedConfig(
        file_path="cfg.py",
        sizes=[10],
        strata=["random"],
        generate_arity=3,
        has_validate=False,
        has_compare_outputs=False,
        input_type=None,
        generate_fn=lambda n, r, s: ([],),
    )
    assert lc.config_ref is None
    assert lc.problem_id is None
    assert lc.problem_slug is None
    assert lc.official_constraints is None
    assert lc.min_n == 1
    assert lc.official_max_n is None

    cs = ConfigSummary(
        file_path="cfg.py",
        sizes=[10],
        strata=["random"],
        samples=5,
        warmup=1,
        seed=42,
        timeout_s=10.0,
        has_validate=False,
        has_compare_outputs=False,
        input_type=None,
    )
    assert cs.config_ref is None
    assert cs.problem_id is None
    assert cs.problem_slug is None
    assert cs.official_constraints is None
    assert cs.sizes_explicit is True


# ---------------------------------------------------------------------------
# Opt-in recursion_limit & finally restoration
# ---------------------------------------------------------------------------


def test_recursion_limit_enables_deep_recursion_restores_and_validates(
    tmp_path: Path,
) -> None:
    deep_sol = _write_py(
        tmp_path,
        "deep_sol.py",
        """
class Solution:
    def maxDepth(self, root: Optional[TreeNode]) -> int:
        if root is None:
            return 0
        return 1 + max(self.maxDepth(root.left), self.maxDepth(root.right))
""",
    )
    deep_sol_b = _write_py(
        tmp_path,
        "deep_sol_b.py",
        """
from collections import deque

class Solution:
    def maxDepth(self, root: Optional[TreeNode]) -> int:
        if root is None:
            return 0
        q = deque([root])
        d = 0
        while q:
            d += 1
            for _ in range(len(q)):
                node = q.popleft()
                if node.left:
                    q.append(node.left)
                if node.right:
                    q.append(node.right)
        return d
""",
    )

    # Without elevated recursion_limit, skewed tree of size 1500 hits RecursionError
    with pytest.raises(BenchmarkRuntimeError, match="RecursionError"):
        run_benchmark(
            deep_sol,
            "preset:maximum-depth-of-binary-tree",
            sizes=[1500],
            strata=["sorted"],
            samples=2,
            warmup=0,
            profile=False,
        )

    res = run_benchmark(
        deep_sol,
        "preset:maximum-depth-of-binary-tree",
        sizes=[1500],
        strata=["sorted"],
        samples=2,
        warmup=0,
        recursion_limit=3000,
        profile=False,
    )
    assert res.validation_passed is True

    cmp_res = compare_solutions(
        deep_sol,
        deep_sol_b,
        "preset:maximum-depth-of-binary-tree",
        sizes=[1500],
        strata=["sorted"],
        samples=3,
        warmup=0,
        recursion_limit=3000,
        profile=False,
    )
    assert cmp_res.differential.passed is True

    # Invalid recursion_limit rejected by runner
    for bad_limit in (49, 0, -10, True, False):
        with pytest.raises(ValueError):
            run_benchmark(
                deep_sol_b,
                "preset:maximum-depth-of-binary-tree",
                sizes=[10],
                strata=["random"],
                recursion_limit=bad_limit,  # type: ignore[arg-type]
                profile=False,
            )

    # _dispatch restores sys.getrecursionlimit() in finally: on both success and failure
    orig_limit = sys.getrecursionlimit()
    target_limit = orig_limit + 500
    status_path = tmp_path / "status.json"
    ok_res = _worker._dispatch(
        {
            "mode": "validate_single",
            "solution_path": str(deep_sol_b),
            "config_ref": {
                "kind": "preset",
                "problem": "maximum-depth-of-binary-tree",
                "sizes": [10],
                "strata": ["random"],
            },
            "size": 10,
            "stratum": "random",
            "seed": 42,
            "cases_per_stratum": 1,
            "recursion_limit": target_limit,
        },
        status_path,
    )
    assert ok_res["ok"] is True
    assert sys.getrecursionlimit() == orig_limit

    with pytest.raises(ConfigValidationError):
        _worker._dispatch(
            {
                "mode": "unknown_mode",
                "recursion_limit": target_limit,
            },
            status_path,
        )
    assert sys.getrecursionlimit() == orig_limit

    with pytest.raises(ConfigValidationError):
        _worker._dispatch({"mode": "validate_single", "recursion_limit": 49}, status_path)
    with pytest.raises(ConfigValidationError):
        _worker._dispatch({"mode": "validate_single", "recursion_limit": True}, status_path)


# ---------------------------------------------------------------------------
# Official constraint compliance for updated examples & cli._CONFIG_TEMPLATE
# ---------------------------------------------------------------------------


def test_examples_01_02_04_and_cli_template_obey_official_constraints() -> None:
    checks = [
        (_REPO_ROOT / "examples" / "01_linear_vs_binary_search" / "config.py", "binary-search"),
        (_REPO_ROOT / "examples" / "02_quadratic_vs_linear" / "config.py", "two-sum"),
        (_REPO_ROOT / "examples" / "04_multiple_valid_outputs" / "config.py", "course-schedule-ii"),
    ]
    for cfg_path, slug in checks:
        loaded = load_config(cfg_path)
        assert loaded.official_constraints is not None
        assert loaded.official_max_n is not None
        assert all(loaded.min_n <= s <= loaded.official_max_n for s in loaded.sizes)
        for stratum in loaded.strata:
            for n in loaded.sizes:
                inputs = loaded.generate_fn(n, random.Random(42 + n), stratum)
                check_official_constraints(slug, inputs, n, stratum)

    ns: dict[str, Any] = {}
    exec(compile(_CONFIG_TEMPLATE, "<cli_config_template>", "exec"), ns)
    assert isinstance(ns["OFFICIAL_CONSTRAINTS"], dict)
    assert ns["MIN_N"] == 2
    assert ns["OFFICIAL_MAX_N"] == 10_000
    for stratum in ns["STRATA"]:
        for n in (2, 20, 250):
            inputs = ns["generate"](n, random.Random(99 + n), stratum)
            check_official_constraints("two-sum", inputs, n, stratum)
