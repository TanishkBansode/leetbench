from __future__ import annotations

import ast
import importlib.metadata
import inspect
import os
import random
import re
import subprocess
import sys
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
from leetbench.generators import DEFAULT_STRATA
from leetbench.models import ConfigValidationError
from leetbench.problems import (
    ProblemMeta,
    ProblemNotFoundError,
    ProblemSpec,
    get_problem,
    list_problems,
    parse_leetcode_url,
    resolve_problem_ref,
)
from leetbench.problems._index import _EP_CACHE, _INDEX, _LOADED_CACHE
from leetbench.runner import run_benchmark
from leetbench.structures import clone_value, values_equal
from tests.preset_oracles import (
    ORACLES,
    check_official_constraints,
    compile_solution_class,
)
from tests.preset_oracles.oracles import USER_784_SOLUTION_SOURCE

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
_PROBLEMS_DIR = _SRC_ROOT / "leetbench" / "problems"

_EXPECTED_SLUGS: tuple[str, ...] = (
    "two-sum",
    "3sum",
    "valid-parentheses",
    "merge-two-sorted-lists",
    "remove-duplicates-from-sorted-array",
    "search-in-rotated-sorted-array",
    "group-anagrams",
    "maximum-subarray",
    "merge-intervals",
    "validate-binary-search-tree",
    "maximum-depth-of-binary-tree",
    "best-time-to-buy-and-sell-stock",
    "linked-list-cycle",
    "house-robber",
    "number-of-islands",
    "reverse-linked-list",
    "course-schedule",
    "course-schedule-ii",
    "kth-largest-element-in-an-array",
    "contains-duplicate",
    "product-of-array-except-self",
    "move-zeroes",
    "longest-increasing-subsequence",
    "binary-search",
    "daily-temperatures",
    "letter-case-permutation",
)


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{_SRC_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(_SRC_ROOT)
    )
    return env


def _run_python_snippet(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=_subprocess_env(),
        check=False,
    )


def _invoke_spec_validate(
    spec: ProblemSpec,
    orig_inputs: tuple[Any, ...],
    output: Any,
    final_inputs: tuple[Any, ...],
) -> bool:
    assert spec.validate is not None
    sig = inspect.signature(spec.validate)
    pos_count = sum(
        1
        for p in sig.parameters.values()
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    )
    has_varargs = any(
        p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
    )
    if has_varargs or pos_count >= 3:
        return bool(spec.validate(orig_inputs, output, final_inputs))
    inputs_arg = final_inputs if output is None else orig_inputs
    return bool(spec.validate(inputs_arg, output))


def _invoke_spec_compare(
    spec: ProblemSpec,
    orig_inputs: tuple[Any, ...],
    out_a: Any,
    final_a: tuple[Any, ...],
    out_b: Any,
    final_b: tuple[Any, ...],
) -> bool:
    assert spec.compare_outputs is not None
    sig = inspect.signature(spec.compare_outputs)
    pos_count = sum(
        1
        for p in sig.parameters.values()
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    )
    has_varargs = any(
        p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
    )
    if has_varargs or pos_count >= 5:
        return bool(spec.compare_outputs(orig_inputs, out_a, final_a, out_b, final_b))
    return bool(spec.compare_outputs(orig_inputs, out_a, out_b))


# ---------------------------------------------------------------------------
# Lazy imports, zero network calls, zero third-party deps
# ---------------------------------------------------------------------------


def test_lazy_imports_zero_network_and_zero_runtime_deps() -> None:
    if tomllib is not None:
        pyproject_data = tomllib.loads(
            (_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        )
        assert pyproject_data["project"]["dependencies"] == []

    snippet = """
import socket
import sys
import urllib.request

def _deny_network(*args, **kwargs):
    raise AssertionError("Unexpected network call attempted!")

socket.socket = _deny_network
socket.create_connection = _deny_network
urllib.request.urlopen = _deny_network

import leetbench
import leetbench.problems
from leetbench import list_problems, resolve_problem_ref, parse_leetcode_url

metas = list_problems(list_name="blind-75", tag="array")
assert len(metas) > 0
assert resolve_problem_ref(1).slug == "two-sum"
assert resolve_problem_ref("twoSum").slug == "two-sum"
assert parse_leetcode_url("https://leetcode.com/problems/two-sum/description/") == "two-sum"

preset_mods = [
    name for name in sys.modules
    if name.startswith("leetbench.problems.p")
]
assert preset_mods == [], f"Eagerly imported preset modules: {preset_mods}"

allowed_roots = set(sys.stdlib_module_names) | {
    "leetbench", "encodings", "codecs", "sitecustomize", "usercustomize"
}
non_stdlib = []
for name, mod in sys.modules.items():
    if mod is None:
        continue
    root = name.split(".", 1)[0]
    if root.startswith("_") or root in allowed_roots:
        continue
    non_stdlib.append(name)
assert non_stdlib == [], f"Unexpected non-stdlib runtime imports: {non_stdlib}"
print("LAZY_OK")
"""
    proc = _run_python_snippet(snippet)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "LAZY_OK" in proc.stdout

    cli_snippet = """
import runpy
import socket
import sys
import urllib.request

def _deny_network(*args, **kwargs):
    raise AssertionError("Unexpected network call during CLI problems list!")

socket.socket = _deny_network
socket.create_connection = _deny_network
urllib.request.urlopen = _deny_network

sys.argv = ["leetbench", "problems", "list", "--json"]
try:
    runpy.run_module("leetbench.cli", run_name="__main__")
except SystemExit as exc:
    assert exc.code in (0, None), f"Unexpected exit code: {exc.code}"

preset_mods = [
    name for name in sys.modules
    if name.startswith("leetbench.problems.p")
]
assert preset_mods == [], f"CLI problems list imported preset modules: {preset_mods}"
"""
    cli_proc = _run_python_snippet(cli_snippet)
    assert cli_proc.returncode == 0, (
        f"stderr:\n{cli_proc.stderr}\nstdout:\n{cli_proc.stdout}"
    )


# ---------------------------------------------------------------------------
# Zero-prose / no-judge-test audit across src/leetbench/problems/
# ---------------------------------------------------------------------------


def test_problems_package_has_no_copied_leetcode_prose_or_judge_tests() -> None:
    forbidden_patterns = [
        re.compile(r"\bExample\s+[123]\s*:", re.IGNORECASE),
        re.compile(r"\bConstraints\s*:", re.IGNORECASE),
        re.compile(r"\bFollow[\s-]+up\s*:", re.IGNORECASE),
        re.compile(r"\bGiven\s+an\s+array\s+of\s+integers\b", re.IGNORECASE),
        re.compile(r"\bGiven\s+the\s+head\s+of\s+a\b", re.IGNORECASE),
        re.compile(r"\bGiven\s+the\s+root\s+of\s+a\b", re.IGNORECASE),
        re.compile(r"\bReturn\s+indices\s+of\s+the\s+two\s+numbers\b", re.IGNORECASE),
        re.compile(r"\bYou\s+are\s+given\s+an\b", re.IGNORECASE),
        re.compile(r"\bYou\s+may\s+assume\s+that\s+each\s+input\b", re.IGNORECASE),
        re.compile(r"\bInput\s*:\s*(?:nums|s|head|root|grid|prices)\s*=", re.IGNORECASE),
        re.compile(r"\bExplanation\s*:", re.IGNORECASE),
    ]

    py_files = sorted(_PROBLEMS_DIR.glob("*.py"))
    assert len(py_files) >= 29  # __init__, spec, _index, plus 26 preset modules
    for path in py_files:
        text = path.read_text(encoding="utf-8")
        for pat in forbidden_patterns:
            match = pat.search(text)
            assert match is None, (
                f"Found prose/judge-test pattern {pat.pattern!r} in {path.name}: {match.group(0)!r}"
            )
        tree = ast.parse(text, filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and len(node.value) > 200
            ):
                raise AssertionError(
                    f"Unexpectedly long string literal ({len(node.value)} chars) in {path.name}: {node.value[:80]!r}"
                )


# ---------------------------------------------------------------------------
# Reference resolution, URL parsing, filtering, & entry_points plugin hook
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ref", "expected_slug"),
    [
        (1, "two-sum"),
        ("1", "two-sum"),
        ("0001", "two-sum"),
        ("#1", "two-sum"),
        ("lc1", "two-sum"),
        ("lc-1", "two-sum"),
        ("LC0001", "two-sum"),
        ("LC-0001", "two-sum"),
        ("two-sum", "two-sum"),
        ("two_sum", "two-sum"),
        ("twoSum", "two-sum"),
        ("Two Sum", "two-sum"),
        ("1-two-sum", "two-sum"),
        ("0001-two-sum", "two-sum"),
        ("3sum", "3sum"),
        ("three-sum", "3sum"),
        ("three_sum", "3sum"),
        ("threeSum", "3sum"),
        ("lis", "longest-increasing-subsequence"),
        ("lengthOfLIS", "longest-increasing-subsequence"),
        ("https://leetcode.com/problems/two-sum/description/", "two-sum"),
        ("https://www.leetcode.com/problems/two-sum/", "two-sum"),
        (
            "http://leetcode.com/problems/two-sum/submissions/123/?envType=study-plan-v2",
            "two-sum",
        ),
        ("https://leetcode.cn/problems/two-sum/#editorial", "two-sum"),
        ("leetcode.com/problems/two-sum/", "two-sum"),
        ("www.leetcode.cn/problems/binary-search/description/?q=1", "binary-search"),
    ],
)
def test_resolve_problem_ref_variants(ref: str | int, expected_slug: str) -> None:
    meta = resolve_problem_ref(ref)
    assert isinstance(meta, ProblemMeta)
    assert meta.slug == expected_slug


@pytest.mark.parametrize(
    ("raw_url", "expected"),
    [
        ("https://leetcode.com/problems/two-sum/description/", "two-sum"),
        ("https://www.leetcode.com/problems/3sum/?envType=list", "3sum"),
        ("https://leetcode.cn/problems/two-sum/#solution", "two-sum"),
        ("leetcode.com/problems/course-schedule-ii/", "course-schedule-ii"),
        ("www.leetcode.cn/problems/move-zeroes/submissions/", "move-zeroes"),
        ("", None),
        ("not-a-url", None),
        ("ftp://leetcode.com/problems/two-sum/", None),
        ("https://evil-leetcode.com/problems/two-sum/", None),
        ("https://leetcode.com/explore/", None),
        ("https://leetcode.com/contest/weekly-contest-1/", None),
        ("https://leetcode.com/problems/", None),
    ],
)
def test_parse_leetcode_url(raw_url: str, expected: str | None) -> None:
    assert parse_leetcode_url(raw_url) == expected


def test_parse_leetcode_url_non_str() -> None:
    assert parse_leetcode_url(None) is None  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_ref",
    [
        999999,
        0,
        -1,
        True,
        "",
        "   ",
        "nonexistent-problem",
        "https://leetcode.com/problems/does-not-exist-xyz/",
        "https://example.com/problems/two-sum/",
    ],
)
def test_resolve_and_get_problem_unknown_raises_problem_not_found(bad_ref: Any) -> None:
    with pytest.raises(ProblemNotFoundError) as exc_info:
        resolve_problem_ref(bad_ref)
    assert isinstance(exc_info.value, ConfigValidationError)

    with pytest.raises(ProblemNotFoundError):
        get_problem(bad_ref)


def test_list_problems_catalog_sorting_and_filters() -> None:
    curated_metas = list_problems(tier="curated")
    assert len(curated_metas) == 26
    assert [m.slug for m in curated_metas] == sorted(
        _EXPECTED_SLUGS, key=lambda slug: _INDEX[slug].id
    )
    assert [m.id for m in curated_metas] == sorted(m.id for m in curated_metas)
    assert any(
        m.id == 784 and m.slug == "letter-case-permutation" and m.tier == "curated"
        for m in curated_metas
    )

    all_metas = list_problems()
    assert len(all_metas) >= 2869
    assert [m.id for m in all_metas] == sorted(m.id for m in all_metas)
    assert len({m.slug for m in all_metas}) == len(all_metas)

    dataset_metas = list_problems(tier="dataset")
    dataset_slugs = {m.slug for m in dataset_metas}
    assert len(curated_metas) + len(dataset_metas) == len(all_metas)
    assert "letter-case-permutation" not in dataset_slugs
    assert "two-sum" not in dataset_slugs
    assert resolve_problem_ref(784).tier == "curated"
    assert resolve_problem_ref("letter-case-permutation").tier == "curated"
    assert resolve_problem_ref(1).tier == "curated"
    for ambiguous in ("search", "merge"):
        with pytest.raises(ProblemNotFoundError):
            resolve_problem_ref(ambiguous)
    assert get_problem("merge-intervals").input_type == "interval_list"

    # p0098 adversarial must stay safe when root.right is None
    p98 = get_problem("validate-binary-search-tree")
    assert p98.generate(1, random.Random(1), "adversarial")[0] is not None
    # Also verify left-only subtree path directly doesn't crash and creates invalid BST
    from leetbench.structures import TreeNode
    left_only = TreeNode(10, left=TreeNode(5, right=TreeNode(8)))
    from unittest.mock import patch
    with patch("leetbench.problems.p0098_validate_bst.gen_bst", return_value=left_only):
        (adv_tree,) = p98.generate(3, random.Random(1), "adversarial")
        assert adv_tree is not None and p98.validate((adv_tree,), False) is True

    blind = list_problems(list_name="BLIND-75")
    assert len(blind) == 19
    assert all("blind-75" in m.lists for m in blind)

    graphs_curated = list_problems(kind="GRAPH", tier="curated")
    assert [m.slug for m in graphs_curated] == ["course-schedule", "course-schedule-ii"]
    assert len(list_problems(kind="GRAPH")) >= 2

    trees_curated = list_problems(tag="Binary-Tree", tier="curated")
    assert [m.slug for m in trees_curated] == [
        "validate-binary-search-tree",
        "maximum-depth-of-binary-tree",
    ]
    assert len(list_problems(tag="Binary-Tree")) >= 2

    assert list_problems(tag="nonexistent-tag") == []


def test_entry_points_plugin_hook_valid_and_invalid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    load_calls: list[str] = []

    custom_spec = ProblemSpec(
        id=9901,
        slug="custom-plugin-sum",
        title="Custom Plugin Sum",
        difficulty="Easy",
        kind="array",
        tags=("array",),
        lists=(),
        aliases=(),
        method="solve",
        param_names=("nums",),
        param_types=("List[int]",),
        return_type="int",
        prelude=(),
        input_type="integer_list",
        n_meaning="length of nums",
        official_constraints={"min_n": 1, "max_n": 1000},
        min_n=1,
        official_max_n=1000,
        default_sizes=(10, 50),
        strata=DEFAULT_STRATA,
        generate=lambda n, rng, stratum="random": ([1] * n,),
        validate=lambda inputs, output: output == sum(inputs[0]),
    )

    class _FakeEP:
        def __init__(self, name: str, payload: Any) -> None:
            self.name = name
            self._payload = payload

        def load(self) -> Any:
            load_calls.append(self.name)
            return self._payload

    fake_eps = [
        _FakeEP("unused-other-plugin", object()),
        _FakeEP("custom-plugin-sum", custom_spec),
        _FakeEP("broken-plugin", "not-a-problem-spec"),
    ]

    def _fake_entry_points(*, group: str = "") -> list[_FakeEP]:
        assert group == "leetbench.problems"
        return fake_eps

    monkeypatch.setattr(importlib.metadata, "entry_points", _fake_entry_points)
    try:
        loaded = get_problem("custom_plugin_sum")
        assert loaded is custom_spec
        assert load_calls == ["custom-plugin-sum"]

        with pytest.raises(ConfigValidationError) as exc_info:
            get_problem("broken-plugin")
        assert not isinstance(exc_info.value, ProblemNotFoundError)
        assert load_calls == ["custom-plugin-sum", "broken-plugin"]

        with pytest.raises(ProblemNotFoundError):
            get_problem("still-missing-plugin")
    finally:
        _EP_CACHE.pop("custom-plugin-sum", None)
        _EP_CACHE.pop("broken-plugin", None)
        _LOADED_CACHE.pop("custom-plugin-sum", None)


# ---------------------------------------------------------------------------
# All 26 presets x 6 strata: determinism, constraints, standalone, oracles
# ---------------------------------------------------------------------------


def test_preset_catalog_and_oracle_coverage() -> None:
    assert set(_INDEX.keys()) == set(_EXPECTED_SLUGS)
    assert set(ORACLES.keys()) == set(_EXPECTED_SLUGS)


@pytest.mark.parametrize("slug", _EXPECTED_SLUGS)
def test_preset_determinism_constraints_and_oracles_across_all_strata(slug: str) -> None:
    spec = get_problem(slug)
    oracle = ORACLES[slug]
    assert spec.id == oracle.id
    assert spec.method == oracle.method
    assert spec.strata == DEFAULT_STRATA
    assert spec.validate is not None

    valid_cls = compile_solution_class(oracle.valid_source)
    buggy_classes = {
        name: compile_solution_class(src)
        for name, src in oracle.buggy_sources.items()
    }
    assert len(buggy_classes) >= 1

    # Check sizes: min_n and all default_sizes for constraints & determinism;
    # validate/compare oracle at min_n and representative default_sizes (min & max).
    constraint_sizes = sorted({spec.min_n, *spec.default_sizes})
    oracle_sizes = sorted({spec.min_n, spec.default_sizes[0], spec.default_sizes[-1]})

    for stratum in spec.strata:
        for n in constraint_sizes:
            inputs_1 = spec.generate(n, random.Random(42), stratum)
            inputs_2 = spec.generate(n, random.Random(42), stratum)
            assert values_equal(inputs_1, inputs_2), (
                f"{slug} ({stratum}, n={n}) not deterministic across identical seeds"
            )
            check_official_constraints(slug, inputs_1, n, stratum)

        for n in oracle_sizes:
            orig_inputs = spec.generate(n, random.Random(100 + n), stratum)
            call_args = clone_value(orig_inputs)
            out_valid = getattr(valid_cls(), spec.method)(*call_args)
            assert _invoke_spec_validate(spec, orig_inputs, out_valid, call_args) is True, (
                f"Valid oracle failed spec.validate for {slug} ({stratum}, n={n})"
            )

            if spec.compare_outputs is not None:
                call_args_2 = clone_value(orig_inputs)
                out_valid_2 = getattr(valid_cls(), spec.method)(*call_args_2)
                assert (
                    _invoke_spec_compare(
                        spec, orig_inputs, out_valid, call_args, out_valid_2, call_args_2
                    )
                    is True
                ), f"Valid oracle failed spec.compare_outputs for {slug} ({stratum}, n={n})"

            for bug_name, buggy_cls in buggy_classes.items():
                bug_args = clone_value(orig_inputs)
                out_buggy = getattr(buggy_cls(), spec.method)(*bug_args)
                assert (
                    _invoke_spec_validate(spec, orig_inputs, out_buggy, bug_args)
                    is False
                ), (
                    f"Buggy oracle {bug_name!r} unexpectedly passed spec.validate "
                    f"for {slug} ({stratum}, n={n})"
                )


def test_all_presets_standalone_config_py_isolation_and_equivalence() -> None:
    standalone_sources: dict[str, str] = {}
    for slug in _EXPECTED_SLUGS:
        spec = get_problem(slug)
        src = BenchmarkConfig.from_preset(slug).to_config_py(standalone=True)
        assert "leetbench.problems" not in src
        assert f"PROBLEM_SLUG = {slug!r}" in src
        compile(src, f"<standalone:{slug}>", "exec")
        standalone_sources[slug] = src

        ns: dict[str, Any] = {}
        exec(compile(src, f"<standalone:{slug}>", "exec"), ns)
        gen_fn = ns["generate"]
        for stratum in spec.strata:
            got = gen_fn(spec.min_n, random.Random(77), stratum)
            expected = spec.generate(spec.min_n, random.Random(77), stratum)
            assert values_equal(got, expected)

    # Verify in a fresh subprocess that executing all 26 standalone configs
    # never imports any leetbench.problems.p* preset module or calls get_problem.
    payload_repr = repr(standalone_sources)
    sub_code = f"""
import random
import sys

sources = {payload_repr}
for slug, src in sources.items():
    assert "leetbench.problems" not in src
    ns = {{}}
    exec(compile(src, f"<standalone:{{slug}}>", "exec"), ns)
    min_n = ns["MIN_N"]
    for stratum in ns["STRATA"]:
        out = ns["generate"](min_n, random.Random(7), stratum)
        assert isinstance(out, tuple)

preset_mods = [m for m in sys.modules if m.startswith("leetbench.problems.p")]
assert preset_mods == [], f"Standalone config imported preset modules: {{preset_mods}}"
print("STANDALONE_OK")
"""
    proc = _run_python_snippet(sub_code)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "STANDALONE_OK" in proc.stdout


def test_user_784_solution_passes_run_benchmark_across_all_strata(
    tmp_path: Path,
) -> None:
    sol_path = tmp_path / "user_784.py"
    sol_path.write_text(USER_784_SOLUTION_SOURCE, encoding="utf-8")

    spec = get_problem("letter-case-permutation")
    result = run_benchmark(
        sol_path,
        spec,
        strata=DEFAULT_STRATA,
        samples=2,
        warmup=0,
        profile=False,
    )
    assert result.validation_passed is True
    assert result.cases_validated == len(spec.default_sizes) * len(DEFAULT_STRATA) * 3
    assert {m.stratum for m in result.measurements} == set(DEFAULT_STRATA)
    assert {m.size for m in result.measurements} == set(spec.default_sizes)
