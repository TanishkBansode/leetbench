from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
_EXAMPLES_DIR = _REPO_ROOT / "examples"

REQUIRED_SECTIONS = (
    "1. Overview",
    "2. Performance measurements",
    "3. Scaling analysis",
    "4. Code diagnostics",
    "5. Conclusions",
)


def _run_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{_SRC_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(_SRC_ROOT)
    )
    return subprocess.run(
        [sys.executable, "-m", "leetbench.cli", *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


@pytest.mark.parametrize(
    ("example_dir", "sol_a", "sol_b"),
    [
        ("01_linear_vs_binary_search", "linear_search.py", "binary_search.py"),
        ("02_quadratic_vs_linear", "quadratic_two_sum.py", "linear_two_sum.py"),
        ("03_list_vs_deque_queue", "list_queue.py", "deque_queue.py"),
        ("04_multiple_valid_outputs", "solution_a.py", "solution_b.py"),
    ],
)
def test_examples_run_and_compare_e2e(
    tmp_path: Path, example_dir: str, sol_a: str, sol_b: str
) -> None:
    ex_path = _EXAMPLES_DIR / example_dir
    cfg_path = ex_path / "config.py"
    sol_a_path = ex_path / sol_a
    sol_b_path = ex_path / sol_b

    # 1. `leetbench run` with text report + --json-out
    run_json_path = tmp_path / f"{example_dir}_run.json"
    proc_run = _run_cli(
        [
            "run",
            str(sol_a_path),
            "--config",
            str(cfg_path),
            "--samples",
            "5",
            "--warmup",
            "1",
            "--json-out",
            str(run_json_path),
        ]
    )
    assert proc_run.returncode == 0, proc_run.stderr
    for sec in REQUIRED_SECTIONS:
        assert sec in proc_run.stdout
    run_payload = json.loads(run_json_path.read_text(encoding="utf-8"))
    assert run_payload["schema_version"] == "1.0"
    assert run_payload["report_type"] == "run"
    assert run_payload["validation_passed"] is True

    # 2. `leetbench compare` with --json
    proc_cmp_json = _run_cli(
        [
            "compare",
            str(sol_a_path),
            str(sol_b_path),
            "--config",
            str(cfg_path),
            "--samples",
            "5",
            "--warmup",
            "1",
            "--json",
        ]
    )
    assert proc_cmp_json.returncode == 0, proc_cmp_json.stderr
    cmp_payload = json.loads(proc_cmp_json.stdout)
    assert cmp_payload["schema_version"] == "1.0"
    assert cmp_payload["report_type"] == "compare"
    assert cmp_payload["differential"]["passed"] is True

    # 3. `leetbench compare` with readable 5-section text report
    proc_cmp_text = _run_cli(
        [
            "compare",
            str(sol_a_path),
            str(sol_b_path),
            "--config",
            str(cfg_path),
            "--samples",
            "5",
            "--warmup",
            "1",
        ]
    )
    assert proc_cmp_text.returncode == 0, proc_cmp_text.stderr
    for sec in REQUIRED_SECTIONS:
        assert sec in proc_cmp_text.stdout

    # Example-specific assertions
    if example_dir == "02_quadratic_vs_linear":
        assert cmp_payload["config"]["sizes"] == [250, 500, 1000, 2000, 4000]
        assert cmp_payload["overall_winner"] == "B"
        # linear_two_sum.py (sol_b) must never misclassify as O(sqrt N)
        for sr in cmp_payload["scaling_b"]:
            assert sr["classification"] != "O(sqrt N)"
    elif example_dir == "03_list_vs_deque_queue":
        diag_codes_a = {d["code"] for d in cmp_payload["diagnostics_a"]}
        assert "LOOP_POP_ZERO" in diag_codes_a
        assert "LOOP_POP_ZERO" in proc_cmp_text.stdout
    elif example_dir == "04_multiple_valid_outputs":
        assert cmp_payload["differential"]["used_validator"] is True
        assert cmp_payload["differential"]["used_custom_comparator"] is True


def test_example_02_linear_two_sum_run_not_sqrt_n(tmp_path: Path) -> None:
    ex_path = _EXAMPLES_DIR / "02_quadratic_vs_linear"
    json_out = tmp_path / "linear_two_sum.json"
    proc = _run_cli(
        [
            "run",
            str(ex_path / "linear_two_sum.py"),
            "--config",
            str(ex_path / "config.py"),
            "--json-out",
            str(json_out),
            "--no-profile",
            "--no-color",
        ]
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["config"]["sizes"] == [250, 500, 1000, 2000, 4000]
    for sr in payload["scaling"]:
        assert sr["classification"] != "O(sqrt N)"
        assert sr["classification"] in ("O(N)", "inconclusive")
