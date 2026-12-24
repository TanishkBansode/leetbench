from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from leetbench.reporting import (
    format_compare_report,
    format_run_report,
    to_json_dict,
)
from leetbench.runner import compare_solutions, run_benchmark

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _REPO_ROOT / "src"

REQUIRED_SECTIONS = (
    "1. Overview",
    "2. Performance measurements",
    "3. Scaling analysis",
    "4. Code diagnostics",
    "5. Conclusions",
)


def _write_py(tmp_path: Path, name: str, code: str) -> Path:
    path = tmp_path / name
    path.write_text(code, encoding="utf-8")
    return path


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


# ---------------------------------------------------------------------------
# Report formatting & JSON serialization
# ---------------------------------------------------------------------------


def test_format_reports_and_to_json_dict(tmp_path: Path) -> None:
    sol_a = _write_py(
        tmp_path,
        "sol_a.py",
        """
class Solution:
    def solve(self, nums: list[int]) -> int:
        return sum(nums)
""",
    )
    sol_b = _write_py(
        tmp_path,
        "sol_b.py",
        """
class Solution:
    def solve(self, nums: list[int]) -> int:
        total = 0
        for x in nums:
            total += x
        return total
""",
    )
    cfg = _write_py(
        tmp_path,
        "cfg.py",
        """
from leetbench.generators import gen_list
SIZES = [20, 40, 80, 160]
STRATA = ["random"]
def generate(n, rng, stratum):
    return (gen_list(n, rng, stratum),)
def validate(inputs, output):
    return output == sum(inputs[0])
""",
    )

    run_res = run_benchmark(sol_a, cfg, samples=3, warmup=1, profile=True)
    run_text = format_run_report(run_res)
    for sec in REQUIRED_SECTIONS:
        assert sec in run_text
    assert "tracemalloc" in run_text.lower()
    assert "not a formal mathematical proof" in run_text.lower()
    assert "zero warnings does not imply" in run_text.lower()

    run_json = to_json_dict(run_res)
    assert run_json["schema_version"] == "1.0"
    assert run_json["report_type"] == "run"
    assert json.loads(json.dumps(run_json))["schema_version"] == "1.0"

    cmp_res = compare_solutions(sol_a, sol_b, cfg, samples=3, warmup=1, profile=False)
    cmp_text = format_compare_report(cmp_res)
    for sec in REQUIRED_SECTIONS:
        assert sec in cmp_text
    assert "tracemalloc" in cmp_text.lower()
    assert "not a formal mathematical proof" in cmp_text.lower()
    assert "zero warnings does not imply" in cmp_text.lower()

    cmp_json = to_json_dict(cmp_res)
    assert cmp_json["schema_version"] == "1.0"
    assert cmp_json["report_type"] == "compare"
    assert json.loads(json.dumps(cmp_json))["report_type"] == "compare"


# ---------------------------------------------------------------------------
# CLI flags & exact exit codes (0, 2, 3, 4, 5, 6, 7)
# ---------------------------------------------------------------------------


def test_cli_run_and_compare_flags_and_exit_code_0(tmp_path: Path) -> None:
    sol_a = _write_py(
        tmp_path,
        "sol_a.py",
        """
class Solution:
    def methodA(self, nums: list[int]) -> int:
        return sum(nums)
    def alt(self, nums: list[int]) -> int:
        return 0
""",
    )
    sol_b = _write_py(
        tmp_path,
        "sol_b.py",
        """
class Solution:
    def methodB(self, nums: list[int]) -> int:
        total = 0
        for x in nums:
            total += x
        return total
""",
    )
    cfg = _write_py(
        tmp_path,
        "cfg.py",
        """
from leetbench.generators import gen_list
SIZES = [20, 40]
STRATA = ["random", "sorted"]
def generate(n, rng, stratum):
    return (gen_list(n, rng, stratum),)
""",
    )

    json_out_run = tmp_path / "out" / "run.json"
    proc_run = _run_cli(
        [
            "run",
            str(sol_a),
            "--config",
            str(cfg),
            "--method",
            "methodA",
            "--samples",
            "3",
            "--warmup",
            "1",
            "--strata",
            "sorted",
            "--no-profile",
            "--json-out",
            str(json_out_run),
        ]
    )
    assert proc_run.returncode == 0, proc_run.stderr
    for sec in REQUIRED_SECTIONS:
        assert sec in proc_run.stdout
    assert "cProfile: disabled" in proc_run.stdout
    assert json_out_run.exists()
    parsed_run = json.loads(json_out_run.read_text(encoding="utf-8"))
    assert parsed_run["schema_version"] == "1.0"
    assert parsed_run["report_type"] == "run"
    assert parsed_run["config"]["strata"] == ["sorted"]
    assert parsed_run["profile"]["enabled"] is False

    # compare with --method-a, --method-b, --json, --no-profile
    proc_cmp = _run_cli(
        [
            "compare",
            str(sol_a),
            str(sol_b),
            "--config",
            str(cfg),
            "--method-a",
            "methodA",
            "--method-b",
            "methodB",
            "--samples",
            "3",
            "--warmup",
            "1",
            "--strata",
            "random",
            "--no-profile",
            "--json",
        ]
    )
    assert proc_cmp.returncode == 0, proc_cmp.stderr
    parsed_cmp = json.loads(proc_cmp.stdout)
    assert parsed_cmp["schema_version"] == "1.0"
    assert parsed_cmp["report_type"] == "compare"
    assert parsed_cmp["solution_a"]["method_name"] == "methodA"
    assert parsed_cmp["solution_b"]["method_name"] == "methodB"
    assert parsed_cmp["differential"]["passed"] is True


def test_cli_exit_codes_2_3_4_5_6_7(tmp_path: Path) -> None:
    good_sol = _write_py(
        tmp_path,
        "good.py",
        """
class Solution:
    def solve(self, x: int) -> int:
        return x
""",
    )
    good_cfg = _write_py(
        tmp_path,
        "good_cfg.py",
        """
SIZES = [10]
def generate(n, rng):
    return (n,)
""",
    )

    # Exit code 2: invalid numeric args / missing file
    assert (
        _run_cli(
            ["run", str(good_sol), "--config", str(good_cfg), "--samples", "0"]
        ).returncode
        == 2
    )
    assert (
        _run_cli(
            ["run", str(good_sol), "--config", str(good_cfg), "--warmup", "-1"]
        ).returncode
        == 2
    )
    assert (
        _run_cli(
            ["run", str(good_sol), "--config", str(good_cfg), "--timeout", "0"]
        ).returncode
        == 2
    )
    assert (
        _run_cli(
            ["run", str(tmp_path / "missing.py"), "--config", str(good_cfg)]
        ).returncode
        == 2
    )

    # Exit code 3: ConfigValidationError
    bad_cfg = _write_py(tmp_path, "bad_cfg.py", "SIZES = [-1]\ndef generate(n, rng): return (n,)\n")
    assert (
        _run_cli(["run", str(good_sol), "--config", str(bad_cfg)]).returncode == 3
    )

    # Exit code 4: SolutionDiscoveryError
    no_sol_cls = _write_py(tmp_path, "no_sol.py", "x = 1\n")
    assert (
        _run_cli(["run", str(no_sol_cls), "--config", str(good_cfg)]).returncode == 4
    )

    # Exit code 5: DifferentialMismatchError
    wrong_sol = _write_py(
        tmp_path,
        "wrong.py",
        """
class Solution:
    def solve(self, x: int) -> int:
        return x + 99
""",
    )
    assert (
        _run_cli(
            [
                "compare",
                str(good_sol),
                str(wrong_sol),
                "--config",
                str(good_cfg),
                "--samples",
                "2",
                "--warmup",
                "0",
                "--no-profile",
            ]
        ).returncode
        == 5
    )

    # Exit code 6: BenchmarkTimeoutError
    inf_sol = _write_py(
        tmp_path,
        "inf.py",
        """
class Solution:
    def solve(self, x: int) -> int:
        while True:
            pass
""",
    )
    assert (
        _run_cli(
            [
                "run",
                str(inf_sol),
                "--config",
                str(good_cfg),
                "--samples",
                "1",
                "--warmup",
                "0",
                "--timeout",
                "0.3",
                "--no-profile",
            ]
        ).returncode
        == 6
    )

    # Exit code 7: BenchmarkRuntimeError
    crash_sol = _write_py(
        tmp_path,
        "crash.py",
        """
class Solution:
    def solve(self, x: int) -> int:
        raise ValueError("runtime failure")
""",
    )
    assert (
        _run_cli(
            [
                "run",
                str(crash_sol),
                "--config",
                str(good_cfg),
                "--samples",
                "1",
                "--warmup",
                "0",
                "--no-profile",
            ]
        ).returncode
        == 7
    )
