from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from leetbench.analysis import DIAGNOSTICS_NOTE, OPCODE_NOTE, fit_complexity
from leetbench.models import (
    CompareResult,
    ComparisonEntry,
    ConfigSummary,
    DifferentialCheckResult,
    MemoryStats,
    ProfileResult,
    RunResult,
    SizeMeasurement,
    SolutionInfo,
    TimingStats,
)
from leetbench.reporting import (
    format_compare_report,
    format_run_report,
    resolve_color,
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


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _run_cli(
    args: list[str],
    *,
    cwd: Path | None = None,
    env_overrides: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{_SRC_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(_SRC_ROOT)
    )
    if env_overrides:
        env.update(env_overrides)
    return subprocess.run(
        [sys.executable, "-m", "leetbench.cli", *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(cwd) if cwd is not None else None,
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
    assert OPCODE_NOTE in run_text
    assert OPCODE_NOTE in cmp_text
    assert run_json["opcode_note"] == OPCODE_NOTE
    assert cmp_json["opcode_note"] == OPCODE_NOTE


def test_reporting_o1_runner_up_omitted_and_color_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sizes = [20, 80, 320, 1280]
    o1_scaling = fit_complexity([(n, 40.0) for n in sizes], stratum="random")
    assert o1_scaling.classification == "O(1)"
    assert o1_scaling.runner_up is None

    sol_info = SolutionInfo(
        file_path=str(tmp_path / "o1_sol.py"),
        class_name="Solution",
        method_name="first",
        param_names=["nums"],
        min_args=1,
        max_args=1,
        has_varargs=False,
        annotations={"nums": "list[int]", "return": "int"},
    )
    cfg_summary = ConfigSummary(
        file_path=str(tmp_path / "cfg.py"),
        sizes=sizes,
        strata=["random"],
        samples=5,
        warmup=1,
        seed=42,
        timeout_s=10.0,
        has_validate=False,
        has_compare_outputs=False,
        input_type="list[int]",
        sizes_explicit=True,
    )
    mem = MemoryStats(measured=True, current_bytes=0, peak_bytes=64, note="tracemalloc")
    measurements = [
        SizeMeasurement(
            size=n,
            stratum="random",
            timing=TimingStats(
                samples=5,
                median_ns=40.0,
                iqr_ns=1.0,
                q25_ns=39.5,
                q75_ns=40.5,
                min_ns=39.0,
                max_ns=41.0,
                p95_ns=40.8,
                raw_ns=[39.0, 39.5, 40.0, 40.5, 41.0],
                inner_reps=512,
            ),
            memory=mem,
        )
        for n in sizes
    ]
    run_res = RunResult(
        solution=sol_info,
        config=cfg_summary,
        validation_passed=None,
        cases_validated=0,
        measurements=measurements,
        scaling=[o1_scaling],
        diagnostics=[],
        diagnostics_note=DIAGNOSTICS_NOTE,
        profile=ProfileResult(
            enabled=False, size=None, stratum=None, total_time_s=0.0, hotspots=[]
        ),
        conclusions=["O(1) constant runtime observed."],
        opcode_note=OPCODE_NOTE,
    )

    plain_text = format_run_report(run_res, color=False)
    assert "Runner-up:" not in plain_text
    assert not _ANSI_RE.search(plain_text)

    colored_text = format_run_report(run_res, color=True)
    assert _ANSI_RE.search(colored_text)
    for sec in REQUIRED_SECTIONS:
        assert sec in colored_text

    # resolve_color checks: non-TTY, NO_COLOR, TERM=dumb, --no-color
    class _FakeTTY(io.StringIO):
        def isatty(self) -> bool:
            return True

    tty = _FakeTTY()
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    assert resolve_color(no_color=False, stream=tty) is True
    assert resolve_color(no_color=True, stream=tty) is False
    assert resolve_color(no_color=False, stream=io.StringIO()) is False

    monkeypatch.setenv("NO_COLOR", "1")
    assert resolve_color(no_color=False, stream=tty) is False
    monkeypatch.delenv("NO_COLOR", raising=False)

    monkeypatch.setenv("TERM", "dumb")
    assert resolve_color(no_color=False, stream=tty) is False


def test_regression_compare_report_winner_b_ab_ratio_not_inverted(
    tmp_path: Path,
) -> None:
    sol_a = SolutionInfo(
        file_path=str(tmp_path / "a.py"),
        class_name="Solution",
        method_name="solve",
        param_names=["n"],
        min_args=1,
        max_args=1,
        has_varargs=False,
    )
    sol_b = SolutionInfo(
        file_path=str(tmp_path / "b.py"),
        class_name="Solution",
        method_name="solve",
        param_names=["n"],
        min_args=1,
        max_args=1,
        has_varargs=False,
    )
    cfg_summary = ConfigSummary(
        file_path=str(tmp_path / "cfg.py"),
        sizes=[100, 200],
        strata=["random"],
        samples=5,
        warmup=1,
        seed=42,
        timeout_s=10.0,
        has_validate=False,
        has_compare_outputs=False,
        input_type=None,
    )
    mem = MemoryStats(measured=True, current_bytes=0, peak_bytes=64, note="tracemalloc")

    def _ts(med: float) -> TimingStats:
        return TimingStats(
            samples=5,
            median_ns=med,
            iqr_ns=1.0,
            q25_ns=med - 0.5,
            q75_ns=med + 0.5,
            min_ns=med - 1.0,
            max_ns=med + 1.0,
            p95_ns=med + 0.9,
            raw_ns=[med] * 5,
            inner_reps=10,
        )

    entry_b_win = ComparisonEntry(
        size=100,
        stratum="random",
        stats_a=_ts(200.0),
        stats_b=_ts(100.0),
        memory_a=mem,
        memory_b=mem,
        speedup_a_over_b=0.5,
        faster="B",
        statistically_meaningful=True,
        note="Solution B is 2.00x faster.",
        ratio_a_over_b=2.0,
        ci_low_a_over_b=1.8,
        ci_high_a_over_b=2.2,
        noise_floor=0.05,
    )
    entry_inconc = ComparisonEntry(
        size=200,
        stratum="random",
        stats_a=_ts(300.0),
        stats_b=_ts(200.0),
        memory_a=mem,
        memory_b=mem,
        speedup_a_over_b=2.0 / 3.0,
        faster="inconclusive",
        statistically_meaningful=False,
        note="95% bootstrap CI includes 1.0x.",
        ratio_a_over_b=1.5,
        ci_low_a_over_b=0.95,
        ci_high_a_over_b=1.9,
        noise_floor=0.05,
    )
    cmp_res = CompareResult(
        solution_a=sol_a,
        solution_b=sol_b,
        config=cfg_summary,
        differential=DifferentialCheckResult(
            passed=True,
            cases_checked=6,
            used_custom_comparator=False,
            used_validator=False,
        ),
        comparisons=[entry_b_win, entry_inconc],
        scaling_a=[],
        scaling_b=[],
        diagnostics_a=[],
        diagnostics_b=[],
        diagnostics_note=DIAGNOSTICS_NOTE,
        profile_a=ProfileResult(
            enabled=False, size=None, stratum=None, total_time_s=0.0, hotspots=[]
        ),
        profile_b=ProfileResult(
            enabled=False, size=None, stratum=None, total_time_s=0.0, hotspots=[]
        ),
        overall_winner="B",
        overall_speedup=0.5,
        conclusions=["Solution B won overall."],
        aa_noise_floor=0.05,
        opcode_note=OPCODE_NOTE,
    )
    text = format_compare_report(cmp_res, color=False)
    assert "winner=B — Solution B is 2.00x faster overall (geometric mean, A/B=2.00x)" in text
    assert "B is 2.00x faster than A (A/B=2.00x)" in text
    assert "inconclusive / statistically indistinguishable (A/B=1.50x)" in text
    assert "A/B=0.50x" not in text
    assert "A/B=0.67x" not in text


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


def test_cli_init_scaffolding_overwrite_guard_and_immediate_run(
    tmp_path: Path,
) -> None:
    proj = tmp_path / "starter"
    proc_init = _run_cli(["init", str(proj), "--no-color"])
    assert proc_init.returncode == 0, proc_init.stderr
    assert (proj / "config.py").is_file()
    assert (proj / "solution.py").is_file()
    assert not _ANSI_RE.search(proc_init.stdout)
    assert "leetbench run" in proc_init.stdout

    # Refuses overwrite without --force (exit code 2 + actionable Hint)
    proc_refuse = _run_cli(["init", str(proj)])
    assert proc_refuse.returncode == 2
    assert "Error:" in proc_refuse.stderr
    assert "Hint:" in proc_refuse.stderr

    # Overwrites cleanly with --force
    (proj / "solution.py").write_text("# modified\n", encoding="utf-8")
    proc_force = _run_cli(["init", str(proj), "--force"])
    assert proc_force.returncode == 0, proc_force.stderr
    assert "class Solution" in (proj / "solution.py").read_text(encoding="utf-8")

    # Works immediately with `leetbench run` without --config
    proc_run = _run_cli(
        [
            "run",
            "solution.py",
            "--samples",
            "3",
            "--warmup",
            "1",
            "--no-profile",
            "--no-color",
        ],
        cwd=proj,
    )
    assert proc_run.returncode == 0, proc_run.stderr
    for sec in REQUIRED_SECTIONS:
        assert sec in proc_run.stdout
    assert "adaptive ladder" in proc_run.stdout


def test_cli_auto_discovery_progress_stderr_no_color_and_help(
    tmp_path: Path,
) -> None:
    proj_dir = tmp_path / "with_cfg"
    proj_dir.mkdir()
    sol_a = _write_py(
        proj_dir,
        "sol_a.py",
        """
class Solution:
    def solve(self, nums: list[int]) -> int:
        return sum(nums)
""",
    )
    sol_b = _write_py(
        proj_dir,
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
    _write_py(
        proj_dir,
        "config.py",
        """
from leetbench.generators import gen_list
SIZES = [20, 40]
STRATA = ["random"]
def generate(n, rng, stratum):
    return (gen_list(n, rng, stratum),)
""",
    )

    # Auto-discovery without --config on both `run` and `compare`, plus --json + stderr progress
    proc_run = _run_cli(
        [
            "run",
            str(sol_a),
            "--samples",
            "3",
            "--warmup",
            "1",
            "--no-profile",
            "--json",
        ],
        env_overrides={"NO_COLOR": "1"},
    )
    assert proc_run.returncode == 0, proc_run.stderr
    run_payload = json.loads(proc_run.stdout)
    assert run_payload["report_type"] == "run"
    assert "[leetbench]" in proc_run.stderr
    assert not _ANSI_RE.search(proc_run.stdout)
    assert not _ANSI_RE.search(proc_run.stderr)

    proc_cmp = _run_cli(
        [
            "compare",
            str(sol_a),
            str(sol_b),
            "--samples",
            "3",
            "--warmup",
            "1",
            "--no-profile",
            "--json",
        ],
        env_overrides={"TERM": "dumb"},
    )
    assert proc_cmp.returncode == 0, proc_cmp.stderr
    cmp_payload = json.loads(proc_cmp.stdout)
    assert cmp_payload["report_type"] == "compare"
    assert cmp_payload["differential"]["passed"] is True
    assert "[leetbench]" in proc_cmp.stderr
    assert not _ANSI_RE.search(proc_cmp.stdout)
    assert not _ANSI_RE.search(proc_cmp.stderr)

    # Clear --help output across commands
    for help_args in (["--help"], ["init", "--help"], ["run", "--help"], ["compare", "--help"]):
        proc_help = _run_cli(help_args)
        assert proc_help.returncode == 0
        assert "Examples:" in proc_help.stdout

    # Partial preservation without --force: existing solution.py is preserved while config.py is created
    partial_dir = tmp_path / "partial"
    partial_dir.mkdir()
    existing_sol = partial_dir / "solution.py"
    existing_sol.write_text("# custom solution preserved\n", encoding="utf-8")
    proc_partial = _run_cli(["init", str(partial_dir), "--no-color"])
    assert proc_partial.returncode == 0, proc_partial.stderr
    assert (partial_dir / "config.py").is_file()
    assert existing_sol.read_text(encoding="utf-8") == "# custom solution preserved\n"
    assert "Created:" in proc_partial.stdout
    assert "Skipped (already exists):" in proc_partial.stdout

    # Refuses cleanly with exit code 2 if target file path is an existing directory
    dir_conflict = tmp_path / "dir_conflict"
    (dir_conflict / "config.py").mkdir(parents=True)
    proc_dir_conflict = _run_cli(["init", str(dir_conflict)])
    assert proc_dir_conflict.returncode == 2
    assert "Error:" in proc_dir_conflict.stderr

    # Actionable error when config.py cannot be discovered
    lonely_dir = tmp_path / "lonely"
    lonely_dir.mkdir()
    lonely_sol = _write_py(
        lonely_dir,
        "lonely.py",
        "class Solution:\n    def f(self, x: int) -> int: return x\n",
    )
    proc_missing_cfg = _run_cli(["run", str(lonely_sol)], cwd=lonely_dir)
    assert proc_missing_cfg.returncode == 2
    assert "Error:" in proc_missing_cfg.stderr
    assert "Hint:" in proc_missing_cfg.stderr
    assert "leetbench init" in proc_missing_cfg.stderr

    # Missing solution file containing 'config.py' in its name must show missing-file hint, not init hint
    proc_missing_sol = _run_cli(["run", str(lonely_dir / "missing_config.py")], cwd=lonely_dir)
    assert proc_missing_sol.returncode == 2
    assert "Error:" in proc_missing_sol.stderr
    assert "Verify the file path exists" in proc_missing_sol.stderr
    assert "leetbench init" not in proc_missing_sol.stderr
