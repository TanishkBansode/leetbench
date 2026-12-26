from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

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
    ScalingResult,
    SizeMeasurement,
    SolutionInfo,
    TimingStats,
)
from leetbench.reporting import (
    format_compare_compact,
    format_compare_report,
    format_run_compact,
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


# ---------------------------------------------------------------------------
# Compact output mode (--compact / -c)
# ---------------------------------------------------------------------------


def _mk_sol_info(path: str = "sol.py", method: str = "solve") -> SolutionInfo:
    return SolutionInfo(
        file_path=path,
        class_name="Solution",
        method_name=method,
        param_names=["s"],
        min_args=1,
        max_args=1,
        has_varargs=False,
        annotations={"s": "str", "return": "list[str]"},
    )


def _mk_timing(median_ns: float) -> TimingStats:
    return TimingStats(
        samples=15,
        median_ns=median_ns,
        iqr_ns=median_ns * 0.05,
        q25_ns=median_ns * 0.975,
        q75_ns=median_ns * 1.025,
        min_ns=median_ns * 0.9,
        max_ns=median_ns * 1.15,
        p95_ns=median_ns * 1.1,
        raw_ns=[median_ns] * 15,
        inner_reps=10,
    )


def _mk_mem(peak_bytes: int, *, measured: bool = True) -> MemoryStats:
    return MemoryStats(
        measured=measured,
        current_bytes=peak_bytes // 2 if measured else 0,
        peak_bytes=peak_bytes if measured else 0,
        note="tracemalloc",
    )


def _mk_scaling(
    stratum: str,
    classification: str,
    *,
    is_inconclusive: bool = False,
    support: float | None = None,
) -> ScalingResult:
    return ScalingResult(
        stratum=stratum,
        classification="inconclusive" if is_inconclusive else classification,
        is_inconclusive=is_inconclusive,
        reason="test",
        sizes_used=[10, 20, 40, 80],
        medians_ns=[100.0, 200.0, 400.0, 800.0],
        best_fit=None,
        runner_up=None,
        candidates=[],
        disclaimer="disclaimer",
        bootstrap_support=support,
        bootstrap_distribution={"O(N)": 0.96, "O(N log N)": 0.04} if support else None,
    )


def _mk_compare_result(
    *,
    passed: bool = True,
    cases_checked: int = 54,
    overall_winner: str = "A",
    overall_speedup: float | None = 1.15,
    aa_noise_floor: float | None = 0.097,
    entries: list[ComparisonEntry] | None = None,
    scaling_a: list[ScalingResult] | None = None,
    scaling_b: list[ScalingResult] | None = None,
    strata: list[str] | None = None,
    sizes: list[int] | None = None,
) -> CompareResult:
    eff_strata = strata if strata is not None else ["mixed", "all_letters", "all_digits"]
    eff_sizes = sizes if sizes is not None else [2, 4, 6, 8, 10, 12]
    if entries is None:
        entries = []
        for idx, sz in enumerate(eff_sizes):
            ratio_m = 1.12 + idx * 0.022
            entries.append(
                ComparisonEntry(
                    size=sz,
                    stratum="mixed",
                    stats_a=_mk_timing(1000.0),
                    stats_b=_mk_timing(1000.0 * ratio_m),
                    memory_a=_mk_mem(10_000),
                    memory_b=_mk_mem(10_200),
                    speedup_a_over_b=ratio_m,
                    faster="A",
                    statistically_meaningful=True,
                    note="ok",
                    ratio_a_over_b=1.0 / ratio_m,
                    ci_low_a_over_b=0.80,
                    ci_high_a_over_b=0.92,
                    noise_floor=0.097,
                )
            )
            ratio_l = 1.16 + idx * 0.016
            entries.append(
                ComparisonEntry(
                    size=sz,
                    stratum="all_letters",
                    stats_a=_mk_timing(1000.0),
                    stats_b=_mk_timing(1000.0 * ratio_l),
                    memory_a=_mk_mem(10_000),
                    memory_b=_mk_mem(10_200),
                    speedup_a_over_b=ratio_l,
                    faster="A",
                    statistically_meaningful=True,
                    note="ok",
                    ratio_a_over_b=1.0 / ratio_l,
                    ci_low_a_over_b=0.78,
                    ci_high_a_over_b=0.90,
                    noise_floor=0.097,
                )
            )
            ratio_d = 1.04 + idx * 0.008
            entries.append(
                ComparisonEntry(
                    size=sz,
                    stratum="all_digits",
                    stats_a=_mk_timing(1000.0),
                    stats_b=_mk_timing(1000.0 * ratio_d),
                    memory_a=_mk_mem(10_000),
                    memory_b=_mk_mem(10_200),
                    speedup_a_over_b=ratio_d,
                    faster="inconclusive",
                    statistically_meaningful=False,
                    note="within noise floor",
                    ratio_a_over_b=1.0 / ratio_d,
                    ci_low_a_over_b=0.94,
                    ci_high_a_over_b=1.02,
                    noise_floor=0.097,
                )
            )
    if scaling_a is None:
        scaling_a = [
            _mk_scaling("mixed", "inconclusive", is_inconclusive=True),
            _mk_scaling("all_letters", "inconclusive", is_inconclusive=True),
            _mk_scaling("all_digits", "O(N)", support=0.96),
        ]
    if scaling_b is None:
        scaling_b = [
            _mk_scaling("mixed", "inconclusive", is_inconclusive=True),
            _mk_scaling("all_letters", "inconclusive", is_inconclusive=True),
            _mk_scaling("all_digits", "O(N)", support=0.96),
        ]
    cfg = ConfigSummary(
        file_path="config.py",
        sizes=eff_sizes,
        strata=eff_strata,
        samples=15,
        warmup=3,
        seed=42,
        timeout_s=10.0,
        has_validate=True,
        has_compare_outputs=True,
        input_type="string",
    )
    return CompareResult(
        solution_a=_mk_sol_info("fast.py"),
        solution_b=_mk_sol_info("solution.py"),
        config=cfg,
        differential=DifferentialCheckResult(
            passed=passed,
            cases_checked=cases_checked,
            used_custom_comparator=True,
            used_validator=True,
            mismatch=None,
        ),
        comparisons=entries,
        scaling_a=scaling_a,
        scaling_b=scaling_b,
        diagnostics_a=[],
        diagnostics_b=[],
        diagnostics_note=DIAGNOSTICS_NOTE,
        profile_a=ProfileResult(False, None, None, 0.0, []),
        profile_b=ProfileResult(False, None, None, 0.0, []),
        overall_winner=overall_winner,
        overall_speedup=overall_speedup,
        conclusions=["Sample conclusion"],
        aa_noise_floor=aa_noise_floor,
    )


def test_format_compare_compact_a_wins_and_omits_verbose_details() -> None:
    res = _mk_compare_result()
    out = format_compare_compact(res, color=False, width=80)
    assert "CORRECTNESS" in out and "PASS (54/54 cases)" in out
    assert "WINNER" in out and "A — 1.15x faster overall" in out
    assert "NOISE FLOOR" in out and "9.7%" in out
    assert "Performance by input type" in out
    assert "mixed" in out and "1.12–1.23x faster" in out and "A wins 6/6" in out
    assert "all_letters" in out and "1.16–1.24x faster" in out and "A wins 6/6" in out
    assert "all_digits" in out and "1.04–1.08x (no stat. edge; raw A)" in out and "Inconclusive" in out
    assert "SCALING" in out
    assert "O(N) · 96% support" in out
    assert "MEMORY" in out and "Similar" in out
    assert "STATIC HINTS" in out
    assert "tracemalloc" in out and "not a proof" in out
    assert "Run without --compact for the full report." in out
    # Must omit verbose diagnostics/stats
    for forbidden in (
        "IQR",
        "p95",
        "95% CI",
        "Opcodes",
        "cProfile",
        "NRMSE",
        "BIC",
        "R²",
        "bootstrap",
        "\x1b[",
    ):
        assert forbidden.lower() not in out.lower(), f"unexpected {forbidden!r} in:\n{out}"
    assert not re.search(r"\bAST\b", out)


def test_format_compare_compact_b_wins_inconclusive_mixed_and_memory() -> None:
    # B wins with B using less memory
    b_entries = [
        ComparisonEntry(
            size=sz,
            stratum="random",
            stats_a=_mk_timing(2000.0),
            stats_b=_mk_timing(1000.0),
            memory_a=_mk_mem(40_000),
            memory_b=_mk_mem(10_000),
            speedup_a_over_b=0.5,
            faster="B",
            statistically_meaningful=True,
            note="B faster",
        )
        for sz in (100, 200)
    ]
    res_b = _mk_compare_result(
        overall_winner="B",
        overall_speedup=0.5,
        entries=b_entries,
        strata=["random"],
        sizes=[100, 200],
        scaling_a=[_mk_scaling("random", "O(N^2)", support=0.99)],
        scaling_b=[_mk_scaling("random", "O(N)", support=0.95)],
    )
    out_b = format_compare_compact(res_b, color=False)
    assert "B — 2.00x faster overall" in out_b
    assert "2.00x faster" in out_b
    assert "B wins 2/2" in out_b
    assert "A: O(N^2) · 99% support  |  B: O(N) · 95% support" in out_b
    assert "B uses less" in out_b

    # Inconclusive overall + A uses less memory + single size
    inc_entries = [
        ComparisonEntry(
            size=50,
            stratum="single",
            stats_a=_mk_timing(1000.0),
            stats_b=_mk_timing(1020.0),
            memory_a=_mk_mem(1_000),
            memory_b=_mk_mem(25_000),
            speedup_a_over_b=1.02,
            faster="inconclusive",
            statistically_meaningful=False,
            note="noise",
        )
    ]
    res_inc = _mk_compare_result(
        overall_winner="inconclusive",
        overall_speedup=None,
        entries=inc_entries,
        strata=["single"],
        sizes=[50],
        scaling_a=[],
        scaling_b=[],
    )
    out_inc = format_compare_compact(res_inc, color=False)
    assert "WINNER" in out_inc and "Inconclusive" in out_inc
    assert "1.02x (no stat. edge; raw A)" in out_inc
    assert "A uses less" in out_inc
    assert "Not available" in out_inc

    # Mixed stratum verdicts
    mix_entries = [
        ComparisonEntry(
            size=10,
            stratum="s1",
            stats_a=_mk_timing(1000.0),
            stats_b=_mk_timing(2000.0),
            memory_a=_mk_mem(5000),
            memory_b=_mk_mem(5100),
            speedup_a_over_b=2.0,
            faster="A",
            statistically_meaningful=True,
            note="A",
        ),
        ComparisonEntry(
            size=100,
            stratum="s1",
            stats_a=_mk_timing(2000.0),
            stats_b=_mk_timing(1000.0),
            memory_a=_mk_mem(5000),
            memory_b=_mk_mem(5100),
            speedup_a_over_b=0.5,
            faster="B",
            statistically_meaningful=True,
            note="B",
        ),
    ]
    res_mix = _mk_compare_result(
        overall_winner="mixed",
        overall_speedup=None,
        entries=mix_entries,
        strata=["s1"],
        sizes=[10, 100],
        scaling_a=[_mk_scaling("s1", "O(N)")],
        scaling_b=[_mk_scaling("s1", "O(N)")],
    )
    out_mix = format_compare_compact(res_mix, color=False)
    assert "Mixed (no consistent winner)" in out_mix
    assert "Mixed (1A/1B of 2)" in out_mix
    assert "2.00x B – 2.00x A" in out_mix
    assert "Similar" in out_mix


def test_format_compare_compact_correctness_failure_and_missing_data() -> None:
    res_fail = _mk_compare_result(
        passed=False,
        cases_checked=12,
        overall_winner="A",
        overall_speedup=3.5,
    )
    out_fail = format_compare_compact(res_fail, color=True, width=40)
    plain_fail = _ANSI_RE.sub("", out_fail)
    assert "FAIL (12 case(s) checked)" in plain_fail
    assert "Withheld (correctness failed)" in plain_fail
    assert "3.50x" not in plain_fail
    assert "A wins" not in plain_fail
    assert "MEMORY        Withheld" in plain_fail
    assert "\x1b[" in out_fail

    # Missing memory, scaling, noise floor, and empty comparisons
    res_empty = _mk_compare_result(
        overall_winner="inconclusive",
        overall_speedup=None,
        aa_noise_floor=None,
        entries=[],
        scaling_a=[],
        scaling_b=[],
        strata=[],
        sizes=[],
    )
    out_empty = format_compare_compact(res_empty, color=False)
    assert "NOISE FLOOR   n/a" in out_empty
    assert "MEMORY        Not available" in out_empty
    assert "Not available" in out_empty

    # Unmeasured memory entries
    unmeasured = [
        ComparisonEntry(
            size=10,
            stratum="random",
            stats_a=_mk_timing(1000.0),
            stats_b=_mk_timing(1000.0),
            memory_a=_mk_mem(0, measured=False),
            memory_b=_mk_mem(0, measured=False),
            speedup_a_over_b=1.0,
            faster="inconclusive",
            statistically_meaningful=False,
            note="tie",
        )
    ]
    res_unm = _mk_compare_result(
        overall_winner="inconclusive",
        overall_speedup=None,
        entries=unmeasured,
        strata=["random"],
        sizes=[10],
    )
    out_unm = format_compare_compact(res_unm, color=False)
    assert "MEMORY        Not available" in out_unm
    assert "~1.00x (no clear edge)" in out_unm


def test_format_run_compact_variants() -> None:
    cfg = ConfigSummary(
        file_path="config.py",
        sizes=[10, 20, 40, 80],
        strata=["random", "degenerate"],
        samples=10,
        warmup=2,
        seed=42,
        timeout_s=5.0,
        has_validate=True,
        has_compare_outputs=False,
        input_type="list",
    )
    run_ok = RunResult(
        solution=_mk_sol_info("sol.py", "solve"),
        config=cfg,
        validation_passed=True,
        cases_validated=24,
        measurements=[
            SizeMeasurement(10, "random", _mk_timing(1000.0), _mk_mem(2048)),
            SizeMeasurement(80, "degenerate", _mk_timing(4000.0), _mk_mem(8192)),
        ],
        scaling=[
            _mk_scaling("random", "inconclusive", is_inconclusive=True),
            _mk_scaling("degenerate", "O(N)", support=0.96),
        ],
        diagnostics=[],
        diagnostics_note=DIAGNOSTICS_NOTE,
        profile=ProfileResult(False, None, None, 0.0, []),
        conclusions=["ok"],
    )
    out_ok = format_run_compact(run_ok, color=False)
    assert "PASS (24/24 cases)" in out_ok
    assert "Scaling by input type" in out_ok
    assert "O(N) · 96% support" in out_ok
    assert "Peak 8.00 KiB" in out_ok
    assert "Run without --compact for the full report." in out_ok

    run_fail = RunResult(
        solution=_mk_sol_info("sol.py", "solve"),
        config=cfg,
        validation_passed=False,
        cases_validated=3,
        measurements=[],
        scaling=[],
        diagnostics=[],
        diagnostics_note=DIAGNOSTICS_NOTE,
        profile=ProfileResult(False, None, None, 0.0, []),
        conclusions=[],
    )
    out_fail = format_run_compact(run_fail, color=False)
    assert "FAIL (3 case(s) checked)" in out_fail
    assert "Withheld (correctness failed)" in out_fail
    assert "Not available" in out_fail


def test_cli_compact_and_short_alias_preserve_default_and_json(tmp_path: Path) -> None:
    sol_a = _write_py(
        tmp_path,
        "sol_a.py",
        "class Solution:\n    def solve(self, nums: list[int]) -> int:\n        return sum(nums)\n",
    )
    sol_b = _write_py(
        tmp_path,
        "sol_b.py",
        "class Solution:\n    def solve(self, nums: list[int]) -> int:\n        t = 0\n        for x in nums:\n            t += x\n        return t\n",
    )
    cfg = _write_py(
        tmp_path,
        "config.py",
        """
from leetbench.generators import gen_list
SIZES = [20, 40, 80, 160]
STRATA = ["random", "sorted"]
def generate(n, rng, stratum):
    return (gen_list(n, rng, stratum),)
def validate(inputs, output):
    return output == sum(inputs[0])
""",
    )

    # Compare: --compact and -c produce compact report; default keeps 5-section full report
    proc_full = _run_cli(
        ["compare", str(sol_a), str(sol_b), "--config", str(cfg), "--samples", "5", "--warmup", "1", "--no-profile", "--no-color"]
    )
    assert proc_full.returncode == 0, proc_full.stderr
    for section in REQUIRED_SECTIONS:
        assert section in proc_full.stdout

    for flag in ("--compact", "-c"):
        proc_cmp = _run_cli(
            ["compare", str(sol_a), str(sol_b), "--config", str(cfg), "--samples", "5", "--warmup", "1", "--no-profile", "--no-color", flag]
        )
        assert proc_cmp.returncode == 0, proc_cmp.stderr
        assert "CORRECTNESS" in proc_cmp.stdout
        assert "WINNER" in proc_cmp.stdout
        assert "NOISE FLOOR" in proc_cmp.stdout
        assert "Performance by input type" in proc_cmp.stdout
        assert "SCALING" in proc_cmp.stdout
        assert "MEMORY" in proc_cmp.stdout
        assert "Run without --compact for the full report." in proc_cmp.stdout
        assert "1. Overview" not in proc_cmp.stdout
        assert "4. Code diagnostics" not in proc_cmp.stdout
        assert not _ANSI_RE.search(proc_cmp.stdout)

    # Run: --compact and -c work; --compact with --json still emits JSON
    proc_run_full = _run_cli(
        ["run", str(sol_a), "--config", str(cfg), "--samples", "5", "--warmup", "1", "--no-profile", "--no-color"]
    )
    assert proc_run_full.returncode == 0, proc_run_full.stderr
    for section in REQUIRED_SECTIONS:
        assert section in proc_run_full.stdout

    for flag in ("--compact", "-c"):
        proc_run_c = _run_cli(
            ["run", str(sol_a), "--config", str(cfg), "--samples", "5", "--warmup", "1", "--no-profile", "--no-color", flag]
        )
        assert proc_run_c.returncode == 0, proc_run_c.stderr
        assert "CORRECTNESS" in proc_run_c.stdout
        assert "Scaling by input type" in proc_run_c.stdout
        assert "1. Overview" not in proc_run_c.stdout

    proc_json = _run_cli(
        ["compare", str(sol_a), str(sol_b), "--config", str(cfg), "--samples", "5", "--warmup", "1", "--no-profile", "--compact", "--json"]
    )
    assert proc_json.returncode == 0, proc_json.stderr
    payload = json.loads(proc_json.stdout)
    assert payload["report_type"] == "compare"
    assert payload["differential"]["passed"] is True


def test_progress_printer_compact_tty_nontty_and_verbose(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from leetbench.cli import _ProgressPrinter

    class _FakeTTY(io.StringIO):
        def isatty(self) -> bool:
            return True

    # 1. Interactive TTY: overwrites single line with \r\x1b[2K and collapses on finish()
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("NO_COLOR", raising=False)
    tty_buf = _FakeTTY()
    p_tty = _ProgressPrinter(no_color=False, verbose=False, stream=tty_buf)
    p_tty("Differential check (size=2, stratum=random)...")
    p_tty("Differential check (size=4, stratum=random)...")
    p_tty("Measuring A/B pair (size=4, stratum=random)...")
    p_tty.finish(ok=True)
    tty_out = tty_buf.getvalue()
    assert "\r\x1b[2K" in tty_out
    assert "Done in " in tty_out and "pass -v" in tty_out
    assert tty_out.count("\n") == 1

    # 1b. TERM=dumb falls back cleanly without ANSI escapes
    monkeypatch.setenv("TERM", "dumb")
    dumb_buf = _FakeTTY()
    p_dumb = _ProgressPrinter(no_color=False, verbose=False, stream=dumb_buf)
    p_dumb("Differential check (size=2, stratum=random)...")
    p_dumb.finish(ok=True)
    assert not _ANSI_RE.search(dumb_buf.getvalue())
    assert "\r" not in dumb_buf.getvalue()

    # 2. Non-TTY: deduplicates repeated per-size/stratum steps into phase summaries
    nontty_buf = io.StringIO()
    p_nontty = _ProgressPrinter(no_color=True, verbose=False, stream=nontty_buf)
    for sz in (2, 4, 8, 12):
        p_nontty(f"Differential check (size={sz}, stratum=random)...")
    for sz in (2, 4, 8, 12):
        p_nontty(f"Measuring A/B pair (size={sz}, stratum=random)...")
        p_nontty(f"Counted Python opcodes (size={sz}, stratum=random)")
    p_nontty.finish(ok=True)
    nontty_lines = [ln for ln in nontty_buf.getvalue().splitlines() if ln.strip()]
    # Collapsed to 4 unique phase lines (differential, measuring, opcodes, done), no ANSI escapes
    assert len(nontty_lines) == 4
    assert not _ANSI_RE.search(nontty_buf.getvalue())
    assert any("pass -v" in ln for ln in nontty_lines)

    # 3. Verbose mode: emits every single line verbatim
    verb_buf = io.StringIO()
    p_verb = _ProgressPrinter(no_color=True, verbose=True, stream=verb_buf)
    p_verb("Differential check (size=2, stratum=random)...")
    p_verb("Differential check (size=4, stratum=random)...")
    p_verb.finish(ok=True)
    verb_lines = [ln for ln in verb_buf.getvalue().splitlines() if ln.strip()]
    assert verb_lines == [
        "[leetbench] Differential check (size=2, stratum=random)...",
        "[leetbench] Differential check (size=4, stratum=random)...",
    ]

    # 4. End-to-end CLI: default hides per-size lines, -v/--verbose restores them
    sol_a = _write_py(
        tmp_path,
        "a.py",
        "class Solution:\n    def solve(self, nums: list[int]) -> int:\n        return sum(nums)\n",
    )
    sol_b = _write_py(
        tmp_path,
        "b.py",
        "class Solution:\n    def solve(self, nums: list[int]) -> int:\n        t = 0\n        for x in nums:\n            t += x\n        return t\n",
    )
    cfg = _write_py(
        tmp_path,
        "config.py",
        """
from leetbench.generators import gen_list
SIZES = [20, 40, 80, 160]
STRATA = ["random", "sorted"]
def generate(n, rng, stratum):
    return (gen_list(n, rng, stratum),)
""",
    )
    proc_quiet = _run_cli(
        ["compare", str(sol_a), str(sol_b), "--config", str(cfg), "--samples", "5", "--warmup", "1", "--no-profile", "-c", "--no-color"]
    )
    assert proc_quiet.returncode == 0, proc_quiet.stderr
    assert "size=" not in proc_quiet.stderr
    assert "pass -v" in proc_quiet.stderr

    proc_verbose = _run_cli(
        ["compare", str(sol_a), str(sol_b), "--config", str(cfg), "--samples", "5", "--warmup", "1", "--no-profile", "-c", "-v", "--no-color"]
    )
    assert proc_verbose.returncode == 0, proc_verbose.stderr
    assert "Differential check (size=20, stratum=random)" in proc_verbose.stderr
    assert "Measuring A/B pair (size=160, stratum=sorted)" in proc_verbose.stderr
    assert proc_verbose.stderr.count("\n") > proc_quiet.stderr.count("\n")


def test_progress_printer_no_color_tty_term_width_and_phase_collapse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from leetbench.cli import _ProgressPrinter, _terminal_width

    class _FakeTTY(io.StringIO):
        def isatty(self) -> bool:
            return True

    # no_color=True on non-dumb TTY must never emit ANSI escapes (including \x1b[2K)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("NO_COLOR", raising=False)
    buf = _FakeTTY()
    p = _ProgressPrinter(no_color=True, verbose=False, stream=buf)
    p("Differential check (size=100, stratum=random_very_long_name)...")
    p("Measuring A/B pair (size=1, stratum=r)...")
    p.finish(ok=False)
    out_fail = buf.getvalue()
    assert not _ANSI_RE.search(out_fail)
    assert "\r" in out_fail

    buf_ok = _FakeTTY()
    p_ok = _ProgressPrinter(no_color=True, verbose=False, stream=buf_ok)
    p_ok("Differential check (size=10, stratum=random)...")
    p_ok.finish(ok=True)
    assert not _ANSI_RE.search(buf_ok.getvalue())
    assert "Done in " in buf_ok.getvalue()

    # _terminal_width must inspect the stream's own fd rather than stdout
    class _FdStream(io.StringIO):
        def fileno(self) -> int:
            return 99

    captured_fds: list[int] = []

    def _fake_get_terminal_size(fd: int) -> os.terminal_size:
        captured_fds.append(fd)
        return os.terminal_size((42, 24))

    monkeypatch.setattr(os, "get_terminal_size", _fake_get_terminal_size)
    assert _terminal_width(_FdStream()) == 42
    assert captured_fds == [99]

    # Non-TTY collapses adaptive ladder stops into a single phase summary
    nontty = io.StringIO()
    p_nt = _ProgressPrinter(no_color=True, verbose=False, stream=nontty)
    p_nt("Stopping adaptive ladder after size=160 (stratum=random) within budget")
    p_nt("Stopping adaptive ladder after size=160 (stratum=sorted) within budget")
    p_nt.finish(ok=True)
    nt_lines = [ln for ln in nontty.getvalue().splitlines() if ln.strip()]
    assert len(nt_lines) == 2
    assert "Stopping adaptive ladder within budget..." in nt_lines[0]


def test_cli_template_default_method_error_hints_sync_and_reporting_details(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from leetbench import cli as cli_mod
    from leetbench.models import ConfigValidationError, DifferentialMismatchError

    # 1. --template defaults --method to tpl_meta.method even with multiple public methods
    sol = _write_py(
        tmp_path,
        "multi.py",
        """
class Solution:
    def helper(self, nums: list[int]) -> int:
        return 0
    def solve(self, nums: list[int]) -> int:
        return sum(nums)
""",
    )
    proc_tpl = _run_cli(
        ["run", str(sol), "--template", "array", "--sizes", "8,16", "--strata", "random", "--samples", "2", "--warmup", "0", "--no-profile", "--json"]
    )
    assert proc_tpl.returncode == 0, proc_tpl.stderr
    assert json.loads(proc_tpl.stdout)["solution"]["method_name"] == "solve"

    # 2. ConfigValidationError hint tailored (non-ambiguity does not claim --config ambiguity)
    proc_bad_tier = _run_cli(
        ["run", str(sol), "--template", "array", "--sizes", "1,2", "--samples", "0"]
    )
    assert proc_bad_tier.returncode == 2
    bad_cfg = _write_py(tmp_path, "bad_cfg.py", "SIZES = []\ndef generate(n, rng): return (n,)\n")
    proc_bad_cfg2 = _run_cli(["run", str(sol), "--method", "solve", "--config", str(bad_cfg)])
    assert proc_bad_cfg2.returncode == 3
    assert "Pass --config PATH explicitly" not in proc_bad_cfg2.stderr

    # Directly test _validate_common_args ConfigValidationError non-ambiguity vs ambiguity hint
    hint_calls: list[tuple[str, str | None]] = []
    orig_err = cli_mod._err
    orig_val = cli_mod._validate_common_args
    monkeypatch.setattr(cli_mod, "_err", lambda msg, hint=None: hint_calls.append((msg, hint)))
    monkeypatch.setattr(
        cli_mod,
        "_validate_common_args",
        lambda args: (_ for _ in ()).throw(ConfigValidationError("Unsupported parameter type")),
    )
    assert cli_mod.main(["run", str(sol), "--template", "array"]) == 3
    assert hint_calls[-1][1] is not None and "Pass --config PATH explicitly" not in hint_calls[-1][1]
    monkeypatch.setattr(
        cli_mod,
        "_validate_common_args",
        lambda args: (_ for _ in ()).throw(ConfigValidationError("Multiple config.py files found")),
    )
    assert cli_mod.main(["run", str(sol), "--template", "array"]) == 3
    assert hint_calls[-1][1] is not None and "Pass --config PATH explicitly" in hint_calls[-1][1]
    monkeypatch.setattr(cli_mod, "_err", orig_err)
    monkeypatch.setattr(cli_mod, "_validate_common_args", orig_val)

    # 3. _handle_problems_sync finishes progress cleanly & accepts -v
    events: list[tuple[str, Any]] = []

    class _FakeProgress:
        def __init__(self, *, no_color: bool, verbose: bool = False) -> None:
            events.append(("init", (no_color, verbose)))

        def __call__(self, msg: str) -> None:
            events.append(("msg", msg))

        def finish(self, *, ok: bool = True) -> None:
            events.append(("finish", ok))

    monkeypatch.setattr(cli_mod, "_ProgressPrinter", _FakeProgress)
    import leetbench.datasets.cache as cache_mod

    monkeypatch.setattr(cache_mod, "sync_dataset_cache", lambda **kw: {"train": 1, "test": 1})
    rc = cli_mod.main(["problems", "sync", "-v", "--no-color"])
    assert rc == 0
    assert ("init", (True, True)) in events
    assert ("finish", True) in events

    events.clear()

    def _boom_sync(**kw: Any) -> dict[str, int]:
        raise ConfigValidationError("sync boom")

    monkeypatch.setattr(cache_mod, "sync_dataset_cache", _boom_sync)
    rc_err = cli_mod.main(["problems", "sync", "--no-color"])
    assert rc_err == 3
    assert ("finish", False) in events

    # 4. main() clears active spinner BEFORE _err prints on failure
    order: list[str] = []

    class _OrderProgress:
        def __init__(self, *, no_color: bool, verbose: bool = False) -> None:
            pass

        def __call__(self, msg: str) -> None:
            pass

        def finish(self, *, ok: bool = True) -> None:
            order.append(f"finish:{ok}")

    monkeypatch.setattr(cli_mod, "_ProgressPrinter", _OrderProgress)
    monkeypatch.setattr(cli_mod, "_err", lambda msg, hint=None: order.append("err"))
    monkeypatch.setattr(
        cli_mod,
        "run_benchmark",
        lambda *a, **kw: (_ for _ in ()).throw(DifferentialMismatchError("bad")),
    )
    rc_run = cli_mod.main(["run", str(sol), "--template", "array"])
    assert rc_run == 5
    assert order[0] == "finish:False" and order[1] == "err"

    # 5. compare winner=B keeps A/B=2.00x (per existing contract), dataset Section 1 lists values_equal + static dataset cases, compact Skipped shows reason
    cfg_ds = ConfigSummary(
        file_path="<preset:trapping-rain-water>",
        sizes=[10],
        strata=["random"],
        samples=5,
        warmup=1,
        seed=42,
        timeout_s=5.0,
        has_validate=False,
        has_compare_outputs=False,
        input_type="List[int]",
        tier="dataset",
        source="newfacade/LeetCodeDataset",
    )
    cmp_b = _mk_compare_result(overall_winner="B", overall_speedup=0.5)
    cmp_b.config = cfg_ds
    cmp_b.differential.used_validator = False
    cmp_b.differential.used_custom_comparator = False
    full_cmp = format_compare_report(cmp_b, color=False)
    assert "A/B=2.00x" in full_cmp and "A/B=0.50x" not in full_cmp
    assert "structural equality (values_equal), static dataset cases" in full_cmp

    run_skip = RunResult(
        solution=_mk_sol_info("sol.py", "solve"),
        config=cfg_ds,
        validation_passed=None,
        cases_validated=0,
        measurements=[],
        scaling=[],
        diagnostics=[],
        diagnostics_note=DIAGNOSTICS_NOTE,
        profile=ProfileResult(False, None, None, 0.0, []),
        conclusions=["Validation skipped for in-place '-> None' dataset problem"],
    )
    out_skip = format_run_compact(run_skip, color=False)
    assert "Skipped (in-place '-> None' or no static cases)" in out_skip
    assert "STATIC HINTS" in out_skip
    assert "tracemalloc" in out_skip and "not a proof" in out_skip


def test_compare_memory_verdict_zero_peak_bytes_use_positive_floor() -> None:
    from leetbench.reporting import _compare_memory_verdict

    def _entry(a: int, b: int) -> ComparisonEntry:
        ts = TimingStats(
            samples=1, median_ns=1.0, iqr_ns=0.0, q25_ns=1.0, q75_ns=1.0,
            min_ns=1.0, max_ns=1.0, p95_ns=1.0, raw_ns=[1.0],
        )
        return ComparisonEntry(
            size=1, stratum="random", stats_a=ts, stats_b=ts,
            memory_a=MemoryStats(True, a, a, ""), memory_b=MemoryStats(True, b, b, ""),
            speedup_a_over_b=1.0, faster="inconclusive",
            statistically_meaningful=False, note="",
        )

    # Old code formed ratios [0.0, inf] here; sqrt(0*inf)=nan misreported Similar.
    # Floored ratios are [1/5000, 10000/1], geometric mean ~1.41x.
    assert _compare_memory_verdict([_entry(5000, 0), _entry(0, 10000)]) == "A uses less"
    assert _compare_memory_verdict([_entry(5000, 0), _entry(0, 5000)]) == "Similar"
    assert _compare_memory_verdict([_entry(0, 5000)]) == "A uses less"
    assert _compare_memory_verdict([_entry(5000, 0)]) == "B uses less"
