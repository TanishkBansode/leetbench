from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Callable, Sequence

from leetbench.discovery import discover_config
from leetbench.models import (
    BenchmarkRuntimeError,
    BenchmarkTimeoutError,
    ConfigValidationError,
    DifferentialMismatchError,
    SolutionDiscoveryError,
)
from leetbench.reporting import (
    format_compare_report,
    format_run_report,
    resolve_color,
    to_json_dict,
)
from leetbench.runner import compare_solutions, run_benchmark

_CONFIG_TEMPLATE = '''from __future__ import annotations

import random

from leetbench.generators import gen_list

INPUT_TYPE = "integer_list_and_target"
# SIZES = [250, 500, 1000, 2000, 4000]  # Optional: omit to use the adaptive geometric ladder
STRATA = ["random"]


def generate(n: int, rng: random.Random, stratum: str) -> tuple[list[int], int]:
    """Generate a deterministic (nums, target) test input tuple of size n."""
    nums = gen_list(n, rng, "random" if stratum == "random" else "repeated", low=0, high=10_000)
    i, j = sorted(rng.sample(range(n), 2))
    nums[i] = 1_000_000_001
    nums[j] = 1_000_000_003
    target = nums[i] + nums[j]
    return (nums, target)


def validate(inputs: tuple[list[int], int], output: list[int]) -> bool:
    """Validate that output contains two distinct indices summing to target."""
    nums, target = inputs
    if not isinstance(output, list) or len(output) != 2:
        return False
    i, j = output
    if (
        not (isinstance(i, int) and isinstance(j, int))
        or isinstance(i, bool)
        or isinstance(j, bool)
    ):
        return False
    if i == j or not (0 <= i < len(nums)) or not (0 <= j < len(nums)):
        return False
    return nums[i] + nums[j] == target
'''

_SOLUTION_TEMPLATE = '''from __future__ import annotations


class Solution:
    """Sample O(N) hash-map Two Sum solution."""

    def twoSum(self, nums: list[int], target: int) -> list[int]:
        seen: dict[int, int] = {}
        for idx, value in enumerate(nums):
            complement = target - value
            if complement in seen:
                return [seen[complement], idx]
            seen[value] = idx
        return []
'''

_ROOT_DESCRIPTION = """Scientific local benchmarking CLI for Python LeetCode solutions.

Required files:
  - Solution file(s): Python module(s) defining `class Solution:` with a public method
    (use --method / --method-a / --method-b if multiple public methods exist).
  - Benchmark config: `config.py` defining `generate(n, rng[, stratum]) -> tuple`
    (optional `SIZES`, `STRATA`, `INPUT_TYPE`, `validate`, `compare_outputs`).
    When `--config` is omitted, leetbench auto-discovers a nearby `config.py`."""

_ROOT_EPILOG = """Examples:
  # 1. Scaffold a ready-to-run config.py and sample solution.py
  leetbench init
  leetbench init my_problem --solution-name two_sum.py

  # 2. Benchmark a single solution (auto-discovers nearby config.py)
  leetbench run solution.py
  leetbench run solution.py --config config.py --samples 20 --no-color

  # 3. Compare two solutions head-to-head with differential testing
  leetbench compare fast.py slow.py
  leetbench compare fast.py slow.py --config config.py --json > report.json"""

_INIT_EPILOG = """Examples:
  leetbench init
  leetbench init ./two_sum_bench --solution-name two_sum.py
  leetbench init . --force"""

_RUN_EPILOG = """Examples:
  leetbench run solution.py
  leetbench run solution.py --config config.py --method twoSum
  leetbench run solution.py --strata random --samples 20 --json-out report.json"""

_COMPARE_EPILOG = """Examples:
  leetbench compare sol_a.py sol_b.py
  leetbench compare sol_a.py sol_b.py --config config.py --method-a fast --method-b brute
  leetbench compare sol_a.py sol_b.py --no-profile --json"""


def _add_common_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        required=False,
        default=None,
        metavar="PATH",
        help=(
            "Path to the benchmark config.py file "
            "(optional: auto-discovers a nearby config.py when omitted)."
        ),
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=15,
        help="Number of timed samples per (size, stratum) (default: 15, >= 1).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=3,
        help="Number of untimed warmup iterations per (size, stratum) (default: 3, >= 0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base deterministic RNG seed (default: 42).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=10.0,
        help="Hard timeout in seconds per isolated worker (default: 10.0, > 0).",
    )
    parser.add_argument(
        "--strata",
        default=None,
        help="Comma-separated list of stratum names to run (e.g. random,sorted,degenerate).",
    )
    parser.add_argument(
        "--no-profile",
        action="store_true",
        help="Disable cProfile hotspot collection.",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI color output in terminal reports and progress lines.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the JSON report only to stdout.",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        metavar="PATH",
        help="Write the JSON report to PATH (still prints text report unless --json is set).",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="leetbench",
        description=_ROOT_DESCRIPTION,
        epilog=_ROOT_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_parser = subparsers.add_parser(
        "init",
        help="Scaffold a starter config.py and sample solution file.",
        description=(
            "Create a ready-to-edit config.py (using the adaptive size ladder by default) "
            "and a sample Solution file so `leetbench run` works immediately."
        ),
        epilog=_INIT_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    init_parser.add_argument(
        "directory",
        nargs="?",
        default=".",
        help="Target directory for scaffolded files (default: current directory).",
    )
    init_parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing config.py or solution file if present.",
    )
    init_parser.add_argument(
        "--solution-name",
        default="solution.py",
        metavar="FILENAME",
        help="Filename for the sample Solution file (default: solution.py).",
    )
    init_parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI color output.",
    )

    run_parser = subparsers.add_parser(
        "run",
        help="Benchmark a single Solution implementation.",
        description=(
            "Validate, time, measure memory & opcodes, fit scaling, and profile a single "
            "Solution class. Auto-discovers config.py if --config is omitted."
        ),
        epilog=_RUN_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    run_parser.add_argument("solution", help="Path to the solution .py file.")
    run_parser.add_argument(
        "--method",
        default=None,
        metavar="NAME",
        help="Explicit Solution method name to benchmark.",
    )
    _add_common_options(run_parser)

    cmp_parser = subparsers.add_parser(
        "compare",
        help="Differentially test and benchmark two Solution implementations head-to-head.",
        description=(
            "Differentially verify correctness and run interleaved A/B timing, memory, "
            "bootstrap CI, A/A noise floor, and scaling analysis. Auto-discovers config.py "
            "if --config is omitted."
        ),
        epilog=_COMPARE_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    cmp_parser.add_argument("solution_a", help="Path to Solution A .py file.")
    cmp_parser.add_argument("solution_b", help="Path to Solution B .py file.")
    cmp_parser.add_argument(
        "--method",
        default=None,
        metavar="NAME",
        help="Explicit Solution method name for both A and B (unless overridden).",
    )
    cmp_parser.add_argument(
        "--method-a",
        default=None,
        metavar="NAME",
        help="Explicit Solution method name for Solution A.",
    )
    cmp_parser.add_argument(
        "--method-b",
        default=None,
        metavar="NAME",
        help="Explicit Solution method name for Solution B.",
    )
    _add_common_options(cmp_parser)

    return parser


def _err(message: str, *, hint: str | None = None) -> None:
    print(f"Error: {message}", file=sys.stderr)
    if hint:
        print(f"Hint: {hint}", file=sys.stderr)


def _make_progress_printer(*, no_color: bool) -> Callable[[str], None]:
    use_color = resolve_color(no_color=no_color, stream=sys.stderr)

    def _emit(msg: str) -> None:
        line = f"[leetbench] {msg}"
        if use_color:
            line = f"\x1b[2m{line}\x1b[0m"
        sys.stderr.write(line + "\n")
        sys.stderr.flush()

    return _emit


def _parse_strata(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    parts = [part.strip() for part in raw.split(",")]
    if not parts or any(not part for part in parts):
        raise ValueError(
            "--strata must be a comma-separated list of non-empty stratum names"
        )
    return parts


def _validate_existing_file(raw_path: str, label: str) -> Path:
    path = Path(raw_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"{label} file not found: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"{label} path is not a file: {path}")
    return path


def _validate_common_args(
    args: argparse.Namespace,
) -> tuple[list[str] | None, Path]:
    if args.samples < 1:
        raise ValueError(f"--samples must be >= 1, got {args.samples}")
    if args.warmup < 0:
        raise ValueError(f"--warmup must be >= 0, got {args.warmup}")
    if not math.isfinite(args.timeout) or args.timeout <= 0.0:
        raise ValueError(f"--timeout must be > 0, got {args.timeout}")

    if args.command == "run":
        sol_path = _validate_existing_file(args.solution, "Solution")
        sol_paths = [sol_path]
    elif args.command == "compare":
        sol_a = _validate_existing_file(args.solution_a, "Solution A")
        sol_b = _validate_existing_file(args.solution_b, "Solution B")
        sol_paths = [sol_a, sol_b]
    else:
        sol_paths = []

    if args.config is not None:
        config_path = _validate_existing_file(args.config, "Config")
    else:
        config_path = discover_config(sol_paths)

    return _parse_strata(args.strata), config_path


def _emit_output(
    result: object,
    *,
    text_report: str,
    emit_json: bool,
    json_out: str | None,
) -> None:
    json_text: str | None = None
    if emit_json or json_out is not None:
        payload = to_json_dict(result)  # type: ignore[arg-type]
        json_text = json.dumps(payload, indent=2) + "\n"

    if json_out is not None:
        out_path = Path(json_out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json_text or "", encoding="utf-8")

    if emit_json:
        sys.stdout.write(json_text or "")
    else:
        sys.stdout.write(text_report)


def _handle_init(args: argparse.Namespace) -> int:
    sol_name = str(args.solution_name).strip()
    if (
        not sol_name
        or sol_name in (".", "..")
        or "/" in sol_name
        or "\\" in sol_name
        or not sol_name.endswith(".py")
    ):
        _err(
            f"Invalid --solution-name {args.solution_name!r}.",
            hint="Pass a Python filename ending in .py (for example, --solution-name solution.py).",
        )
        return 2
    if sol_name == "config.py":
        _err(
            "--solution-name cannot be 'config.py' because config.py is reserved for the benchmark config.",
            hint="Choose another filename such as --solution-name solution.py.",
        )
        return 2

    target_dir = Path(args.directory).expanduser()
    if target_dir.exists() and not target_dir.is_dir():
        _err(
            f"Target path exists and is not a directory: {target_dir}",
            hint="Pass a directory path or omit the directory argument to use the current directory.",
        )
        return 2

    config_path = target_dir / "config.py"
    solution_path = target_dir / sol_name
    dir_conflicts = [p for p in (config_path, solution_path) if p.is_dir()]
    if dir_conflicts:
        joined = ", ".join(str(p) for p in dir_conflicts)
        _err(
            f"Target file path is an existing directory: {joined}",
            hint="Choose a different directory or --solution-name.",
        )
        return 2

    if not args.force and config_path.exists() and solution_path.exists():
        _err(
            f"Refusing to overwrite existing files: {config_path}, {solution_path}",
            hint="Re-run with --force to overwrite, or target a different directory / --solution-name.",
        )
        return 2

    target_dir.mkdir(parents=True, exist_ok=True)
    status_lines: list[str] = []
    if args.force or not config_path.exists():
        config_path.write_text(_CONFIG_TEMPLATE, encoding="utf-8")
        status_lines.append(f"  Created: {config_path}")
    else:
        status_lines.append(f"  Skipped (already exists): {config_path}")

    if args.force or not solution_path.exists():
        solution_path.write_text(_SOLUTION_TEMPLATE, encoding="utf-8")
        status_lines.append(f"  Created: {solution_path}")
    else:
        status_lines.append(f"  Skipped (already exists): {solution_path}")

    use_color = resolve_color(no_color=args.no_color, stream=sys.stdout)
    header = "Scaffolded LeetBench workspace:"
    if use_color:
        header = f"\x1b[1;32m{header}\x1b[0m"
    lines = [
        header,
        *status_lines,
        "",
        "Next steps:",
        f"  leetbench run {solution_path}",
        f"  leetbench compare {solution_path} <other_solution.py>",
    ]
    sys.stdout.write("\n".join(lines) + "\n")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `leetbench`."""
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        return code if isinstance(code, int) else 2

    if args.command == "init":
        try:
            return _handle_init(args)
        except OSError as exc:
            _err(
                f"I/O error during init: {exc}",
                hint="Check directory permissions and verify the target path is writable.",
            )
            return 2

    try:
        strata, config_path = _validate_common_args(args)
    except FileNotFoundError as exc:
        msg = str(exc)
        if "Could not find config.py" in msg:
            hint = (
                "Pass --config PATH or run 'leetbench init' to scaffold a config.py "
                "and sample solution."
            )
        else:
            hint = "Verify the file path exists, or run 'leetbench --help' for usage."
        _err(msg, hint=hint)
        return 2
    except ConfigValidationError as exc:
        _err(
            str(exc),
            hint="Pass --config PATH explicitly to select which config.py to use.",
        )
        return 3
    except ValueError as exc:
        _err(
            str(exc),
            hint="Check option bounds with 'leetbench run --help' or 'leetbench compare --help'.",
        )
        return 2

    progress = _make_progress_printer(no_color=args.no_color)
    report_color = resolve_color(no_color=args.no_color, stream=sys.stdout)

    try:
        if args.command == "run":
            result = run_benchmark(
                args.solution,
                config_path,
                method=args.method,
                samples=args.samples,
                warmup=args.warmup,
                seed=args.seed,
                timeout=args.timeout,
                strata=strata,
                profile=not args.no_profile,
                progress=progress,
            )
            _emit_output(
                result,
                text_report=format_run_report(result, color=report_color),
                emit_json=args.json,
                json_out=args.json_out,
            )
            return 0

        if args.command == "compare":
            result_cmp = compare_solutions(
                args.solution_a,
                args.solution_b,
                config_path,
                method=args.method,
                method_a=args.method_a,
                method_b=args.method_b,
                samples=args.samples,
                warmup=args.warmup,
                seed=args.seed,
                timeout=args.timeout,
                strata=strata,
                profile=not args.no_profile,
                progress=progress,
            )
            _emit_output(
                result_cmp,
                text_report=format_compare_report(result_cmp, color=report_color),
                emit_json=args.json,
                json_out=args.json_out,
            )
            return 0

        _err(
            f"Unknown command: {args.command}",
            hint="Run 'leetbench --help' to list available subcommands (init, run, compare).",
        )
        return 2

    except ConfigValidationError as exc:
        _err(
            str(exc),
            hint=(
                "Ensure config.py defines generate(n, rng[, stratum]) returning a tuple of "
                "positional args (and valid optional SIZES, STRATA, validate, compare_outputs)."
            ),
        )
        return 3
    except SolutionDiscoveryError as exc:
        _err(
            str(exc),
            hint=(
                "Ensure the solution file defines 'class Solution:' with a public method, "
                "or pass --method NAME (or --method-a / --method-b in compare)."
            ),
        )
        return 4
    except DifferentialMismatchError as exc:
        _err(
            str(exc),
            hint=(
                "Both solutions must produce equivalent outputs on all generated cases "
                "(define config.validate / config.compare_outputs if multiple outputs are valid)."
            ),
        )
        return 5
    except BenchmarkTimeoutError as exc:
        _err(
            str(exc),
            hint=(
                "Increase --timeout SEC, reduce SIZES in config.py, or optimize the "
                "timed-out implementation."
            ),
        )
        return 6
    except BenchmarkRuntimeError as exc:
        _err(
            str(exc),
            hint=(
                "Inspect the traceback above; verify the Solution method and config.py "
                "handle all generated inputs without raising."
            ),
        )
        return 7
    except OSError as exc:
        _err(
            f"I/O error: {exc}",
            hint="Check file paths and permissions (for example, --json-out destination).",
        )
        return 2
    except Exception as exc:
        _err(f"Internal error ({type(exc).__name__}): {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
