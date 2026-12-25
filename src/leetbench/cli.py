from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Sequence

if TYPE_CHECKING:
    from leetbench.problems.spec import ProblemSpec

from leetbench.discovery import discover_config
from leetbench.models import (
    BenchmarkRuntimeError,
    BenchmarkTimeoutError,
    ConfigValidationError,
    DifferentialMismatchError,
    SolutionDiscoveryError,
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

_CONFIG_TEMPLATE = '''from __future__ import annotations

import random

from leetbench.generators import gen_list

INPUT_TYPE = "integer_list_and_target"
# SIZES = [250, 500, 1000, 2000, 4000]  # Optional: omit to use the adaptive geometric ladder
STRATA = ["random"]
MIN_N = 2
OFFICIAL_MAX_N = 10_000
OFFICIAL_CONSTRAINTS = {
    "n_min": 2,
    "n_max": 10_000,
    "val_min": -1_000_000_000,
    "val_max": 1_000_000_000,
    "target_min": -1_000_000_000,
    "target_max": 1_000_000_000,
}


def generate(n: int, rng: random.Random, stratum: str) -> tuple[list[int], int]:
    """Generate a deterministic (nums, target) test input tuple of size n."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 2:
        raise ValueError(f"Two Sum requires n >= 2, got {n!r}")
    nums = gen_list(n, rng, "random" if stratum == "random" else "repeated", low=0, high=10_000)
    i, j = sorted(rng.sample(range(n), 2))
    nums[i] = 400_000_001
    nums[j] = 400_000_003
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
    (optional `SIZES`, `STRATA`, `INPUT_TYPE`, `validate`, `compare_outputs`), or a
    curated preset selected with `-p/--problem`.
    When `--config` and `-p/--problem` are omitted, leetbench auto-discovers a nearby `config.py`."""

_ROOT_EPILOG = """Examples:
  # 1. Browse curated LeetCode problem presets
  leetbench problems list --list blind-75
  leetbench problems show two-sum

  # 2. Scaffold a ready-to-run config.py and sample solution.py (or from a preset)
  leetbench init
  leetbench init my_problem -p two-sum
  leetbench init my_problem -p 21 --standalone

  # 3. Benchmark a single solution (preset or nearby config.py)
  leetbench run solution.py
  leetbench run solution.py -p two-sum --sizes 100,500,2000
  leetbench run solution.py --config config.py --samples 20 --no-color

  # 4. Compare two solutions head-to-head with differential testing
  leetbench compare fast.py slow.py
  leetbench compare fast.py slow.py -p two-sum --json > report.json"""

_INIT_EPILOG = """Examples:
  leetbench init
  leetbench init ./two_sum_bench --solution-name two_sum.py
  leetbench init ./two_sum_bench -p two-sum
  leetbench init ./merge_lists -p 21 --standalone --force
  leetbench init ./custom_tree --template tree --standalone"""

_RUN_EPILOG = """Examples:
  leetbench run solution.py
  leetbench run solution.py --compact
  leetbench run solution.py -p two-sum --sizes 100,500,2000
  leetbench run solution.py -p 42 --offline
  leetbench run solution.py --template array --sizes 50,200,800
  leetbench run solution.py --config config.py --method twoSum
  leetbench run solution.py --strata random --samples 20 --json-out report.json"""

_COMPARE_EPILOG = """Examples:
  leetbench compare sol_a.py sol_b.py
  leetbench compare sol_a.py sol_b.py -c
  leetbench compare sol_a.py sol_b.py -p two-sum --sizes 100,500,2000
  leetbench compare sol_a.py sol_b.py -p 784 --unordered
  leetbench compare sol_a.py sol_b.py --template array-target --unordered
  leetbench compare sol_a.py sol_b.py --config config.py --method-a fast --method-b brute
  leetbench compare sol_a.py sol_b.py --no-profile --json"""

_PROBLEMS_EPILOG = """Examples:
  leetbench problems list --tier curated
  leetbench problems list --tier dataset --difficulty medium --limit 20
  leetbench problems list --list blind-75 --tag array
  leetbench problems show two-sum
  leetbench problems show 42 --offline
  leetbench problems sync --split test
  leetbench problems show https://leetcode.com/problems/merge-two-sorted-lists/ --json"""

_TEMPLATES_EPILOG = """Examples:
  leetbench templates list
  leetbench templates list --json"""

_TYPING_SYMBOLS: tuple[str, ...] = (
    "Any",
    "Callable",
    "Dict",
    "List",
    "Optional",
    "Sequence",
    "Set",
    "Tuple",
    "Union",
)


def _add_common_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-p",
        "--problem",
        required=False,
        default=None,
        metavar="REF",
        help=(
            "LeetCode preset ID, slug, alias, or URL "
            "(mutually exclusive with --config and --template)."
        ),
    )
    parser.add_argument(
        "--template",
        required=False,
        default=None,
        metavar="NAME",
        help=(
            "Reusable Tier-3 input template name (see 'leetbench templates list'; "
            "mutually exclusive with --config and -p/--problem)."
        ),
    )
    parser.add_argument(
        "--config",
        required=False,
        default=None,
        metavar="PATH",
        help=(
            "Path to the benchmark config.py file "
            "(mutually exclusive with -p/--problem and --template; auto-discovers a nearby config.py when omitted)."
        ),
    )
    parser.add_argument(
        "--unordered",
        action="store_true",
        help="Compare list outputs ignoring element ordering (for 'any order' problems).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Require locally cached Tier-2 dataset splits; fail instead of downloading.",
    )
    parser.add_argument(
        "--sizes",
        default=None,
        metavar="SIZES",
        help="Comma-separated list of positive unique input sizes (e.g. 100,500,2000).",
    )
    parser.add_argument(
        "--recursion-limit",
        type=int,
        default=None,
        metavar="INT",
        help="Opt-in worker sys.setrecursionlimit override (>= 50).",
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
        "-c",
        "--compact",
        action="store_true",
        help="Show a concise, at-a-glance summary report instead of the full report.",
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
        "-p",
        "--problem",
        default=None,
        metavar="REF",
        help="LeetCode problem ID, slug, alias, or URL to scaffold (mutually exclusive with --template).",
    )
    init_parser.add_argument(
        "--template",
        default=None,
        metavar="NAME",
        help="Reusable Tier-3 template name to scaffold (mutually exclusive with -p/--problem).",
    )
    init_parser.add_argument(
        "--offline",
        action="store_true",
        help="With -p/--problem, require locally cached Tier-2 dataset splits.",
    )
    init_parser.add_argument(
        "--standalone",
        action="store_true",
        help="With -p/--problem or --template, emit a self-contained config.py without importing leetbench.problems.",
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

    problems_parser = subparsers.add_parser(
        "problems",
        help="List, inspect, and sync LeetCode problem presets.",
        description="Browse Tier-1 curated and Tier-2 dataset presets without downloading datasets, inspect one preset, or sync splits.",
        epilog=_PROBLEMS_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    problems_subparsers = problems_parser.add_subparsers(
        dest="problems_command",
        required=True,
    )

    problems_list_parser = problems_subparsers.add_parser(
        "list",
        help="List problem presets.",
        description="List curated and dataset problem presets filtered by tier, tag, list, kind, difficulty, or search query.",
        epilog=_PROBLEMS_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    problems_list_parser.add_argument(
        "--tier",
        choices=["all", "curated", "dataset"],
        default="all",
        help="Filter by preset tier: all (default), curated (Tier-1), or dataset (Tier-2).",
    )
    problems_list_parser.add_argument(
        "--difficulty",
        type=lambda s: s.strip().lower(),
        choices=["easy", "medium", "hard"],
        default=None,
        help="Filter by problem difficulty (easy, medium, hard).",
    )
    problems_list_parser.add_argument(
        "--search",
        default=None,
        metavar="QUERY",
        help="Case-insensitive substring search across ID, slug, title, method, and aliases.",
    )
    problems_list_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="Limit the number of displayed rows (>= 1).",
    )
    problems_list_parser.add_argument(
        "--tag",
        default=None,
        help="Filter by problem tag (case-insensitive).",
    )
    problems_list_parser.add_argument(
        "--list",
        dest="list_name",
        default=None,
        help="Filter by curated list (e.g. blind-75, neetcode-150, grind-75, top-interview-150).",
    )
    problems_list_parser.add_argument(
        "--kind",
        default=None,
        help="Filter by problem kind (e.g. hash-table, tree, graph).",
    )
    problems_list_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the preset list as JSON to stdout.",
    )
    problems_list_parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI color output.",
    )

    problems_show_parser = problems_subparsers.add_parser(
        "show",
        help="Show details for a problem preset.",
        description="Display metadata, signature, constraints, cache status, and CLI examples without downloading datasets.",
        epilog=_PROBLEMS_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    problems_show_parser.add_argument(
        "ref",
        help="Problem ID, slug, alias, or LeetCode URL.",
    )
    problems_show_parser.add_argument(
        "--offline",
        action="store_true",
        help="Inspect offline metadata and cache status without network access.",
    )
    problems_show_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the preset details as JSON to stdout.",
    )
    problems_show_parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI color output.",
    )

    problems_sync_parser = problems_subparsers.add_parser(
        "sync",
        help="Pre-warm local SQLite cache for Tier-2 dataset splits.",
        description="Download and atomically cache newfacade/LeetCodeDataset splits into local SQLite.",
        epilog=_PROBLEMS_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    problems_sync_parser.add_argument(
        "--split",
        choices=["all", "train", "test"],
        default="all",
        help="Dataset split to sync: all (default), train, or test.",
    )
    problems_sync_parser.add_argument(
        "--force",
        action="store_true",
        help="Re-ingest split(s) even if already cached.",
    )
    problems_sync_parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI color output.",
    )

    templates_parser = subparsers.add_parser(
        "templates",
        help="List reusable Tier-3 input templates.",
        description="Inspect built-in stratified input templates for unlisted/arbitrary problems.",
        epilog=_TEMPLATES_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    templates_subparsers = templates_parser.add_subparsers(
        dest="templates_command",
        required=True,
    )
    templates_list_parser = templates_subparsers.add_parser(
        "list",
        help="List all built-in Tier-3 templates.",
        description="Display all 17 built-in stratified input templates.",
        epilog=_TEMPLATES_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    templates_list_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the template list as JSON to stdout.",
    )
    templates_list_parser.add_argument(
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


def _parse_sizes(raw: str | None) -> list[int] | None:
    if raw is None:
        return None
    if not raw.strip():
        raise ValueError(
            "--sizes must be a comma-separated list of positive unique integers"
        )
    parts = [part.strip() for part in raw.split(",")]
    if not parts or any(not part for part in parts):
        raise ValueError(
            "--sizes must be a comma-separated list of positive unique integers"
        )
    sizes: list[int] = []
    seen: set[int] = set()
    for part in parts:
        try:
            val = int(part)
        except ValueError as exc:
            raise ValueError(
                f"Invalid integer {part!r} in --sizes; expected comma-separated positive integers"
            ) from exc
        if val <= 0:
            raise ValueError(
                f"All --sizes values must be positive integers (> 0), got {val}"
            )
        if val in seen:
            raise ValueError(
                f"Duplicate size {val} in --sizes; sizes must be unique"
            )
        seen.add(val)
        sizes.append(val)
    return sizes


def _validate_existing_file(raw_path: str, label: str) -> Path:
    path = Path(raw_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"{label} file not found: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"{label} path is not a file: {path}")
    return path


def _validate_common_args(
    args: argparse.Namespace,
) -> tuple[
    list[str] | None,
    list[int] | None,
    Path | ProblemSpec | dict[str, Any],
    ProblemSpec | None,
]:
    if args.samples < 1:
        raise ValueError(f"--samples must be >= 1, got {args.samples}")
    if args.warmup < 0:
        raise ValueError(f"--warmup must be >= 0, got {args.warmup}")
    if not math.isfinite(args.timeout) or args.timeout <= 0.0:
        raise ValueError(f"--timeout must be > 0, got {args.timeout}")
    if args.recursion_limit is not None and args.recursion_limit < 50:
        raise ValueError(
            f"--recursion-limit must be >= 50, got {args.recursion_limit}"
        )
    provided = sum(
        1 for val in (args.config, args.problem, args.template) if val is not None
    )
    if provided > 1:
        raise ValueError(
            "--config, -p/--problem, and --template are mutually exclusive"
        )

    parsed_strata = _parse_strata(args.strata)
    parsed_sizes = _parse_sizes(args.sizes)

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
        config_target: Path | ProblemSpec | dict[str, Any] = _validate_existing_file(
            args.config, "Config"
        )
        spec: ProblemSpec | None = None
    elif args.problem is not None:
        from leetbench.problems import get_problem

        spec = get_problem(
            args.problem,
            offline=bool(args.offline),
            include_cases=False,
            unordered=bool(args.unordered),
        )
        config_target = spec
    elif args.template is not None:
        from leetbench.templates import get_template_meta

        tpl_meta = get_template_meta(args.template)
        config_target = {
            "kind": "template",
            "template": tpl_meta.name,
            "unordered": bool(args.unordered),
        }
        spec = None
    else:
        config_target = discover_config(sol_paths)
        spec = None

    return parsed_strata, parsed_sizes, config_target, spec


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


def _render_solution_stub(
    method: str,
    param_names: Sequence[str],
    param_types: Sequence[str],
    return_type: str,
    prelude: Sequence[str],
) -> str:
    type_strings = [*param_types, return_type]
    typing_needed = [
        sym
        for sym in _TYPING_SYMBOLS
        if any(re.search(rf"\b{sym}\b", ts) for ts in type_strings)
    ]

    lines: list[str] = ["from __future__ import annotations", ""]
    if typing_needed:
        lines.append(f"from typing import {', '.join(typing_needed)}")
    if prelude:
        lines.append(f"from leetbench.structures import {', '.join(prelude)}")
    if typing_needed or prelude:
        lines.append("")

    params_sig = ", ".join(
        f"{name}: {ptype}" for name, ptype in zip(param_names, param_types)
    )
    param_clause = f", {params_sig}" if params_sig else ""
    lines.extend(
        [
            "",
            "class Solution:",
            f"    def {method}(self{param_clause}) -> {return_type}:",
            "        ...",
            "",
        ]
    )
    return "\n".join(lines)


def _handle_init(args: argparse.Namespace) -> int:
    if args.problem is not None and args.template is not None:
        _err(
            "-p/--problem and --template are mutually exclusive.",
            hint="Pass either -p/--problem REF or --template NAME.",
        )
        return 2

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

    spec: ProblemSpec | None = None
    tpl_label: str | None = None

    if args.problem is not None:
        from leetbench.config_api import BenchmarkConfig
        from leetbench.problems import ProblemNotFoundError, get_problem

        try:
            spec = get_problem(
                args.problem,
                offline=bool(args.offline),
                include_cases=False,
            )
        except ProblemNotFoundError as exc:
            _err(
                str(exc),
                hint="Run 'leetbench problems list' to inspect available presets.",
            )
            return 2
        except ConfigValidationError as exc:
            _err(
                str(exc),
                hint="Verify the preset plugin, dataset cache, or problem reference.",
            )
            return 3
        if not args.force and config_path.exists() and solution_path.exists():
            _err(
                f"Refusing to overwrite existing files: {config_path}, {solution_path}",
                hint="Re-run with --force to overwrite, or target a different directory / --solution-name.",
            )
            return 2
        config_content = BenchmarkConfig.from_preset(
            spec.slug,
            offline=bool(args.offline),
            include_cases=False,
        ).to_config_py(standalone=bool(args.standalone))
        solution_content = _render_solution_stub(
            spec.method,
            spec.param_names,
            spec.param_types,
            spec.return_type,
            spec.prelude,
        )
    elif args.template is not None:
        from leetbench.templates import (
            TemplateNotFoundError,
            get_template,
            get_template_meta,
        )

        try:
            tpl_meta = get_template_meta(args.template)
        except TemplateNotFoundError as exc:
            _err(
                str(exc),
                hint="Run 'leetbench templates list' to inspect available templates.",
            )
            return 2
        if not args.force and config_path.exists() and solution_path.exists():
            _err(
                f"Refusing to overwrite existing files: {config_path}, {solution_path}",
                hint="Re-run with --force to overwrite, or target a different directory / --solution-name.",
            )
            return 2
        tpl_cfg = get_template(tpl_meta.name)
        config_content = tpl_cfg.to_config_py(standalone=bool(args.standalone))
        solution_content = _render_solution_stub(
            tpl_meta.method,
            tpl_meta.param_names,
            tpl_meta.param_types,
            tpl_meta.return_type,
            tpl_meta.prelude,
        )
        tpl_label = tpl_meta.name
    else:
        if not args.force and config_path.exists() and solution_path.exists():
            _err(
                f"Refusing to overwrite existing files: {config_path}, {solution_path}",
                hint="Re-run with --force to overwrite, or target a different directory / --solution-name.",
            )
            return 2
        config_content = _CONFIG_TEMPLATE
        solution_content = _SOLUTION_TEMPLATE

    target_dir.mkdir(parents=True, exist_ok=True)
    status_lines: list[str] = []
    if args.force or not config_path.exists():
        config_path.write_text(config_content, encoding="utf-8")
        status_lines.append(f"  Created: {config_path}")
    else:
        status_lines.append(f"  Skipped (already exists): {config_path}")

    if args.force or not solution_path.exists():
        solution_path.write_text(solution_content, encoding="utf-8")
        status_lines.append(f"  Created: {solution_path}")
    else:
        status_lines.append(f"  Skipped (already exists): {solution_path}")

    use_color = resolve_color(no_color=args.no_color, stream=sys.stdout)
    if spec is not None:
        header = f"Scaffolded LeetBench workspace for #{spec.id} {spec.title} ({spec.slug}):"
    elif tpl_label is not None:
        header = f"Scaffolded LeetBench workspace for template '{tpl_label}':"
    else:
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


def _handle_problems_list(args: argparse.Namespace) -> int:
    from leetbench.problems import list_problems

    if args.limit is not None and args.limit < 1:
        _err(
            f"--limit must be >= 1, got {args.limit}",
            hint="Pass a positive integer for --limit (for example, --limit 25).",
        )
        return 2

    metas = list_problems(
        tag=args.tag,
        list_name=args.list_name,
        kind=args.kind,
        tier=args.tier,
        difficulty=args.difficulty,
        search=args.search,
    )
    total_count = len(metas)
    curated_count = sum(1 for m in metas if m.tier == "curated")
    dataset_count = sum(1 for m in metas if m.tier == "dataset")
    display_metas = metas[: args.limit] if args.limit is not None else metas

    if args.json:
        payload = [
            {
                "id": m.id,
                "slug": m.slug,
                "title": m.title,
                "difficulty": m.difficulty,
                "tier": m.tier,
                "source": m.source,
                "split": m.split,
                "case_count": m.case_count,
                "kind": m.kind,
                "method": m.method,
                "tags": list(m.tags),
                "lists": list(m.lists),
                "aliases": list(m.aliases),
                "min_n": m.min_n,
                "official_max_n": m.official_max_n,
            }
            for m in display_metas
        ]
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
        return 0

    use_color = resolve_color(no_color=args.no_color, stream=sys.stdout)
    if not display_metas:
        sys.stdout.write("No curated presets matched the specified filters.\n")
        return 0

    headers = ["ID", "Slug", "Difficulty", "Tier", "Kind", "Method", "Lists"]
    rows = [
        [
            str(m.id),
            m.slug,
            m.difficulty,
            m.tier,
            m.kind,
            m.method,
            ", ".join(m.lists),
        ]
        for m in display_metas
    ]
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    def _fmt_row(cells: list[str], *, right_zero: bool = True) -> str:
        formatted = []
        for idx, cell in enumerate(cells):
            if idx == 0 and right_zero:
                formatted.append(cell.rjust(widths[idx]))
            else:
                formatted.append(cell.ljust(widths[idx]))
        return "  ".join(formatted)

    header_line = _fmt_row(headers)
    if use_color:
        header_line = f"\x1b[1m{header_line}\x1b[0m"
    sep_line = "  ".join("-" * w for w in widths)
    if len(display_metas) < total_count:
        footer = (
            f"Showing {len(display_metas)} of {total_count} preset(s) "
            f"({curated_count} curated, {dataset_count} dataset)"
        )
    else:
        footer = f"Total: {total_count} preset(s) ({curated_count} curated, {dataset_count} dataset)"
    lines = [header_line, sep_line, *(_fmt_row(r) for r in rows), "", footer]
    sys.stdout.write("\n".join(lines) + "\n")
    return 0


def _handle_problems_show(args: argparse.Namespace) -> int:
    from leetbench.problems import ProblemNotFoundError, get_problem, resolve_problem_ref

    meta = None
    plugin_spec = None
    try:
        meta = resolve_problem_ref(args.ref)
    except ProblemNotFoundError as exc:
        try:
            plugin_spec = get_problem(args.ref, fetch_dataset=False, offline=True)
        except ProblemNotFoundError:
            _err(
                str(exc),
                hint="Run 'leetbench problems list' to inspect available presets.",
            )
            return 2
        except ConfigValidationError as cfg_exc:
            _err(
                str(cfg_exc),
                hint="Verify the preset plugin or problem reference.",
            )
            return 3

    if meta is not None and meta.tier == "dataset":
        from leetbench.datasets.cache import DATASET_LICENSE, is_split_cached

        cached = is_split_cached(meta.split) if meta.split else False
        params_sig = ", ".join(
            f"{name}: {ptype}"
            for name, ptype in zip(meta.param_names, meta.param_types)
        )
        signature = f"def {meta.method}({params_sig}) -> {meta.return_type}"

        if args.json:
            payload = {
                "id": meta.id,
                "slug": meta.slug,
                "title": meta.title,
                "difficulty": meta.difficulty,
                "tier": meta.tier,
                "source": meta.source,
                "license": DATASET_LICENSE,
                "split": meta.split,
                "case_count": meta.case_count,
                "cached_locally": cached,
                "kind": meta.kind,
                "tags": list(meta.tags),
                "lists": list(meta.lists),
                "aliases": list(meta.aliases),
                "method": meta.method,
                "param_names": list(meta.param_names),
                "param_types": list(meta.param_types),
                "return_type": meta.return_type,
                "signature": signature,
                "prelude": list(meta.prelude),
                "min_n": meta.min_n,
                "official_max_n": meta.official_max_n,
            }
            sys.stdout.write(json.dumps(payload, indent=2) + "\n")
            return 0

        use_color = resolve_color(no_color=args.no_color, stream=sys.stdout)
        title_line = f"#{meta.id} {meta.title} ({meta.slug}) [{meta.difficulty}]"
        if use_color:
            title_line = f"\x1b[1;36m{title_line}\x1b[0m"
        lines = [
            title_line,
            f"  Tier: {meta.tier}",
            f"  Source: {meta.source} ({DATASET_LICENSE})",
            f"  Split: {meta.split}",
            f"  Static cases: {meta.case_count}",
            f"  Cached locally: {'yes' if cached else 'no'}",
            f"  Kind: {meta.kind}",
            f"  Tags: {', '.join(meta.tags) if meta.tags else 'none'}",
            f"  Aliases: {', '.join(meta.aliases) if meta.aliases else 'none'}",
            f"  Signature: {signature}",
            f"  Prelude: {', '.join(meta.prelude) if meta.prelude else 'none'}",
            f"  min_n / official_max_n: {meta.min_n} / {meta.official_max_n}",
            "",
            "CLI examples:",
            f"  leetbench init -p {meta.slug}",
            f"  leetbench run solution.py -p {meta.slug}",
            f"  leetbench compare sol_a.py sol_b.py -p {meta.slug}",
        ]
        sys.stdout.write("\n".join(lines) + "\n")
        return 0

    try:
        spec = plugin_spec if plugin_spec is not None else get_problem(meta.slug)  # type: ignore[union-attr]
    except ProblemNotFoundError as exc:
        _err(
            str(exc),
            hint="Run 'leetbench problems list' to inspect available presets.",
        )
        return 2
    except ConfigValidationError as exc:
        _err(
            str(exc),
            hint="Verify the preset plugin or problem reference.",
        )
        return 3

    params_sig = ", ".join(
        f"{name}: {ptype}" for name, ptype in zip(spec.param_names, spec.param_types)
    )
    signature = f"def {spec.method}({params_sig}) -> {spec.return_type}"

    if args.json:
        payload = {
            "id": spec.id,
            "slug": spec.slug,
            "title": spec.title,
            "difficulty": spec.difficulty,
            "tier": spec.tier,
            "source": spec.source,
            "kind": spec.kind,
            "tags": list(spec.tags),
            "lists": list(spec.lists),
            "aliases": list(spec.aliases),
            "method": spec.method,
            "param_names": list(spec.param_names),
            "param_types": list(spec.param_types),
            "return_type": spec.return_type,
            "signature": signature,
            "prelude": list(spec.prelude),
            "input_type": spec.input_type,
            "n_meaning": spec.n_meaning,
            "official_constraints": dict(spec.official_constraints),
            "min_n": spec.min_n,
            "official_max_n": spec.official_max_n,
            "default_sizes": list(spec.default_sizes),
            "strata": list(spec.strata),
            "recursive_prone": spec.recursive_prone,
        }
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
        return 0

    use_color = resolve_color(no_color=args.no_color, stream=sys.stdout)
    title_line = f"#{spec.id} {spec.title} ({spec.slug}) [{spec.difficulty}]"
    if use_color:
        title_line = f"\x1b[1;36m{title_line}\x1b[0m"
    lines = [
        title_line,
        f"  Tier: {spec.tier}",
        f"  Source: {spec.source}",
        f"  Kind: {spec.kind}",
        f"  Tags: {', '.join(spec.tags) if spec.tags else 'none'}",
        f"  Lists: {', '.join(spec.lists) if spec.lists else 'none'}",
        f"  Aliases: {', '.join(spec.aliases) if spec.aliases else 'none'}",
        f"  Signature: {signature}",
        f"  Prelude: {', '.join(spec.prelude) if spec.prelude else 'none'}",
        f"  Input type: {spec.input_type}",
        f"  n_meaning: {spec.n_meaning}",
        f"  min_n / official_max_n: {spec.min_n} / {spec.official_max_n}",
        f"  official_constraints: {json.dumps(spec.official_constraints)}",
        f"  default_sizes: {list(spec.default_sizes)}",
        f"  strata: {list(spec.strata)}",
        f"  recursive_prone: {spec.recursive_prone}",
        "",
        "CLI examples:",
        f"  leetbench init -p {spec.slug}",
        f"  leetbench run solution.py -p {spec.slug}",
        f"  leetbench compare sol_a.py sol_b.py -p {spec.slug}",
    ]
    sys.stdout.write("\n".join(lines) + "\n")
    return 0


def _handle_problems_sync(args: argparse.Namespace) -> int:
    from leetbench.datasets.cache import (
        DATASET_LICENSE,
        DATASET_REPO,
        VALID_SPLITS,
        get_cache_db_path,
        sync_dataset_cache,
    )

    splits = VALID_SPLITS if args.split == "all" else (args.split,)
    progress = _make_progress_printer(no_color=args.no_color)
    try:
        counts = sync_dataset_cache(
            splits=splits,
            force=bool(args.force),
            progress=progress,
        )
    except ConfigValidationError as exc:
        _err(
            str(exc),
            hint="Check network access or set LEETBENCH_DATASET_DIR to a local directory containing JSONL splits.",
        )
        return 3

    use_color = resolve_color(no_color=args.no_color, stream=sys.stdout)
    header = f"Synced {DATASET_REPO} ({DATASET_LICENSE}):"
    if use_color:
        header = f"\x1b[1;32m{header}\x1b[0m"
    lines = [header]
    for sp in splits:
        lines.append(f"  {sp}: {counts.get(sp, 0)} problem(s)")
    lines.append(f"  Cache DB: {get_cache_db_path()}")
    sys.stdout.write("\n".join(lines) + "\n")
    return 0


def _handle_templates_list(args: argparse.Namespace) -> int:
    from leetbench.templates import list_templates

    metas = list_templates()
    if args.json:
        payload = [
            {
                "name": m.name,
                "description": m.description,
                "method": m.method,
                "param_names": list(m.param_names),
                "param_types": list(m.param_types),
                "return_type": m.return_type,
                "prelude": list(m.prelude),
                "default_sizes": list(m.default_sizes),
                "strata": list(m.strata),
                "input_type": m.input_type,
            }
            for m in metas
        ]
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
        return 0

    use_color = resolve_color(no_color=args.no_color, stream=sys.stdout)
    headers = ["Name", "Method", "Params", "Default Sizes", "Description"]
    rows = [
        [
            m.name,
            m.method,
            ", ".join(f"{n}: {t}" for n, t in zip(m.param_names, m.param_types)),
            ",".join(str(s) for s in m.default_sizes),
            m.description,
        ]
        for m in metas
    ]
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    def _fmt_row(cells: list[str]) -> str:
        return "  ".join(cell.ljust(widths[idx]) for idx, cell in enumerate(cells))

    header_line = _fmt_row(headers)
    if use_color:
        header_line = f"\x1b[1m{header_line}\x1b[0m"
    sep_line = "  ".join("-" * w for w in widths)
    lines = [
        header_line,
        sep_line,
        *(_fmt_row(r) for r in rows),
        "",
        f"Total: {len(metas)} template(s)",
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

    if args.command == "problems":
        if args.problems_command == "list":
            return _handle_problems_list(args)
        if args.problems_command == "show":
            return _handle_problems_show(args)
        if args.problems_command == "sync":
            return _handle_problems_sync(args)
        _err(
            f"Unknown problems subcommand: {args.problems_command}",
            hint="Run 'leetbench problems --help' for usage.",
        )
        return 2

    if args.command == "templates":
        if args.templates_command == "list":
            return _handle_templates_list(args)
        _err(
            f"Unknown templates subcommand: {args.templates_command}",
            hint="Run 'leetbench templates --help' for usage.",
        )
        return 2

    from leetbench.problems import ProblemNotFoundError
    from leetbench.templates import TemplateNotFoundError

    try:
        strata, sizes, config_target, preset_spec = _validate_common_args(args)
    except ProblemNotFoundError as exc:
        _err(
            str(exc),
            hint="Run 'leetbench problems list' to inspect available presets.",
        )
        return 2
    except TemplateNotFoundError as exc:
        _err(
            str(exc),
            hint="Run 'leetbench templates list' to inspect available templates.",
        )
        return 2
    except FileNotFoundError as exc:
        msg = str(exc)
        if "Could not find config.py" in msg:
            hint = (
                "Pass --config PATH, -p/--problem REF, or run 'leetbench init' "
                "to scaffold a config.py and sample solution."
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
            eff_method = (
                args.method
                if args.method is not None
                else (preset_spec.method if preset_spec is not None else None)
            )
            result = run_benchmark(
                args.solution,
                config_target,
                method=eff_method,
                samples=args.samples,
                warmup=args.warmup,
                seed=args.seed,
                timeout=args.timeout,
                strata=strata,
                sizes=sizes,
                recursion_limit=args.recursion_limit,
                profile=not args.no_profile,
                unordered=bool(args.unordered),
                offline=bool(args.offline),
                progress=progress,
            )
            _emit_output(
                result,
                text_report=(
                    format_run_compact(result, color=report_color)
                    if args.compact
                    else format_run_report(result, color=report_color)
                ),
                emit_json=args.json,
                json_out=args.json_out,
            )
            return 0

        if args.command == "compare":
            eff_method = (
                args.method
                if args.method is not None
                else (preset_spec.method if preset_spec is not None else None)
            )
            result_cmp = compare_solutions(
                args.solution_a,
                args.solution_b,
                config_target,
                method=eff_method,
                method_a=args.method_a,
                method_b=args.method_b,
                samples=args.samples,
                warmup=args.warmup,
                seed=args.seed,
                timeout=args.timeout,
                strata=strata,
                sizes=sizes,
                recursion_limit=args.recursion_limit,
                profile=not args.no_profile,
                unordered=bool(args.unordered),
                offline=bool(args.offline),
                progress=progress,
            )
            _emit_output(
                result_cmp,
                text_report=(
                    format_compare_compact(result_cmp, color=report_color)
                    if args.compact
                    else format_compare_report(result_cmp, color=report_color)
                ),
                emit_json=args.json,
                json_out=args.json_out,
            )
            return 0

        _err(
            f"Unknown command: {args.command}",
            hint="Run 'leetbench --help' to list available subcommands (init, problems, run, compare).",
        )
        return 2

    except ProblemNotFoundError as exc:
        _err(
            str(exc),
            hint="Run 'leetbench problems list' to inspect available curated presets.",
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
