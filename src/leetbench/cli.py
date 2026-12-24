from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Sequence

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
    to_json_dict,
)
from leetbench.runner import compare_solutions, run_benchmark


def _add_common_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        required=True,
        metavar="PATH",
        help="Path to the benchmark config.py file.",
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
        description="Scientific local benchmarking CLI for Python LeetCode solutions.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run",
        help="Benchmark a single Solution implementation.",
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


def _err(message: str) -> None:
    print(f"leetbench: error: {message}", file=sys.stderr)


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


def _validate_common_args(args: argparse.Namespace) -> list[str] | None:
    if args.samples < 1:
        raise ValueError(f"--samples must be >= 1, got {args.samples}")
    if args.warmup < 0:
        raise ValueError(f"--warmup must be >= 0, got {args.warmup}")
    if not math.isfinite(args.timeout) or args.timeout <= 0.0:
        raise ValueError(f"--timeout must be > 0, got {args.timeout}")
    _validate_existing_file(args.config, "Config")
    if args.command == "run":
        _validate_existing_file(args.solution, "Solution")
    elif args.command == "compare":
        _validate_existing_file(args.solution_a, "Solution A")
        _validate_existing_file(args.solution_b, "Solution B")
    return _parse_strata(args.strata)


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

    try:
        strata = _validate_common_args(args)
    except (ValueError, FileNotFoundError) as exc:
        _err(str(exc))
        return 2

    try:
        if args.command == "run":
            result = run_benchmark(
                args.solution,
                args.config,
                method=args.method,
                samples=args.samples,
                warmup=args.warmup,
                seed=args.seed,
                timeout=args.timeout,
                strata=strata,
                profile=not args.no_profile,
            )
            _emit_output(
                result,
                text_report=format_run_report(result),
                emit_json=args.json,
                json_out=args.json_out,
            )
            return 0

        if args.command == "compare":
            result_cmp = compare_solutions(
                args.solution_a,
                args.solution_b,
                args.config,
                method=args.method,
                method_a=args.method_a,
                method_b=args.method_b,
                samples=args.samples,
                warmup=args.warmup,
                seed=args.seed,
                timeout=args.timeout,
                strata=strata,
                profile=not args.no_profile,
            )
            _emit_output(
                result_cmp,
                text_report=format_compare_report(result_cmp),
                emit_json=args.json,
                json_out=args.json_out,
            )
            return 0

        _err(f"Unknown command: {args.command}")
        return 2

    except ConfigValidationError as exc:
        _err(str(exc))
        return 3
    except SolutionDiscoveryError as exc:
        _err(str(exc))
        return 4
    except DifferentialMismatchError as exc:
        _err(str(exc))
        return 5
    except BenchmarkTimeoutError as exc:
        _err(str(exc))
        return 6
    except BenchmarkRuntimeError as exc:
        _err(str(exc))
        return 7
    except OSError as exc:
        _err(f"I/O error: {exc}")
        return 2
    except Exception as exc:
        _err(f"Internal error ({type(exc).__name__}): {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
