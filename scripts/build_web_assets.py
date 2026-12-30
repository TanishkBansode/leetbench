#!/usr/bin/env python3
"""Build static sharded JSON catalog and pure-Python WebAssembly bundle for cp-bench."""

from __future__ import annotations

import argparse
import ast
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final, Sequence

REPO_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
SRC_DIR: Final[Path] = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from leetbench.cli import _render_solution_stub  # noqa: E402
from leetbench.datasets.cache import VALID_SPLITS, get_cache_db_path, sync_dataset_cache  # noqa: E402
from leetbench.datasets.spec import (  # noqa: E402
    DatasetGenerator,
    infer_schema_from_cases,
    parse_test_cases,
    validate_supported_param_types,
)
from leetbench.generators import DEFAULT_STRATA  # noqa: E402
from leetbench.models import ConfigValidationError  # noqa: E402
from leetbench.problems import get_problem, list_problems  # noqa: E402
from leetbench.templates import get_template, list_templates  # noqa: E402

SCHEMA_VERSION: Final[str] = "1.0"
MAX_STATIC_CASES_PER_PROBLEM: Final[int] = 100

_EXAMPLE_METADATA: Final[dict[str, tuple[str, str]]] = {
    "01_linear_vs_binary_search": (
        "Linear vs Binary Search (O(N) vs O(log N))",
        "Compares O(log N) binary search against O(N) linear scan over sorted integer arrays.",
    ),
    "02_quadratic_vs_linear": (
        "Quadratic vs Linear Two Sum (O(N^2) vs O(N))",
        "Demonstrates O(N) hash-map vs O(N^2) nested-loop Two Sum under official LeetCode constraints.",
    ),
    "03_list_vs_deque_queue": (
        "List.pop(0) vs Deque.popleft() Queue (O(N^2) vs O(N))",
        "Contrasts O(N) collections.deque FIFO queue processing against O(N^2) list.pop(0).",
    ),
    "04_multiple_valid_outputs": (
        "Course Schedule II — Kahn BFS vs Iterative DFS",
        "Compares two valid topological sort algorithms using a custom order-independent validator.",
    ),
}

_WEB_TOP_MODULES: Final[tuple[str, ...]] = (
    "__init__.py",
    "models.py",
    "structures.py",
    "generators.py",
    "validators.py",
    "analysis.py",
    "discovery.py",
    "config_api.py",
    "reporting.py",
    "templates.py",
    "stats.py",
    "bench_core.py",
    "browser_runner.py",
)

_WEB_DATASET_MODULES: Final[tuple[str, ...]] = (
    "datasets/__init__.py",
    "datasets/spec.py",
)

_WEB_PROBLEM_CORE_MODULES: Final[tuple[str, ...]] = (
    "problems/__init__.py",
    "problems/spec.py",
    "problems/_index.py",
)

_EXCLUDED_WEB_PATHS: Final[frozenset[str]] = frozenset(
    {
        "cli.py",
        "runner.py",
        "_worker.py",
        "datasets/cache.py",
        "datasets/_dataset_catalog.json.gz",
    }
)


def _write_json(path: Path, payload: Any, *, compact: bool = False) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    if compact:
        text = json.dumps(payload, allow_nan=False, separators=(",", ":"))
    else:
        text = json.dumps(payload, allow_nan=False, indent=2) + "\n"
    raw = text.encode("utf-8")
    path.write_bytes(raw)
    return len(raw)


def _filter_json_cases(raw_cases: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep cases that serialize cleanly under strict RFC-8259 JSON (no NaN/Inf/sets)."""
    out: list[dict[str, Any]] = []
    for case in raw_cases:
        try:
            encoded = json.dumps(case, allow_nan=False, separators=(",", ":"))
            decoded = json.loads(encoded)
        except (TypeError, ValueError, OverflowError):
            continue
        if isinstance(decoded, dict):
            out.append(decoded)
    return out


def _extract_solution_method_from_source(source: str, fallback: str = "solve") -> str:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return fallback
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Solution":
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if not item.name.startswith("_"):
                        return item.name
    return fallback


def _load_rows_from_jsonl_dir(dataset_dir: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for split in VALID_SPLITS:
        jsonl_path = dataset_dir / f"LeetCodeDataset-{split}.jsonl"
        if not jsonl_path.is_file():
            continue
        with jsonl_path.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                    slug = str(item["task_id"]).strip()
                    rows[slug] = {
                        "slug": slug,
                        "question_id": int(item["question_id"]),
                        "split": split,
                        "starter_code": str(item["starter_code"]),
                        "entry_point": str(item["entry_point"]),
                        "test_code": str(item["test"]),
                    }
                except (KeyError, TypeError, ValueError) as exc:
                    raise ConfigValidationError(
                        f"Invalid JSONL row in {jsonl_path} line {line_no}: {exc}"
                    ) from exc
    return rows


def _load_rows_from_sqlite(db_path: Path) -> dict[str, dict[str, Any]]:
    if not db_path.is_file():
        return {}
    rows: dict[str, dict[str, Any]] = {}
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(str(db_path), timeout=30.0)
        cursor = conn.execute(
            "SELECT slug, question_id, split, starter_code, entry_point, test_code FROM problems"
        )
        for slug, qid, split, starter_code, entry_point, test_code in cursor:
            rows[str(slug)] = {
                "slug": str(slug),
                "question_id": int(qid),
                "split": str(split),
                "starter_code": str(starter_code),
                "entry_point": str(entry_point),
                "test_code": str(test_code),
            }
    except sqlite3.DatabaseError:
        return {}
    finally:
        if conn is not None:
            conn.close()
    return rows


def _load_tier2_rows(
    *,
    dataset_dir: Path | None,
    fetch_dataset: bool,
) -> dict[str, dict[str, Any]]:
    resolved_dir: Path | None = dataset_dir
    if resolved_dir is None:
        env_dir = os.environ.get("LEETBENCH_DATASET_DIR", "").strip()
        if env_dir:
            resolved_dir = Path(env_dir).expanduser()

    if resolved_dir is not None:
        return _load_rows_from_jsonl_dir(resolved_dir)

    if fetch_dataset:
        sync_dataset_cache(splits=VALID_SPLITS)

    return _load_rows_from_sqlite(get_cache_db_path())


def _render_tier2_standalone_config_py(
    meta: Any,
    norm_types: Sequence[str],
    schema: dict[str, Any],
) -> str:
    generator = DatasetGenerator(schema=schema)
    imports, gen_src = generator.to_standalone_source()
    input_type = ", ".join(norm_types) if norm_types else "dataset"
    default_sizes = [int(x) for x in schema.get("default_sizes", (25, 65, 160, 400))]
    min_n = int(schema.get("min_n", 1))
    official_constraints = {
        "source": "newfacade/LeetCodeDataset",
        "split": meta.split,
        "case_count": meta.case_count,
    }
    lines: list[str] = [
        "from __future__ import annotations",
        "",
        "import random",
        "from typing import Any",
        *imports,
        "",
        f"PROBLEM_ID = {meta.id!r}",
        f"PROBLEM_SLUG = {meta.slug!r}",
        f"PARAM_TYPES = {tuple(norm_types)!r}",
        f"RETURN_TYPE = {meta.return_type!r}",
        f"INPUT_TYPE = {input_type!r}",
        f"SIZES = {default_sizes!r}",
        f"STRATA = {list(DEFAULT_STRATA)!r}",
        f"MIN_N = {min_n!r}",
        "OFFICIAL_MAX_N = None",
        f"OFFICIAL_CONSTRAINTS = {official_constraints!r}",
        "",
        gen_src.rstrip(),
        "",
    ]
    return "\n".join(lines)


def build_tier1_assets(out_dir: Path) -> list[dict[str, Any]]:
    tier1_problems_dir = out_dir / "tier1" / "problems"
    shutil.rmtree(tier1_problems_dir, ignore_errors=True)
    tier1_problems_dir.mkdir(parents=True, exist_ok=True)

    metas = list_problems(tier="curated")
    index_entries: list[dict[str, Any]] = []

    for meta in metas:
        spec = get_problem(meta.slug)
        starter_code = _render_solution_stub(
            spec.method,
            spec.param_names,
            spec.param_types,
            spec.return_type,
            spec.prelude,
        )
        standalone_config_py = spec.to_benchmark_config().to_config_py(
            standalone=True, _spec=spec
        )
        chunk_rel = f"tier1/problems/{spec.slug}.json"
        chunk_payload = {
            "schema_version": SCHEMA_VERSION,
            "tier": "curated",
            "id": spec.id,
            "slug": spec.slug,
            "title": spec.title,
            "difficulty": spec.difficulty,
            "kind": spec.kind,
            "tags": list(spec.tags),
            "lists": list(spec.lists),
            "method": spec.method,
            "param_names": list(spec.param_names),
            "param_types": list(spec.param_types),
            "return_type": spec.return_type,
            "prelude": list(spec.prelude),
            "input_type": spec.input_type,
            "n_meaning": spec.n_meaning,
            "official_constraints": dict(spec.official_constraints),
            "min_n": spec.min_n,
            "official_max_n": spec.official_max_n,
            "default_sizes": list(spec.default_sizes),
            "strata": list(spec.strata),
            "recursive_prone": bool(spec.recursive_prone),
            "has_validate": spec.validate is not None,
            "has_compare_outputs": spec.compare_outputs is not None,
            "starter_code": starter_code,
            "standalone_config_py": standalone_config_py,
        }
        _write_json(out_dir / chunk_rel, chunk_payload, compact=False)

        index_entries.append(
            {
                "id": spec.id,
                "slug": spec.slug,
                "title": spec.title,
                "difficulty": spec.difficulty,
                "kind": spec.kind,
                "tags": list(spec.tags),
                "lists": list(spec.lists),
                "method": spec.method,
                "param_names": list(spec.param_names),
                "param_types": list(spec.param_types),
                "return_type": spec.return_type,
                "prelude": list(spec.prelude),
                "tier": "curated",
                "split": None,
                "case_count": None,
                "has_cases": spec.validate is not None,
                "supported": True,
                "chunk": chunk_rel,
            }
        )

    _write_json(
        out_dir / "tier1" / "index.json",
        {"schema_version": SCHEMA_VERSION, "problems": index_entries},
        compact=False,
    )
    return index_entries


def build_templates_assets(out_dir: Path) -> list[dict[str, Any]]:
    metas = list_templates()
    entries: list[dict[str, Any]] = []
    for meta in metas:
        cfg = get_template(meta.name)
        starter_code = _render_solution_stub(
            meta.method,
            meta.param_names,
            meta.param_types,
            meta.return_type,
            meta.prelude,
        )
        standalone_config_py = cfg.to_config_py(standalone=True)
        entries.append(
            {
                "name": meta.name,
                "description": meta.description,
                "method": meta.method,
                "param_names": list(meta.param_names),
                "param_types": list(meta.param_types),
                "return_type": meta.return_type,
                "prelude": list(meta.prelude),
                "default_sizes": list(meta.default_sizes),
                "strata": list(meta.strata),
                "input_type": meta.input_type,
                "starter_code": starter_code,
                "standalone_config_py": standalone_config_py,
            }
        )
    _write_json(
        out_dir / "templates" / "index.json",
        {"schema_version": SCHEMA_VERSION, "templates": entries},
        compact=False,
    )
    return entries


def build_examples_assets(
    out_dir: Path,
    *,
    examples_root: Path | None = None,
) -> list[dict[str, Any]]:
    ex_root = examples_root if examples_root is not None else (REPO_ROOT / "examples")
    entries: list[dict[str, Any]] = []
    if ex_root.is_dir():
        for ex_dir in sorted(p for p in ex_root.iterdir() if p.is_dir()):
            config_path = ex_dir / "config.py"
            if not config_path.is_file():
                continue
            sol_files = sorted(
                p
                for p in ex_dir.iterdir()
                if p.is_file() and p.suffix == ".py" and p.name != "config.py"
            )
            if len(sol_files) < 2:
                continue
            sol_a_path, sol_b_path = sol_files[0], sol_files[1]
            sol_a_code = sol_a_path.read_text(encoding="utf-8")
            sol_b_code = sol_b_path.read_text(encoding="utf-8")
            config_code = config_path.read_text(encoding="utf-8")
            method = _extract_solution_method_from_source(sol_a_code)

            default_title = ex_dir.name.replace("_", " ").title()
            default_desc = f"Repository example {ex_dir.name}."
            title, description = _EXAMPLE_METADATA.get(
                ex_dir.name, (default_title, default_desc)
            )
            entries.append(
                {
                    "id": ex_dir.name,
                    "title": title,
                    "description": description,
                    "method": method,
                    "solution_a_name": sol_a_path.name,
                    "solution_a_code": sol_a_code,
                    "solution_b_name": sol_b_path.name,
                    "solution_b_code": sol_b_code,
                    "config_code": config_code,
                }
            )

    _write_json(
        out_dir / "examples" / "index.json",
        {"schema_version": SCHEMA_VERSION, "examples": entries},
        compact=False,
    )
    return entries


def build_tier2_assets(
    out_dir: Path,
    *,
    dataset_dir: Path | None = None,
    fetch_dataset: bool = False,
) -> tuple[list[dict[str, Any]], int, dict[str, int]]:
    tier2_problems_dir = out_dir / "tier2" / "problems"
    shutil.rmtree(tier2_problems_dir, ignore_errors=True)
    tier2_problems_dir.mkdir(parents=True, exist_ok=True)

    rows = _load_tier2_rows(dataset_dir=dataset_dir, fetch_dataset=fetch_dataset)
    metas = list_problems(tier="dataset")

    index_entries: list[dict[str, Any]] = []
    tier2_with_cases = 0
    split_counts: dict[str, int] = {"train": 0, "test": 0}

    for meta in metas:
        if meta.split:
            split_counts[meta.split] = split_counts.get(meta.split, 0) + 1

        bb = f"{meta.id // 100:02d}"
        chunk_rel = f"tier2/problems/{bb}/{meta.slug}.json"
        row = rows.get(meta.slug)

        raw_starter = str(row.get("starter_code") or "") if row else ""
        raw_entry_point = str(row.get("entry_point") or "") if row else ""
        test_code = str(row.get("test_code") or "") if row else ""

        unsupported_reason: str | None = None
        supported = True
        try:
            norm_types = validate_supported_param_types(
                meta.param_types, slug=meta.slug
            )
        except ConfigValidationError as exc:
            supported = False
            unsupported_reason = str(exc)
            norm_types = tuple(meta.param_types)

        starter_code = raw_starter or _render_solution_stub(
            meta.method,
            meta.param_names,
            norm_types,
            meta.return_type,
            meta.prelude,
        )
        entry_point = raw_entry_point or f"Solution().{meta.method}"

        if not supported:
            has_cases = False
            total_case_count = 0
            cases: list[dict[str, Any]] = []
            schema: dict[str, Any] | None = None
            standalone_config_py: str | None = None
        else:
            raw_cases: list[dict[str, Any]] = []
            if test_code:
                try:
                    raw_cases = parse_test_cases(test_code, meta.param_names)
                    schema = infer_schema_from_cases(
                        meta.param_names, norm_types, raw_cases, slug=meta.slug
                    )
                except ConfigValidationError:
                    raw_cases = []
                    schema = infer_schema_from_cases(
                        meta.param_names, norm_types, [], slug=meta.slug
                    )
            else:
                schema = infer_schema_from_cases(
                    meta.param_names, norm_types, [], slug=meta.slug
                )

            json_cases = _filter_json_cases(raw_cases)
            total_case_count = len(json_cases)
            cases = json_cases[:MAX_STATIC_CASES_PER_PROBLEM]
            has_cases = len(cases) > 0
            if has_cases:
                tier2_with_cases += 1
            standalone_config_py = _render_tier2_standalone_config_py(
                meta, norm_types, schema
            )

        chunk_payload = {
            "schema_version": SCHEMA_VERSION,
            "tier": "dataset",
            "id": meta.id,
            "slug": meta.slug,
            "title": meta.title,
            "difficulty": meta.difficulty,
            "tags": list(meta.tags),
            "method": meta.method,
            "param_names": list(meta.param_names),
            "param_types": list(norm_types),
            "return_type": meta.return_type,
            "prelude": list(meta.prelude),
            "split": meta.split,
            "supported": supported,
            "unsupported_reason": unsupported_reason,
            "starter_code": starter_code,
            "entry_point": entry_point,
            "has_cases": has_cases,
            "total_case_count": total_case_count,
            "cases": cases,
            "schema": schema,
            "strata": list(DEFAULT_STRATA),
            "standalone_config_py": standalone_config_py,
        }
        _write_json(out_dir / chunk_rel, chunk_payload, compact=True)

        index_entries.append(
            {
                "id": meta.id,
                "slug": meta.slug,
                "title": meta.title,
                "difficulty": meta.difficulty,
                "kind": meta.kind,
                "tags": list(meta.tags),
                "lists": [],
                "method": meta.method,
                "param_names": list(meta.param_names),
                "param_types": list(norm_types),
                "return_type": meta.return_type,
                "prelude": list(meta.prelude),
                "tier": "dataset",
                "split": meta.split,
                "case_count": meta.case_count,
                "has_cases": has_cases,
                "supported": supported,
                "chunk": chunk_rel,
            }
        )

    _write_json(
        out_dir / "tier2" / "index.json",
        {"schema_version": SCHEMA_VERSION, "problems": index_entries},
        compact=True,
    )
    return index_entries, tier2_with_cases, split_counts


def build_python_web_zip(
    py_out_dir: Path,
    *,
    pkg_dir: Path | None = None,
) -> Path:
    src_pkg = pkg_dir if pkg_dir is not None else (SRC_DIR / "leetbench")
    if not src_pkg.is_dir():
        raise FileNotFoundError(f"leetbench package directory not found: {src_pkg}")

    rel_paths: list[str] = [
        *_WEB_TOP_MODULES,
        *_WEB_DATASET_MODULES,
        *_WEB_PROBLEM_CORE_MODULES,
    ]
    problem_mods = sorted(
        f"problems/{p.name}"
        for p in (src_pkg / "problems").glob("p*.py")
        if p.is_file()
    )
    rel_paths.extend(problem_mods)
    rel_paths = sorted(dict.fromkeys(rel_paths))

    for rel in rel_paths:
        if rel in _EXCLUDED_WEB_PATHS:
            raise RuntimeError(f"Excluded module listed for web zip: {rel}")
        src_file = src_pkg / rel
        if not src_file.is_file():
            raise FileNotFoundError(f"Required pure-Python module missing: {src_file}")

    py_out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = py_out_dir / "leetbench_web.zip"

    with tempfile.NamedTemporaryFile(
        dir=str(py_out_dir),
        prefix=".leetbench_web_",
        suffix=".zip.tmp",
        delete=False,
    ) as tmp_fh:
        tmp_path = Path(tmp_fh.name)

    try:
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for rel in rel_paths:
                src_file = src_pkg / rel
                info = zipfile.ZipInfo(
                    filename=f"leetbench/{rel}",
                    date_time=(2026, 1, 1, 0, 0, 0),
                )
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                zf.writestr(info, src_file.read_bytes())
        tmp_path.replace(zip_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    return zip_path


def build_web_assets(
    *,
    out_dir: Path,
    py_out_dir: Path,
    dataset_dir: Path | None = None,
    fetch_dataset: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)

    tier1_entries = build_tier1_assets(out_dir)
    template_entries = build_templates_assets(out_dir)
    example_entries = build_examples_assets(out_dir)
    tier2_entries, tier2_with_cases, tier2_splits = build_tier2_assets(
        out_dir,
        dataset_dir=dataset_dir,
        fetch_dataset=fetch_dataset,
    )

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "counts": {
            "total": len(tier1_entries) + len(tier2_entries),
            "tier1": len(tier1_entries),
            "tier2": len(tier2_entries),
            "tier2_with_cases": tier2_with_cases,
            "tier3_templates": len(template_entries),
            "examples": len(example_entries),
        },
        "tier2_splits": tier2_splits,
    }
    _write_json(out_dir / "manifest.json", manifest, compact=False)
    zip_path = build_python_web_zip(py_out_dir)
    manifest["python_zip_bytes"] = zip_path.stat().st_size
    return manifest


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate static sharded web catalog and pure-Python WebAssembly zip."
    )
    parser.add_argument(
        "--out",
        default="web/public/data",
        help="Output directory for static JSON data (default: web/public/data).",
    )
    parser.add_argument(
        "--py-out",
        default="web/public/python",
        help="Output directory for leetbench_web.zip (default: web/public/python).",
    )
    parser.add_argument(
        "--dataset-dir",
        default=None,
        help="Optional directory containing LeetCodeDataset-{train,test}.jsonl.",
    )
    parser.add_argument(
        "--fetch-dataset",
        action="store_true",
        help="Download missing train/test dataset splits via sync_dataset_cache.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    out_dir = Path(args.out).expanduser()
    py_out_dir = Path(args.py_out).expanduser()
    dataset_dir = (
        Path(args.dataset_dir).expanduser() if args.dataset_dir is not None else None
    )
    summary = build_web_assets(
        out_dir=out_dir,
        py_out_dir=py_out_dir,
        dataset_dir=dataset_dir,
        fetch_dataset=bool(args.fetch_dataset),
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
