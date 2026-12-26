#!/usr/bin/env python3
"""Build compact offline metadata catalog for newfacade/LeetCodeDataset (Apache-2.0).

Only accesses https://huggingface.co/datasets/newfacade/LeetCodeDataset/resolve/main/
or a local directory via --dataset-dir / LEETBENCH_DATASET_DIR, and never stores
problem prose or judge tests.
"""

from __future__ import annotations

import argparse
import ast
import gzip
import json
import os
import re
import shutil
import tempfile
import urllib.request
import warnings
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

HF_BASE_URL = "https://huggingface.co/datasets/newfacade/LeetCodeDataset/resolve/main"
ALLOWED_HOST = "huggingface.co"
SPLITS = ("train", "test")
FORBIDDEN_FIELDS = frozenset(
    {
        "problem_description",
        "query",
        "response",
        "completion",
        "test",
        "input_output",
    }
)
_ROMAN_NUMERALS = frozenset({"i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x"})
_TYPE_ALIASES: dict[str, str] = {
    "list[int]": "List[int]",
    "list[float]": "List[float]",
    "list[str]": "List[str]",
    "list[list[int]]": "List[List[int]]",
    "list[list[str]]": "List[List[str]]",
    "ListNode": "Optional[ListNode]",
    "ListNode | None": "Optional[ListNode]",
    "None | ListNode": "Optional[ListNode]",
    "TreeNode": "Optional[TreeNode]",
    "TreeNode | None": "Optional[TreeNode]",
    "None | TreeNode": "Optional[TreeNode]",
}


def _validate_hf_url(url: str) -> None:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme.lower() != "https" or host != ALLOWED_HOST:
        raise ValueError(
            f"Refusing non-HuggingFace URL {url!r}: only https://{ALLOWED_HOST}/... is permitted"
        )


def _slug_to_title(slug: str) -> str:
    words: list[str] = []
    for part in slug.split("-"):
        low = part.lower()
        if low in _ROMAN_NUMERALS:
            words.append(low.upper())
        else:
            words.append(part.capitalize())
    return " ".join(words)


def _normalize_type_str(raw: str) -> str:
    s = raw.strip()
    if (s.startswith("'") and s.endswith("'")) or (s.startswith('"') and s.endswith('"')):
        s = s[1:-1].strip()
    s = re.sub(r"Optional\[(['\"])([A-Za-z_][A-Za-z0-9_]*)\1\]", r"Optional[\2]", s)
    s = re.sub(r"List\[(['\"])([A-Za-z_][A-Za-z0-9_]*)\1\]", r"List[\2]", s)
    return _TYPE_ALIASES.get(s, s)


def _parse_starter_signature(
    starter_code: str,
    entry_point: str,
) -> tuple[str, list[str], list[str], str, list[str]]:
    method = entry_point.split(".", 1)[1].strip() if "." in entry_point else entry_point.strip()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        try:
            tree = ast.parse(starter_code)
        except IndentationError:
            tree = ast.parse(starter_code.rstrip() + "\n        pass\n")

    target_fn: ast.FunctionDef | None = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Solution":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method:
                    target_fn = item
                    break
            if target_fn is not None:
                break

    if target_fn is None:
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == method:
                target_fn = node
                break

    if target_fn is None:
        raise ValueError(f"Method {method!r} not found in starter_code")

    param_names: list[str] = []
    param_types: list[str] = []
    for arg in target_fn.args.args:
        if arg.arg == "self":
            continue
        param_names.append(arg.arg)
        if arg.annotation is not None:
            param_types.append(_normalize_type_str(ast.unparse(arg.annotation)))
        else:
            param_types.append("Any")

    return_type = (
        _normalize_type_str(ast.unparse(target_fn.returns))
        if target_fn.returns is not None
        else "Any"
    )

    prelude: list[str] = []
    all_types_text = " ".join([*param_types, return_type])
    for sym in ("ListNode", "TreeNode", "GraphNode"):
        if re.search(rf"\b{sym}\b", all_types_text):
            prelude.append(sym)

    return method, param_names, param_types, return_type, prelude


def _count_test_assertions(test_code: str) -> int:
    if not test_code or not test_code.strip():
        return 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(test_code)

    count = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assert):
            continue
        has_ellipsis = any(
            (isinstance(sub, ast.Constant) and sub.value is Ellipsis)
            or (isinstance(sub, ast.Name) and sub.id == "Ellipsis")
            for sub in ast.walk(node.test)
        )
        if not has_ellipsis:
            count += 1
    return count


def _load_split_lines(
    split: str,
    *,
    dataset_dir: Path | None,
) -> list[dict[str, Any]]:
    filename = f"LeetCodeDataset-{split}.jsonl"
    if dataset_dir is not None:
        local_path = dataset_dir / filename
        if local_path.is_file():
            with local_path.open("r", encoding="utf-8") as fh:
                return [json.loads(line) for line in fh if line.strip()]

    url = f"{HF_BASE_URL}/{filename}"
    _validate_hf_url(url)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f"leetbench_{split}_",
            suffix=".jsonl",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            with urllib.request.urlopen(url, timeout=120) as resp:
                shutil.copyfileobj(resp, tmp)
        with tmp_path.open("r", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def build_catalog(
    *,
    output_path: Path,
    dataset_dir: Path | None = None,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    seen_pairs: set[tuple[int, str]] = set()
    seen_ids: set[int] = set()
    seen_slugs: set[str] = set()

    for split in SPLITS:
        rows = _load_split_lines(split, dataset_dir=dataset_dir)
        for row in rows:
            qid = int(row["question_id"])
            slug = str(row["task_id"]).strip()
            pair = (qid, slug)
            if pair in seen_pairs or qid in seen_ids or slug in seen_slugs:
                continue
            seen_pairs.add(pair)
            seen_ids.add(qid)
            seen_slugs.add(slug)

            raw_tags = row.get("tags") or []
            tags = [
                t.strip().lower().replace(" ", "-")
                for t in raw_tags
                if isinstance(t, str) and t.strip()
            ]
            kind = tags[0] if tags else "dataset"
            difficulty = str(row.get("difficulty") or "Medium").strip() or "Medium"

            method, param_names, param_types, return_type, prelude = (
                _parse_starter_signature(
                    str(row["starter_code"]),
                    str(row["entry_point"]),
                )
            )
            case_count = _count_test_assertions(str(row.get("test") or ""))

            entry = {
                "id": qid,
                "slug": slug,
                "title": _slug_to_title(slug),
                "difficulty": difficulty,
                "kind": kind,
                "tags": tags,
                "method": method,
                "param_names": param_names,
                "param_types": param_types,
                "return_type": return_type,
                "prelude": prelude,
                "split": split,
                "case_count": case_count,
            }
            for forbidden in FORBIDDEN_FIELDS:
                assert forbidden not in entry
            entries.append(entry)

    entries.sort(key=lambda item: (item["id"], item["slug"]))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {
            "source": "newfacade/LeetCodeDataset",
            "license": "Apache-2.0",
            "count": len(entries),
            "problems": entries,
        },
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    compressed = gzip.compress(payload, compresslevel=9, mtime=0)
    tmp_out = output_path.with_suffix(".gz.tmp")
    try:
        tmp_out.write_bytes(compressed)
        os.replace(tmp_out, output_path)
    finally:
        tmp_out.unlink(missing_ok=True)

    return entries


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    default_out = repo_root / "src" / "leetbench" / "datasets" / "_dataset_catalog.json.gz"

    parser = argparse.ArgumentParser(
        description="Build offline metadata catalog for newfacade/LeetCodeDataset."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=default_out,
        help=f"Output .json.gz path (default: {default_out})",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Optional local directory containing LeetCodeDataset-{train,test}.jsonl",
    )
    args = parser.parse_args()

    dataset_dir = args.dataset_dir
    if dataset_dir is None:
        env_dir = os.environ.get("LEETBENCH_DATASET_DIR", "").strip()
        if env_dir:
            dataset_dir = Path(env_dir)

    entries = build_catalog(output_path=args.output, dataset_dir=dataset_dir)
    size_kb = args.output.stat().st_size / 1024.0
    print(
        f"Built {args.output} with {len(entries)} problems ({size_kb:.1f} KB gzipped)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
