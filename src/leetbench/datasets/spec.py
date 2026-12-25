from __future__ import annotations

import ast
import json
import math
import random
import re
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Callable, Final

from leetbench.generators import (
    DEFAULT_STRATA,
    gen_binary_tree,
    gen_char_grid,
    gen_dag_edges,
    gen_intervals,
    gen_linked_list,
    gen_list,
    gen_matrix,
    gen_string,
    gen_string_list,
    validate_stratum,
)
from leetbench.models import ConfigValidationError
from leetbench.problems.spec import _is_ordered_inner_list
from leetbench.structures import (
    ListNode,
    TreeNode,
    clone_value,
    linked_list_to_list,
    list_to_linked_list,
    list_to_tree,
    safe_repr,
    tree_to_list,
    values_equal,
)
from leetbench.validators import (
    compare_unordered_elements,
    compare_unordered_lists_of_lists,
)

SUPPORTED_PARAM_TYPES: Final[frozenset[str]] = frozenset(
    {
        "int",
        "float",
        "bool",
        "str",
        "List[int]",
        "List[float]",
        "List[str]",
        "List[List[int]]",
        "List[List[str]]",
        "Optional[ListNode]",
        "Optional[TreeNode]",
    }
)

_TYPE_ALIASES: Final[dict[str, str]] = {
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

_K_CORRELATED_NAMES: Final[frozenset[str]] = frozenset(
    {"k", "m", "pos", "index", "idx", "count", "steps", "limit", "length"}
)


class _SkipAssertion(Exception):
    """Internal control flow for skipping unsupported individual assertions."""


def normalize_type_annotation(raw: str) -> str:
    """Normalize forward-ref quotes and Python 3.10+ aliases to canonical LeetCode types."""
    s = raw.strip()
    if (s.startswith("'") and s.endswith("'")) or (s.startswith('"') and s.endswith('"')):
        s = s[1:-1].strip()
    s = re.sub(r"Optional\[(['\"])([A-Za-z_][A-Za-z0-9_]*)\1\]", r"Optional[\2]", s)
    s = re.sub(r"List\[(['\"])([A-Za-z_][A-Za-z0-9_]*)\1\]", r"List[\2]", s)
    return _TYPE_ALIASES.get(s, s)


def validate_supported_param_types(
    param_types: Sequence[str],
    *,
    slug: str | None = None,
) -> tuple[str, ...]:
    """Validate that all parameter types are supported by Tier-2 DatasetGenerator."""
    normalized: list[str] = []
    for raw in param_types:
        norm = normalize_type_annotation(raw)
        if norm not in SUPPORTED_PARAM_TYPES:
            label = slug or "<dataset>"
            raise ConfigValidationError(
                f"Problem {label!r} uses unsupported parameter type {raw!r}. "
                "Use '--template <name>' or a custom config.py for this problem."
            )
        normalized.append(norm)
    return tuple(normalized)


def _ast_eval_literal(node: ast.AST) -> Any:
    """Pure-AST literal evaluator (never uses eval/exec)."""
    if isinstance(node, ast.Constant):
        if node.value is Ellipsis:
            raise _SkipAssertion()
        if isinstance(node.value, (int, float, str, bytes, bool)) or node.value is None:
            return node.value
        raise _SkipAssertion()

    if isinstance(node, ast.UnaryOp):
        operand = _ast_eval_literal(node.operand)
        if isinstance(node.op, ast.USub):
            if isinstance(operand, (int, float)) and not isinstance(operand, bool):
                return -operand
            raise _SkipAssertion()
        if isinstance(node.op, ast.UAdd):
            if isinstance(operand, (int, float)) and not isinstance(operand, bool):
                return +operand
            raise _SkipAssertion()
        if isinstance(node.op, ast.Invert):
            if isinstance(operand, int) and not isinstance(operand, bool):
                return ~operand
            raise _SkipAssertion()
        raise _SkipAssertion()

    if isinstance(node, ast.List):
        return [_ast_eval_literal(elt) for elt in node.elts]

    if isinstance(node, ast.Tuple):
        return tuple(_ast_eval_literal(elt) for elt in node.elts)

    if isinstance(node, ast.Set):
        try:
            return {_ast_eval_literal(elt) for elt in node.elts}
        except TypeError as exc:
            raise _SkipAssertion() from exc

    if isinstance(node, ast.Dict):
        out_dict: dict[Any, Any] = {}
        for k_node, v_node in zip(node.keys, node.values):
            if k_node is None:
                raise _SkipAssertion()
            try:
                out_dict[_ast_eval_literal(k_node)] = _ast_eval_literal(v_node)
            except TypeError as exc:
                raise _SkipAssertion() from exc
        return out_dict

    if isinstance(node, ast.Name):
        ident = node.id
        if ident == "Ellipsis":
            raise _SkipAssertion()
        if ident == "inf":
            return float("inf")
        if ident in ("null", "None"):
            return None
        if ident in ("true", "True"):
            return True
        if ident in ("false", "False"):
            return False
        raise _SkipAssertion()

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn_name = node.func.id
        if node.keywords:
            raise _SkipAssertion()
        if fn_name == "list_node":
            if len(node.args) == 0:
                return {"__type__": "list_node", "values": []}
            if len(node.args) == 1:
                vals = _ast_eval_literal(node.args[0])
                if not isinstance(vals, list):
                    raise _SkipAssertion()
                return {"__type__": "list_node", "values": vals}
            raise _SkipAssertion()

        if fn_name == "tree_node":
            if len(node.args) == 0:
                return {"__type__": "tree_node", "values": []}
            if len(node.args) == 1:
                vals = _ast_eval_literal(node.args[0])
                if not isinstance(vals, list):
                    raise _SkipAssertion()
                return {"__type__": "tree_node", "values": vals}
            raise _SkipAssertion()

        if fn_name == "float":
            if len(node.args) != 1:
                raise _SkipAssertion()
            arg = _ast_eval_literal(node.args[0])
            if isinstance(arg, str):
                cleaned = arg.strip().lower()
                if cleaned in ("inf", "+inf", "infinity", "+infinity"):
                    return float("inf")
                if cleaned in ("-inf", "-infinity"):
                    return float("-inf")
                if cleaned == "nan":
                    return float("nan")
            if isinstance(arg, (int, float, str)) and not isinstance(arg, bool):
                try:
                    return float(arg)
                except ValueError as exc:
                    raise _SkipAssertion() from exc
            raise _SkipAssertion()

        if fn_name == "set":
            if len(node.args) == 0:
                return set()
            if len(node.args) == 1:
                arg = _ast_eval_literal(node.args[0])
                if isinstance(arg, (list, tuple, set)):
                    try:
                        return set(arg)
                    except TypeError as exc:
                        raise _SkipAssertion() from exc
            raise _SkipAssertion()

        if fn_name == "tuple":
            if len(node.args) == 0:
                return ()
            if len(node.args) == 1:
                arg = _ast_eval_literal(node.args[0])
                if isinstance(arg, (list, tuple, set)):
                    return tuple(arg)
            raise _SkipAssertion()

        if fn_name == "dict":
            if len(node.args) == 0:
                return {}
            if len(node.args) == 1:
                arg = _ast_eval_literal(node.args[0])
                if isinstance(arg, (dict, list, tuple)):
                    try:
                        return dict(arg)
                    except (TypeError, ValueError) as exc:
                        raise _SkipAssertion() from exc
            raise _SkipAssertion()

        raise _SkipAssertion()

    raise _SkipAssertion()


def _is_candidate_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "candidate"
    )


def _extract_candidate_args(
    call_node: ast.Call,
    param_names: Sequence[str],
) -> list[Any]:
    if call_node.args and call_node.keywords:
        raise _SkipAssertion()
    if call_node.args:
        return [_ast_eval_literal(arg) for arg in call_node.args]

    kw_map: dict[str, Any] = {}
    for kw in call_node.keywords:
        if kw.arg is None:
            raise _SkipAssertion()
        kw_map[kw.arg] = _ast_eval_literal(kw.value)

    if param_names:
        if any(k not in param_names for k in kw_map):
            raise _SkipAssertion()
        if set(param_names).issubset(kw_map.keys()):
            return [kw_map[name] for name in param_names]
        # Only accept omitted trailing defaulted params (strict contiguous prefix).
        provided_indices = [
            idx for idx, name in enumerate(param_names) if name in kw_map
        ]
        if provided_indices == list(range(len(kw_map))):
            return [kw_map[name] for name in param_names[: len(kw_map)]]
        raise _SkipAssertion()
    if kw_map:
        raise _SkipAssertion()
    return []


def parse_test_cases(
    test_code: str,
    param_names: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Parse `def check(candidate): ...` assertions purely via Python AST (never eval/exec)."""
    if not isinstance(test_code, str) or not test_code.strip():
        return []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        try:
            tree = ast.parse(test_code)
        except SyntaxError as exc:
            raise ConfigValidationError(
                f"Failed to AST-parse dataset test code: {exc}"
            ) from exc

    cases: list[dict[str, Any]] = []
    total_asserts = 0

    for node in ast.walk(tree):
        if not isinstance(node, ast.Assert):
            continue
        total_asserts += 1
        test_expr = node.test

        try:
            if (
                isinstance(test_expr, ast.Compare)
                and len(test_expr.ops) == 1
                and isinstance(test_expr.ops[0], ast.Eq)
                and len(test_expr.comparators) == 1
            ):
                left = test_expr.left
                right = test_expr.comparators[0]
                if _is_candidate_call(left):
                    assert isinstance(left, ast.Call)
                    args = _extract_candidate_args(left, param_names)
                    expected = _ast_eval_literal(right)
                    cases.append(
                        {"args": args, "expected": expected, "compare_kind": "eq"}
                    )
                    continue
                if _is_candidate_call(right):
                    assert isinstance(right, ast.Call)
                    args = _extract_candidate_args(right, param_names)
                    expected = _ast_eval_literal(left)
                    cases.append(
                        {"args": args, "expected": expected, "compare_kind": "eq"}
                    )
                    continue

            if (
                isinstance(test_expr, ast.Call)
                and isinstance(test_expr.func, ast.Name)
                and test_expr.func.id in ("is_same_list", "is_same_tree")
                and len(test_expr.args) == 2
                and not test_expr.keywords
            ):
                cmp_kind = (
                    "list_node"
                    if test_expr.func.id == "is_same_list"
                    else "tree_node"
                )
                a0, a1 = test_expr.args
                if _is_candidate_call(a0):
                    assert isinstance(a0, ast.Call)
                    args = _extract_candidate_args(a0, param_names)
                    expected = _ast_eval_literal(a1)
                    cases.append(
                        {"args": args, "expected": expected, "compare_kind": cmp_kind}
                    )
                    continue
                if _is_candidate_call(a1):
                    assert isinstance(a1, ast.Call)
                    args = _extract_candidate_args(a1, param_names)
                    expected = _ast_eval_literal(a0)
                    cases.append(
                        {"args": args, "expected": expected, "compare_kind": cmp_kind}
                    )
                    continue
        except _SkipAssertion:
            continue

    if total_asserts > 0 and not cases:
        raise ConfigValidationError(
            "Could not extract any valid test cases from dataset test assertions."
        )

    return cases


def is_in_place_none_return(
    return_type: str,
    cases: Sequence[Mapping[str, Any]],
) -> bool:
    """Return True if the problem is an in-place '-> None' function."""
    _ = cases
    return normalize_type_annotation(return_type) == "None"


def _infer_alphabet(strings: Sequence[str]) -> str:
    chars = set("".join(strings))
    if not chars:
        return "abcdefghijklmnopqrstuvwxyz"
    if chars <= set("01"):
        return "01"
    if chars <= set("0123456789"):
        return "0123456789"
    if chars <= set("()[]{}"):
        return "()[]{}"
    if chars <= set("abcdefghijklmnopqrstuvwxyz"):
        return "abcdefghijklmnopqrstuvwxyz"
    if chars <= set("ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
        return "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if chars <= set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"):
        return "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if chars <= set("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"):
        return "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return "".join(sorted(chars))[:64]


def _unwrap_node_values(val: Any) -> list[Any]:
    if isinstance(val, dict) and val.get("__type__") in ("list_node", "tree_node"):
        raw = val.get("values", [])
        return list(raw) if isinstance(raw, list) else []
    if val is None:
        return []
    if isinstance(val, list):
        return list(val)
    return []


def infer_schema_from_cases(
    param_names: Sequence[str],
    param_types: Sequence[str],
    cases: Sequence[Mapping[str, Any]],
    *,
    slug: str | None = None,
) -> dict[str, Any]:
    """Infer a JSON-serializable generation schema and correlations from static cases."""
    norm_types = validate_supported_param_types(param_types, slug=slug)
    n_params = len(norm_types)
    names = list(param_names) if len(param_names) == n_params else [f"arg{i}" for i in range(n_params)]

    specs: list[dict[str, Any]] = []
    for idx, (pname, ptype) in enumerate(zip(names, norm_types)):
        vals = [
            c["args"][idx]
            for c in cases
            if isinstance(c.get("args"), Sequence) and len(c["args"]) > idx
        ]
        spec: dict[str, Any] = {"name": pname, "type": ptype}

        if ptype == "int":
            ints = [v for v in vals if isinstance(v, int) and not isinstance(v, bool)]
            spec["min_val"] = min(ints) if ints else 0
            spec["max_val"] = max(ints) if ints else 100
        elif ptype == "float":
            nums = [
                float(v)
                for v in vals
                if isinstance(v, (int, float))
                and not isinstance(v, bool)
                and math.isfinite(float(v))
            ]
            spec["min_val"] = min(nums) if nums else -100.0
            spec["max_val"] = max(nums) if nums else 100.0
        elif ptype == "bool":
            pass
        elif ptype == "str":
            strs = [v for v in vals if isinstance(v, str)]
            spec["alphabet"] = _infer_alphabet(strs)
            spec["min_len"] = min((len(s) for s in strs), default=1)
            spec["max_len"] = max((len(s) for s in strs), default=20)
        elif ptype == "List[int]":
            lists = [v for v in vals if isinstance(v, list)]
            flat = [
                x
                for lst in lists
                for x in lst
                if isinstance(x, int) and not isinstance(x, bool)
            ]
            spec["min_elem"] = min(flat) if flat else 0
            spec["max_elem"] = max(flat) if flat else 1000
            spec["min_len"] = min((len(lst) for lst in lists), default=1)
            multi_elem_lists = [lst for lst in lists if len(lst) >= 2]
            spec["all_sorted"] = bool(multi_elem_lists) and all(
                lst == sorted(lst) for lst in multi_elem_lists
            )
        elif ptype == "List[float]":
            lists = [v for v in vals if isinstance(v, list)]
            flat = [
                float(x)
                for lst in lists
                for x in lst
                if isinstance(x, (int, float))
                and not isinstance(x, bool)
                and math.isfinite(float(x))
            ]
            spec["min_elem"] = min(flat) if flat else -100.0
            spec["max_elem"] = max(flat) if flat else 100.0
            spec["min_len"] = min((len(lst) for lst in lists), default=1)
        elif ptype == "List[str]":
            lists = [v for v in vals if isinstance(v, list)]
            flat_strs = [s for lst in lists for s in lst if isinstance(s, str)]
            spec["alphabet"] = _infer_alphabet(flat_strs)
            lens = [len(s) for s in flat_strs if len(s) > 0]
            spec["word_len"] = max(1, min(8, round(sum(lens) / len(lens)))) if lens else 5
            spec["min_len"] = min((len(lst) for lst in lists), default=1)
        elif ptype == "List[List[int]]":
            mats = [v for v in vals if isinstance(v, list)]
            non_empty_rows = [
                row for mat in mats for row in mat if isinstance(row, list) and len(row) > 0
            ]
            flat = [
                x
                for row in non_empty_rows
                for x in row
                if isinstance(x, int) and not isinstance(x, bool)
            ]
            spec["min_elem"] = min(flat) if flat else 0
            spec["max_elem"] = max(flat) if flat else 100
            row_lens = {len(row) for row in non_empty_rows}
            spec["inner_len"] = next(iter(row_lens)) if len(row_lens) == 1 else None
            spec["is_intervals"] = (
                spec["inner_len"] == 2
                and bool(non_empty_rows)
                and all(
                    isinstance(r[0], int)
                    and not isinstance(r[0], bool)
                    and isinstance(r[1], int)
                    and not isinstance(r[1], bool)
                    and r[0] <= r[1]
                    for r in non_empty_rows
                )
                and ("interval" in pname.lower() or "meeting" in pname.lower() or "range" in pname.lower())
            )
        elif ptype == "List[List[str]]":
            grids = [v for v in vals if isinstance(v, list)]
            flat_chars = [
                c
                for g in grids
                for row in g
                if isinstance(row, list)
                for c in row
                if isinstance(c, str) and len(c) > 0
            ]
            unique_chars = sorted(set(flat_chars))
            if not unique_chars:
                unique_chars = ["0", "1"]
            elif len(unique_chars) == 1:
                unique_chars = [unique_chars[0], "1" if unique_chars[0] != "1" else "0"]
            spec["chars"] = unique_chars[:16]
        elif ptype == "Optional[ListNode]":
            seqs = [_unwrap_node_values(v) for v in vals]
            flat = [
                x
                for s in seqs
                for x in s
                if isinstance(x, int) and not isinstance(x, bool)
            ]
            spec["min_elem"] = min(flat) if flat else 0
            spec["max_elem"] = max(flat) if flat else 100
        elif ptype == "Optional[TreeNode]":
            seqs = [_unwrap_node_values(v) for v in vals]
            flat = [
                x
                for s in seqs
                for x in s
                if isinstance(x, int) and not isinstance(x, bool)
            ]
            spec["min_elem"] = min(flat) if flat else -100
            spec["max_elem"] = max(flat) if flat else 100

        specs.append(spec)

    # Detect correlated (n, edges/queries) pairs
    for i_mat, mat_spec in enumerate(specs):
        if mat_spec["type"] != "List[List[int]]":
            continue
        inner_len = mat_spec.get("inner_len")
        if inner_len not in (2, 3):
            continue
        pname_l = mat_spec["name"].lower()
        looks_like_edges = any(
            tok in pname_l
            for tok in ("edge", "prereq", "road", "quer", "pair", "conn", "link", "flight", "trust")
        )
        for i_n, n_spec in enumerate(specs):
            if i_n == i_mat or n_spec["type"] != "int":
                continue
            n_name_l = n_spec["name"].lower()
            if not (looks_like_edges or n_name_l in ("n", "numcourses", "numnodes", "v", "vertices")):
                continue
            paired_cases = [
                (c["args"][i_n], c["args"][i_mat])
                for c in cases
                if isinstance(c.get("args"), Sequence)
                and len(c["args"]) > max(i_n, i_mat)
                and isinstance(c["args"][i_n], int)
                and not isinstance(c["args"][i_n], bool)
                and isinstance(c["args"][i_mat], list)
            ]
            if not paired_cases:
                continue
            valid_zero_idx = all(
                n_val > 0
                and all(
                    isinstance(row, list)
                    and len(row) >= 2
                    and isinstance(row[0], int)
                    and not isinstance(row[0], bool)
                    and isinstance(row[1], int)
                    and not isinstance(row[1], bool)
                    and 0 <= row[0] < n_val
                    and 0 <= row[1] < n_val
                    for row in mat_val
                )
                for n_val, mat_val in paired_cases
            )
            valid_one_idx = (
                not valid_zero_idx
                and all(
                    n_val > 0
                    and all(
                        isinstance(row, list)
                        and len(row) >= 2
                        and isinstance(row[0], int)
                        and not isinstance(row[0], bool)
                        and isinstance(row[1], int)
                        and not isinstance(row[1], bool)
                        and 1 <= row[0] <= n_val
                        and 1 <= row[1] <= n_val
                        for row in mat_val
                    )
                    for n_val, mat_val in paired_cases
                )
            )
            if valid_zero_idx or valid_one_idx:
                n_spec["scales_with_n"] = True
                mat_spec["correlated_vertex_param"] = i_n
                mat_spec["vertex_base"] = 0 if valid_zero_idx else 1
                mat_spec["is_dag"] = (
                    "prereq" in pname_l or "course" in n_name_l
                )
                break

    # Detect correlated (seq, k) pairs
    seq_indices = [
        i
        for i, s in enumerate(specs)
        if s["type"] in ("str", "List[int]", "List[float]", "List[str]", "Optional[ListNode]", "Optional[TreeNode]")
    ]
    if seq_indices:
        primary_seq_idx = seq_indices[0]
        for i_k, k_spec in enumerate(specs):
            if k_spec["type"] != "int" or k_spec.get("scales_with_n"):
                continue
            if k_spec["name"].lower() not in _K_CORRELATED_NAMES:
                continue
            paired_seq = []
            for c in cases:
                args = c.get("args")
                if not isinstance(args, Sequence) or len(args) <= max(primary_seq_idx, i_k):
                    continue
                k_val = args[i_k]
                seq_val = args[primary_seq_idx]
                if isinstance(k_val, bool) or not isinstance(k_val, int):
                    continue
                seq_type = specs[primary_seq_idx]["type"]
                if seq_type in ("Optional[ListNode]", "Optional[TreeNode]"):
                    seq_len = len(_unwrap_node_values(seq_val))
                elif isinstance(seq_val, (list, str)):
                    seq_len = len(seq_val)
                else:
                    continue
                paired_seq.append((seq_len, k_val))
            if paired_seq and all(0 <= kv <= max(1, sl) for sl, kv in paired_seq):
                k_spec["correlated_len_param"] = primary_seq_idx
                k_spec["len_min"] = 1 if all(kv >= 1 for _, kv in paired_seq) else 0

    # If there are no sequence/grid/tree/graph inputs, let primary int param scale with n
    has_sized_container = any(
        s["type"]
        in (
            "str",
            "List[int]",
            "List[float]",
            "List[str]",
            "List[List[int]]",
            "List[List[str]]",
            "Optional[ListNode]",
            "Optional[TreeNode]",
        )
        or s.get("scales_with_n")
        for s in specs
    )
    if not has_sized_container:
        for s in specs:
            if s["type"] == "int":
                s["scales_with_n"] = True
                break

    has_tree_or_grid = any(
        s["type"] in ("Optional[TreeNode]", "List[List[str]]", "List[List[int]]")
        for s in specs
    )
    has_linked_list = any(s["type"] == "Optional[ListNode]" for s in specs)
    if _looks_exponential_problem(slug, specs, cases):
        default_sizes = [2, 4, 6, 8]
    elif has_tree_or_grid:
        default_sizes = [16, 32, 64, 128]
    elif has_linked_list:
        default_sizes = [25, 50, 100, 200]
    elif not has_sized_container:
        default_sizes = [10, 20, 40, 80]
    else:
        default_sizes = [25, 65, 160, 400]

    return {
        "param_specs": specs,
        "min_n": 1,
        "default_sizes": default_sizes,
    }


_EXP_SLUG_KEYWORDS: Final[tuple[str, ...]] = (
    "subset",
    "permut",
    "powerset",
    "letter-case",
    "letter-combinations",
    "generate-parenthes",
    "combination-sum",
    "combinations",
    "n-queens",
    "palindrome-partition",
    "word-break-ii",
    "restore-ip",
    "partition-to-k",
)


def _float_literal(val: float) -> str:
    if math.isinf(val):
        return "float('inf')" if val > 0 else "float('-inf')"
    if math.isnan(val):
        return "float('nan')"
    return repr(val)


def _looks_exponential_problem(
    slug: str | None,
    specs: Sequence[Mapping[str, Any]],
    cases: Sequence[Mapping[str, Any]],
) -> bool:
    if slug:
        low_slug = slug.lower()
        if any(tok in low_slug for tok in _EXP_SLUG_KEYWORDS):
            return True
    sized_idxs = [
        idx
        for idx, sp in enumerate(specs)
        if sp["type"] in ("str", "List[int]", "List[float]", "List[str]")
    ]
    if not sized_idxs:
        return False
    primary_idx = sized_idxs[0]
    hits = 0
    for case in cases:
        args = case.get("args")
        expected = case.get("expected")
        if (
            isinstance(args, Sequence)
            and len(args) > primary_idx
            and isinstance(args[primary_idx], (list, str))
            and isinstance(expected, list)
        ):
            in_len = len(args[primary_idx])
            if 5 <= in_len <= 12 and len(expected) >= (1 << in_len):
                hits += 1
    return hits >= 1


def _format_expected_repr(raw_expected: Any, *, max_len: int = 160) -> str:
    if isinstance(raw_expected, dict) and raw_expected.get("__type__") == "list_node":
        raw_vals = raw_expected.get("values") or []
        inner = safe_repr(list(raw_vals), max_len=max(16, max_len - 12))
        text = f"ListNode({inner})"
        return text if len(text) <= max_len else text[: max_len - 3] + "..."
    if isinstance(raw_expected, dict) and raw_expected.get("__type__") == "tree_node":
        raw_vals = raw_expected.get("values") or []
        inner = safe_repr(list(raw_vals), max_len=max(16, max_len - 12))
        text = f"TreeNode({inner})"
        return text if len(text) <= max_len else text[: max_len - 3] + "..."
    return safe_repr(raw_expected, max_len=max_len)


def _gen_edge_pairs(
    n_verts: int,
    rng: random.Random,
    stratum: str,
    *,
    base: int,
    inner_len: int,
    is_dag: bool,
    min_w: int,
    max_w: int,
) -> list[list[int]]:
    if n_verts <= 1:
        return []
    if is_dag and base == 0 and inner_len == 2:
        return gen_dag_edges(n_verts, rng, stratum, edge_factor=2)

    if stratum == "degenerate":
        return []

    if stratum == "sorted":
        edges = [[i + base, i + 1 + base] for i in range(n_verts - 1)]
    elif stratum == "reverse_sorted":
        edges = [[i + 1 + base, i + base] for i in range(n_verts - 2, -1, -1)]
    elif stratum == "repeated":
        edges = [[base, i + base] for i in range(1, n_verts)]
    elif stratum == "adversarial":
        split = max(1, n_verts // 2)
        edges = []
        cap = min(n_verts * 4, split * (n_verts - split))
        for u in range(split):
            for v in range(split, n_verts):
                if len(edges) >= cap:
                    break
                edges.append([u + base, v + base])
            if len(edges) >= cap:
                break
    else:
        target = min(n_verts * 2, (n_verts * (n_verts - 1)) // 2)
        seen: set[tuple[int, int]] = set()
        edges = []
        attempts = 0
        max_attempts = max(target * 8, 32)
        while len(edges) < target and attempts < max_attempts:
            attempts += 1
            u = rng.randrange(n_verts)
            v = rng.randrange(n_verts)
            if u == v:
                continue
            if (u, v) in seen:
                continue
            seen.add((u, v))
            edges.append([u + base, v + base])

    if inner_len == 3:
        lo_w = min_w
        hi_w = max(lo_w, max_w)
        return [[e[0], e[1], rng.randint(lo_w, hi_w)] for e in edges]
    return edges


def _generate_param_value(
    spec: Mapping[str, Any],
    n: int,
    rng: random.Random,
    stratum: str,
    generated_so_far: list[Any],
) -> Any:
    ptype = spec["type"]

    if ptype == "int":
        if spec.get("scales_with_n"):
            return n
        if "correlated_len_param" in spec:
            target_idx = int(spec["correlated_len_param"])
            target_val = generated_so_far[target_idx]
            if isinstance(target_val, (list, str)):
                seq_len = len(target_val)
            else:
                seq_len = n
            lo = min(int(spec.get("len_min", 1)), max(0, seq_len))
            hi = max(lo, seq_len)
            if stratum == "degenerate":
                return lo
            if stratum == "adversarial":
                return hi
            return rng.randint(lo, hi)
        lo = int(spec.get("min_val", 0))
        hi = max(lo, int(spec.get("max_val", 100)))
        if stratum == "degenerate":
            return lo
        if stratum == "adversarial":
            return hi
        return rng.randint(lo, hi)

    if ptype == "float":
        lo = float(spec.get("min_val", -100.0))
        hi = max(lo, float(spec.get("max_val", 100.0)))
        if stratum == "degenerate":
            return round(lo, 4)
        if stratum == "adversarial":
            return round(hi, 4)
        return round(rng.uniform(lo, hi), 4)

    if ptype == "bool":
        if stratum == "degenerate":
            return False
        if stratum == "adversarial":
            return True
        return bool(rng.getrandbits(1))

    if ptype == "str":
        alpha = str(spec.get("alphabet") or "abcdefghijklmnopqrstuvwxyz")
        return gen_string(n, rng, stratum, alphabet=alpha)

    if ptype == "List[int]":
        lo = int(spec.get("min_elem", 0))
        hi = max(lo, int(spec.get("max_elem", 1000)))
        vals = gen_list(n, rng, stratum, low=lo, high=hi)
        if spec.get("all_sorted"):
            vals.sort()
        return vals

    if ptype == "List[float]":
        lo = float(spec.get("min_elem", -100.0))
        hi = max(lo, float(spec.get("max_elem", 100.0)))
        span = hi - lo
        scale = span / 1000.0 if span > 0 else 1.0
        ints = gen_list(n, rng, stratum, low=0, high=1000)
        return [round(lo + x * scale, 4) for x in ints]

    if ptype == "List[str]":
        alpha = str(spec.get("alphabet") or "abcdefghijklmnopqrstuvwxyz")
        wlen = int(spec.get("word_len", 5))
        return gen_string_list(n, rng, stratum, word_len=wlen, alphabet=alpha)

    if ptype == "List[List[int]]":
        if "correlated_vertex_param" in spec:
            v_idx = int(spec["correlated_vertex_param"])
            n_verts = int(generated_so_far[v_idx]) if v_idx < len(generated_so_far) else n
            return _gen_edge_pairs(
                n_verts,
                rng,
                stratum,
                base=int(spec.get("vertex_base", 0)),
                inner_len=int(spec.get("inner_len") or 2),
                is_dag=bool(spec.get("is_dag", False)),
                min_w=int(spec.get("min_elem", 1)),
                max_w=int(spec.get("max_elem", 100)),
            )
        lo = int(spec.get("min_elem", 0))
        hi = max(lo, int(spec.get("max_elem", 100)))
        if spec.get("is_intervals"):
            return gen_intervals(n, rng, stratum, low=lo, high=hi)
        return gen_matrix(n, rng, stratum, low=lo, high=hi)

    if ptype == "List[List[str]]":
        chars = tuple(spec.get("chars") or ("0", "1"))
        return gen_char_grid(n, rng, stratum, chars=chars)

    if ptype == "Optional[ListNode]":
        lo = int(spec.get("min_elem", 0))
        hi = max(lo, int(spec.get("max_elem", 100)))
        return gen_linked_list(n, rng, stratum, low=lo, high=hi)

    if ptype == "Optional[TreeNode]":
        lo = int(spec.get("min_elem", -100))
        hi = max(lo, int(spec.get("max_elem", 100)))
        return gen_binary_tree(n, rng, stratum, low=lo, high=hi)

    raise ConfigValidationError(f"Unsupported parameter type {ptype!r}")


@dataclass(frozen=True, slots=True)
class DatasetGenerator:
    """Closure-free, serializable stratified generator for Tier-2 dataset problems."""

    schema: dict[str, Any]
    default_stratum: str = "random"

    def __post_init__(self) -> None:
        validate_stratum(self.default_stratum)
        specs = self.schema.get("param_specs")
        if not isinstance(specs, list):
            raise ConfigValidationError(
                "DatasetGenerator schema must contain a 'param_specs' list"
            )
        for sp in specs:
            if not isinstance(sp, Mapping) or "type" not in sp:
                raise ConfigValidationError(
                    "Each entry in DatasetGenerator schema.param_specs must be a mapping with 'type'"
                )
            validate_supported_param_types([str(sp["type"])])

    def __call__(
        self,
        n: int,
        rng: random.Random,
        stratum: str | None = None,
    ) -> tuple[Any, ...]:
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError(f"n must be an integer >= 1, got {n!r}")
        eff_stratum = self.default_stratum if stratum is None else stratum
        validate_stratum(eff_stratum)

        specs = self.schema["param_specs"]
        values: list[Any] = []
        # Generate sequence / primary vertex-count params before correlated params if needed
        # Pass 1: allocate placeholders and generate non-correlated params first
        placeholders: list[Any] = [None] * len(specs)
        deferred: list[int] = []
        for idx, sp in enumerate(specs):
            if "correlated_vertex_param" in sp or "correlated_len_param" in sp:
                deferred.append(idx)
            else:
                placeholders[idx] = _generate_param_value(
                    sp, n, rng, eff_stratum, placeholders
                )
        for idx in deferred:
            placeholders[idx] = _generate_param_value(
                specs[idx], n, rng, eff_stratum, placeholders
            )
        values = placeholders
        return tuple(values)

    def to_standalone_source(self) -> tuple[tuple[str, ...], str]:
        """Render clean, closure-free standalone Python source for config.py."""
        specs = self.schema["param_specs"]
        gen_imports: set[str] = {"validate_stratum"}
        body: list[str] = [
            "def generate(n: int, rng: random.Random, stratum: str | None = None) -> tuple[Any, ...]:",
            "    if isinstance(n, bool) or not isinstance(n, int) or n < 1:",
            "        raise ValueError(f'n must be an integer >= 1, got {n!r}')",
            "    if stratum is None:",
            f"        stratum = {self.default_stratum!r}",
            "    validate_stratum(stratum)",
        ]

        non_deferred = [
            (idx, sp)
            for idx, sp in enumerate(specs)
            if "correlated_vertex_param" not in sp and "correlated_len_param" not in sp
        ]
        deferred = [
            (idx, sp)
            for idx, sp in enumerate(specs)
            if "correlated_vertex_param" in sp or "correlated_len_param" in sp
        ]

        def _emit_param(idx: int, sp: Mapping[str, Any]) -> None:
            var = f"arg_{idx}"
            ptype = sp["type"]
            if ptype == "int":
                if sp.get("scales_with_n"):
                    body.append(f"    {var} = n")
                elif "correlated_len_param" in sp:
                    t_idx = int(sp["correlated_len_param"])
                    lo_min = int(sp.get("len_min", 1))
                    body.append(f"    _seq_len_{idx} = len(arg_{t_idx}) if isinstance(arg_{t_idx}, (list, str)) else n")
                    body.append(f"    _lo_{idx} = min({lo_min}, max(0, _seq_len_{idx}))")
                    body.append(f"    _hi_{idx} = max(_lo_{idx}, _seq_len_{idx})")
                    body.append(f"    if stratum == 'degenerate':")
                    body.append(f"        {var} = _lo_{idx}")
                    body.append(f"    elif stratum == 'adversarial':")
                    body.append(f"        {var} = _hi_{idx}")
                    body.append(f"    else:")
                    body.append(f"        {var} = rng.randint(_lo_{idx}, _hi_{idx})")
                else:
                    lo = int(sp.get("min_val", 0))
                    hi = max(lo, int(sp.get("max_val", 100)))
                    body.append(f"    if stratum == 'degenerate':")
                    body.append(f"        {var} = {lo}")
                    body.append(f"    elif stratum == 'adversarial':")
                    body.append(f"        {var} = {hi}")
                    body.append(f"    else:")
                    body.append(f"        {var} = rng.randint({lo}, {hi})")
            elif ptype == "float":
                lo = float(sp.get("min_val", -100.0))
                hi = max(lo, float(sp.get("max_val", 100.0)))
                body.append(f"    if stratum == 'degenerate':")
                body.append(f"        {var} = round({_float_literal(lo)}, 4)")
                body.append(f"    elif stratum == 'adversarial':")
                body.append(f"        {var} = round({_float_literal(hi)}, 4)")
                body.append(f"    else:")
                body.append(f"        {var} = round(rng.uniform({_float_literal(lo)}, {_float_literal(hi)}), 4)")
            elif ptype == "bool":
                body.append(f"    if stratum == 'degenerate':")
                body.append(f"        {var} = False")
                body.append(f"    elif stratum == 'adversarial':")
                body.append(f"        {var} = True")
                body.append(f"    else:")
                body.append(f"        {var} = bool(rng.getrandbits(1))")
            elif ptype == "str":
                alpha = str(sp.get("alphabet") or "abcdefghijklmnopqrstuvwxyz")
                gen_imports.add("gen_string")
                body.append(f"    {var} = gen_string(n, rng, stratum, alphabet={alpha!r})")
            elif ptype == "List[int]":
                lo = int(sp.get("min_elem", 0))
                hi = max(lo, int(sp.get("max_elem", 1000)))
                gen_imports.add("gen_list")
                body.append(f"    {var} = gen_list(n, rng, stratum, low={lo}, high={hi})")
                if sp.get("all_sorted"):
                    body.append(f"    {var}.sort()")
            elif ptype == "List[float]":
                lo = float(sp.get("min_elem", -100.0))
                hi = max(lo, float(sp.get("max_elem", 100.0)))
                span = hi - lo
                scale = span / 1000.0 if span > 0 else 1.0
                gen_imports.add("gen_list")
                body.append(f"    {var} = [round({_float_literal(lo)} + x * {_float_literal(scale)}, 4) for x in gen_list(n, rng, stratum, low=0, high=1000)]")
            elif ptype == "List[str]":
                alpha = str(sp.get("alphabet") or "abcdefghijklmnopqrstuvwxyz")
                wlen = int(sp.get("word_len", 5))
                gen_imports.add("gen_string_list")
                body.append(f"    {var} = gen_string_list(n, rng, stratum, word_len={wlen}, alphabet={alpha!r})")
            elif ptype == "List[List[int]]":
                if "correlated_vertex_param" in sp:
                    v_idx = int(sp["correlated_vertex_param"])
                    base = int(sp.get("vertex_base", 0))
                    inner_len = int(sp.get("inner_len") or 2)
                    is_dag = bool(sp.get("is_dag", False))
                    min_w = int(sp.get("min_elem", 1))
                    max_w = max(min_w, int(sp.get("max_elem", 100)))
                    if is_dag and base == 0 and inner_len == 2:
                        gen_imports.add("gen_dag_edges")
                        body.append(f"    {var} = gen_dag_edges(arg_{v_idx}, rng, stratum, edge_factor=2)")
                    else:
                        body.append(f"    _nv_{idx} = int(arg_{v_idx})")
                        body.append(f"    if _nv_{idx} <= 1 or stratum == 'degenerate':")
                        body.append(f"        {var} = []")
                        body.append(f"    elif stratum == 'sorted':")
                        body.append(f"        {var} = [[i + {base}, i + 1 + {base}] for i in range(_nv_{idx} - 1)]")
                        body.append(f"    elif stratum == 'reverse_sorted':")
                        body.append(f"        {var} = [[i + 1 + {base}, i + {base}] for i in range(_nv_{idx} - 2, -1, -1)]")
                        body.append(f"    elif stratum == 'repeated':")
                        body.append(f"        {var} = [[{base}, i + {base}] for i in range(1, _nv_{idx})]")
                        body.append(f"    elif stratum == 'adversarial':")
                        body.append(f"        _sp_{idx} = max(1, _nv_{idx} // 2)")
                        body.append(f"        _cap_{idx} = min(_nv_{idx} * 4, _sp_{idx} * (_nv_{idx} - _sp_{idx}))")
                        body.append(f"        {var} = []")
                        body.append(f"        for _u in range(_sp_{idx}):")
                        body.append(f"            for _v in range(_sp_{idx}, _nv_{idx}):")
                        body.append(f"                if len({var}) >= _cap_{idx}:")
                        body.append(f"                    break")
                        body.append(f"                {var}.append([_u + {base}, _v + {base}])")
                        body.append(f"            if len({var}) >= _cap_{idx}:")
                        body.append(f"                break")
                        body.append(f"    else:")
                        body.append(f"        _tgt_{idx} = min(_nv_{idx} * 2, (_nv_{idx} * (_nv_{idx} - 1)) // 2)")
                        body.append(f"        _seen_{idx}: set[tuple[int, int]] = set()")
                        body.append(f"        {var} = []")
                        body.append(f"        for _ in range(max(_tgt_{idx} * 8, 32)):")
                        body.append(f"            if len({var}) >= _tgt_{idx}: break")
                        body.append(f"            u, v = rng.randrange(_nv_{idx}), rng.randrange(_nv_{idx})")
                        body.append(f"            if u != v and (u, v) not in _seen_{idx}:")
                        body.append(f"                _seen_{idx}.add((u, v))")
                        body.append(f"                {var}.append([u + {base}, v + {base}])")
                        if inner_len == 3:
                            body.append(f"    {var} = [[e[0], e[1], rng.randint({min_w}, {max_w})] for e in {var}]")
                elif sp.get("is_intervals"):
                    lo = int(sp.get("min_elem", 0))
                    hi = max(lo, int(sp.get("max_elem", 100)))
                    gen_imports.add("gen_intervals")
                    body.append(f"    {var} = gen_intervals(n, rng, stratum, low={lo}, high={hi})")
                else:
                    lo = int(sp.get("min_elem", 0))
                    hi = max(lo, int(sp.get("max_elem", 100)))
                    gen_imports.add("gen_matrix")
                    body.append(f"    {var} = gen_matrix(n, rng, stratum, low={lo}, high={hi})")
            elif ptype == "List[List[str]]":
                chars = tuple(sp.get("chars") or ("0", "1"))
                gen_imports.add("gen_char_grid")
                body.append(f"    {var} = gen_char_grid(n, rng, stratum, chars={chars!r})")
            elif ptype == "Optional[ListNode]":
                lo = int(sp.get("min_elem", 0))
                hi = max(lo, int(sp.get("max_elem", 100)))
                gen_imports.add("gen_linked_list")
                body.append(f"    {var} = gen_linked_list(n, rng, stratum, low={lo}, high={hi})")
            elif ptype == "Optional[TreeNode]":
                lo = int(sp.get("min_elem", -100))
                hi = max(lo, int(sp.get("max_elem", 100)))
                gen_imports.add("gen_binary_tree")
                body.append(f"    {var} = gen_binary_tree(n, rng, stratum, low={lo}, high={hi})")

        for idx, sp in non_deferred:
            _emit_param(idx, sp)
        for idx, sp in deferred:
            _emit_param(idx, sp)

        ret_items = ", ".join(f"arg_{i}" for i in range(len(specs)))
        if len(specs) == 1:
            body.append(f"    return ({ret_items},)")
        else:
            body.append(f"    return ({ret_items})")

        sorted_gen_imports = ", ".join(sorted(gen_imports))
        imports: tuple[str, ...] = (f"from leetbench.generators import {sorted_gen_imports}",)
        return imports, "\n".join(body)


def materialize_value(val: Any, ptype: str | None = None) -> Any:
    """Reconstruct runtime structures (ListNode/TreeNode) and clone mutable test values."""
    if isinstance(val, dict) and val.get("__type__") == "list_node":
        raw_vals = val.get("values") or []
        return list_to_linked_list(list(raw_vals))
    if isinstance(val, dict) and val.get("__type__") == "tree_node":
        raw_vals = val.get("values") or []
        return list_to_tree(list(raw_vals))
    if ptype == "Optional[ListNode]" and isinstance(val, list):
        return list_to_linked_list(list(val))
    if ptype == "Optional[TreeNode]" and isinstance(val, list):
        return list_to_tree(list(val))
    return clone_value(val)


def materialize_case_args(
    raw_args: Sequence[Any],
    param_types: Sequence[str],
) -> tuple[Any, ...]:
    """Convert raw parsed dataset case args into fresh runtime argument tuples."""
    out: list[Any] = []
    for idx, arg in enumerate(raw_args):
        ptype = (
            normalize_type_annotation(param_types[idx])
            if idx < len(param_types)
            else None
        )
        out.append(materialize_value(arg, ptype))
    return tuple(out)


def _compare_case_output(
    actual: Any,
    raw_expected: Any,
    *,
    compare_kind: str,
    return_type: str,
    unordered: bool,
    input_type: str | None = None,
    slug: str | None = None,
) -> tuple[bool, str | None]:
    norm_ret = normalize_type_annotation(return_type)
    ret_compact = norm_ret.lower().replace(" ", "")
    allow_inner_unordered = ret_compact.startswith("list[list[") and not _is_ordered_inner_list(
        norm_ret, input_type=input_type, slug=slug
    )

    if compare_kind == "list_node" or norm_ret == "Optional[ListNode]":
        if actual is not None and not isinstance(actual, ListNode):
            return False, f"Expected ListNode or None, got {type(actual).__name__}"
        try:
            actual_list = linked_list_to_list(actual)
        except ValueError as exc:
            return False, f"Invalid output linked list: {exc}"
        expected_vals = _unwrap_node_values(raw_expected)
        if values_equal(actual_list, expected_vals):
            return True, None
        return False, "Linked list values do not match expected output"

    if compare_kind == "tree_node" or norm_ret == "Optional[TreeNode]":
        if actual is not None and not isinstance(actual, TreeNode):
            return False, f"Expected TreeNode or None, got {type(actual).__name__}"
        try:
            actual_list = tree_to_list(actual)
        except ValueError as exc:
            return False, f"Invalid output binary tree: {exc}"
        expected_vals = _unwrap_node_values(raw_expected)
        if values_equal(actual_list, expected_vals):
            return True, None
        return False, "Binary tree values do not match expected output"

    expected = materialize_value(raw_expected, norm_ret)
    if unordered and isinstance(actual, list) and isinstance(expected, list):
        if compare_unordered_elements((), actual, expected) or (
            allow_inner_unordered and compare_unordered_lists_of_lists((), actual, expected)
        ):
            return True, None
        return False, "Output does not match expected output (even unordered)"

    if values_equal(actual, expected):
        return True, None

    if (
        not unordered
        and isinstance(actual, list)
        and isinstance(expected, list)
        and (
            compare_unordered_elements((), actual, expected)
            or (
                allow_inner_unordered
                and compare_unordered_lists_of_lists((), actual, expected)
            )
        )
    ):
        return (
            False,
            "Output elements match as an unordered multiset but differ in ordering; "
            "re-run with '--unordered' if any order is accepted.",
        )

    return False, "Output does not match expected dataset assertion"


def validate_dataset_cases(
    solution_fn: Callable[..., Any],
    cases: Sequence[Mapping[str, Any]],
    *,
    param_types: Sequence[str],
    return_type: str,
    unordered: bool = False,
    input_type: str | None = None,
    slug: str | None = None,
) -> tuple[bool | None, int, dict[str, Any] | None]:
    """Validate a solution callable against static dataset test cases.

    Returns (validation_passed, cases_validated, detail):
    - For `-> None` in-place problems, returns (None, 0, {"note": ...}) without
      falsely marking validation as passed.
    - On success, returns (True, len(cases), None).
    - On mismatch, returns (False, checked_so_far, {"case_index": ..., ...}).
    """
    if is_in_place_none_return(return_type, cases):
        return (
            None,
            0,
            {
                "note": (
                    "Validation skipped for in-place '-> None' dataset problem: "
                    "static dataset assertions only check None return and do not verify mutated inputs."
                )
            },
        )

    if not cases:
        return (
            None,
            0,
            {"note": "No static dataset assertions available to validate."},
        )

    for idx, case in enumerate(cases):
        raw_args = case.get("args", ())
        call_args = materialize_case_args(raw_args, param_types)
        orig_repr = safe_repr(clone_value(call_args), max_len=160)
        actual = solution_fn(*call_args)
        ok, reason = _compare_case_output(
            actual,
            case.get("expected"),
            compare_kind=str(case.get("compare_kind") or "eq"),
            return_type=return_type,
            unordered=unordered,
            input_type=input_type,
            slug=slug,
        )
        if not ok:
            return (
                False,
                idx,
                {
                    "case_index": idx,
                    "inputs_repr": orig_repr,
                    "expected_repr": _format_expected_repr(
                        case.get("expected"), max_len=160
                    ),
                    "actual_repr": safe_repr(actual, max_len=160),
                    "reason": reason or "Dataset assertion failed",
                },
            )

    return True, len(cases), None


def load_or_infer_schema(
    slug: str,
    *,
    param_names: Sequence[str],
    param_types: Sequence[str],
    test_code: str,
    cached_schema_json: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]] | None]:
    """Return (schema_dict, parsed_cases_or_None) using cached schema JSON when available."""
    validate_supported_param_types(param_types, slug=slug)
    if cached_schema_json:
        try:
            loaded = json.loads(cached_schema_json)
            if isinstance(loaded, dict) and isinstance(loaded.get("param_specs"), list):
                return loaded, None
        except (ValueError, TypeError):
            pass

    cases = parse_test_cases(test_code, param_names)
    schema = infer_schema_from_cases(param_names, param_types, cases, slug=slug)
    return schema, cases


def load_dataset_runtime(
    slug: str,
    *,
    split: str | None = None,
    param_names: Sequence[str] = (),
    param_types: Sequence[str] = (),
    fetch_dataset: bool = True,
    offline: bool = False,
    include_cases: bool = True,
    progress: Callable[[str], None] | None = None,
) -> tuple[DatasetGenerator, dict[str, Any], tuple[dict[str, Any], ...] | None]:
    """Load cached dataset row, infer/cache schema, and optionally parse static cases."""
    from leetbench.datasets.cache import get_cached_problem, save_inferred_schema

    validate_supported_param_types(param_types, slug=slug)
    row = get_cached_problem(
        slug,
        split=split,
        fetch_dataset=fetch_dataset,
        offline=offline,
        progress=progress,
    )
    cached_json = row.get("inferred_schema_json")
    schema: dict[str, Any] | None = None
    if isinstance(cached_json, str) and cached_json.strip():
        try:
            loaded = json.loads(cached_json)
            if isinstance(loaded, dict) and isinstance(loaded.get("param_specs"), list):
                schema = loaded
        except (ValueError, TypeError):
            schema = None

    cases: list[dict[str, Any]] | None = None
    if include_cases or schema is None:
        cases = parse_test_cases(str(row["test_code"]), param_names)
    if schema is None:
        assert cases is not None
        schema = infer_schema_from_cases(param_names, param_types, cases, slug=slug)
        save_inferred_schema(slug, json.dumps(schema, separators=(",", ":")))

    generator = DatasetGenerator(schema=schema)
    return generator, schema, (tuple(cases) if include_cases and cases is not None else None)
