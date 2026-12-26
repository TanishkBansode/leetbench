from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Final

from leetbench.config_api import BenchmarkConfig, Stratum
from leetbench.generators import (
    DEFAULT_STRATA,
    gen_binary_tree,
    gen_bst,
    gen_char_grid,
    gen_dag_edges,
    gen_graph,
    gen_intervals,
    gen_linked_list,
    gen_list,
    gen_matrix,
    gen_parens_string,
    gen_string,
    gen_string_list,
    gen_unique_sorted_list,
)
from leetbench.models import ConfigValidationError
from leetbench.problems.spec import _select_unordered_comparator
from leetbench.structures import ListNode

_ALNUM: Final[str] = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


class TemplateNotFoundError(ConfigValidationError):
    """Raised when a requested Tier-3 template name does not exist."""


@dataclass(frozen=True, slots=True)
class TemplateMeta:
    """Metadata describing a reusable Tier-3 input template."""

    name: str
    description: str
    method: str = "solve"
    param_names: tuple[str, ...] = ("nums",)
    param_types: tuple[str, ...] = ("List[int]",)
    return_type: str = "int"
    prelude: tuple[str, ...] = ()
    default_sizes: tuple[int, ...] = (25, 65, 160, 400)
    strata: tuple[str, ...] = DEFAULT_STRATA
    input_type: str = "integer_list"


# ---------------------------------------------------------------------------
# Top-level importable 2-arg (n, rng) generators for closure-free serialization
# ---------------------------------------------------------------------------


def _gen_array_target_random(n: int, rng: random.Random) -> tuple[list[int], int]:
    nums = gen_list(n, rng, "random", low=-10_000, high=10_000)
    target = nums[rng.randrange(n)] + nums[rng.randrange(n)] if n >= 1 else 0
    return (nums, target)


def _gen_array_target_sorted(n: int, rng: random.Random) -> tuple[list[int], int]:
    nums = gen_list(n, rng, "sorted", low=-10_000, high=10_000)
    target = nums[0] + nums[-1] if n >= 1 else 0
    return (nums, target)


def _gen_array_target_reverse_sorted(n: int, rng: random.Random) -> tuple[list[int], int]:
    nums = gen_list(n, rng, "reverse_sorted", low=-10_000, high=10_000)
    target = nums[0] + nums[-1] if n >= 1 else 0
    return (nums, target)


def _gen_array_target_repeated(n: int, rng: random.Random) -> tuple[list[int], int]:
    nums = gen_list(n, rng, "repeated", low=-100, high=100)
    target = nums[0] * 2 if n >= 1 else 0
    return (nums, target)


def _gen_array_target_degenerate(n: int, rng: random.Random) -> tuple[list[int], int]:
    nums = gen_list(n, rng, "degenerate", low=0, high=100)
    return (nums, 0)


def _gen_array_target_adversarial(n: int, rng: random.Random) -> tuple[list[int], int]:
    nums = gen_list(n, rng, "adversarial", low=-10_000, high=10_000)
    target = nums[n // 2] + nums[-1] if n >= 1 else 0
    return (nums, target)


def _gen_array_k_random(n: int, rng: random.Random) -> tuple[list[int], int]:
    nums = gen_list(n, rng, "random", low=-10_000, high=10_000)
    return (nums, rng.randint(1, max(1, n)))


def _gen_array_k_sorted(n: int, rng: random.Random) -> tuple[list[int], int]:
    nums = gen_list(n, rng, "sorted", low=-10_000, high=10_000)
    return (nums, max(1, n // 2))


def _gen_array_k_reverse_sorted(n: int, rng: random.Random) -> tuple[list[int], int]:
    nums = gen_list(n, rng, "reverse_sorted", low=-10_000, high=10_000)
    return (nums, max(1, n // 2))


def _gen_array_k_repeated(n: int, rng: random.Random) -> tuple[list[int], int]:
    nums = gen_list(n, rng, "repeated", low=-100, high=100)
    return (nums, max(1, min(n, 3)))


def _gen_array_k_degenerate(n: int, rng: random.Random) -> tuple[list[int], int]:
    nums = gen_list(n, rng, "degenerate", low=0, high=100)
    return (nums, 1)


def _gen_array_k_adversarial(n: int, rng: random.Random) -> tuple[list[int], int]:
    nums = gen_list(n, rng, "adversarial", low=-10_000, high=10_000)
    return (nums, max(1, n))


def _gen_sorted_array_random(n: int, rng: random.Random) -> list[int]:
    return gen_unique_sorted_list(n, rng, "random", low=-max(10_000, n * 4), high=max(10_000, n * 4))


def _gen_sorted_array_sorted(n: int, rng: random.Random) -> list[int]:
    return gen_unique_sorted_list(n, rng, "sorted", low=-max(10_000, n * 4), high=max(10_000, n * 4))


def _gen_sorted_array_reverse_sorted(n: int, rng: random.Random) -> list[int]:
    return gen_unique_sorted_list(n, rng, "reverse_sorted", low=-max(10_000, n * 4), high=max(10_000, n * 4))


def _gen_sorted_array_repeated(n: int, rng: random.Random) -> list[int]:
    return sorted(gen_list(n, rng, "repeated", low=-100, high=100))


def _gen_sorted_array_degenerate(n: int, rng: random.Random) -> list[int]:
    return [0] * n


def _gen_sorted_array_adversarial(n: int, rng: random.Random) -> list[int]:
    return gen_unique_sorted_list(n, rng, "adversarial", low=-max(10_000, n * 4), high=max(10_000, n * 4))


def _gen_string_exp_degenerate(n: int, rng: random.Random) -> str:
    return "0" * n


def _gen_string_exp_adversarial(n: int, rng: random.Random) -> str:
    return "".join("a" if i % 2 == 0 else "B" for i in range(n))


def _gen_linked_list_cycle_random(n: int, rng: random.Random) -> ListNode | None:
    return gen_linked_list(n, rng, "random", cycle=bool(rng.getrandbits(1)))


def _gen_graph_dag_random(n: int, rng: random.Random) -> tuple[int, list[list[int]]]:
    return (n, gen_dag_edges(n, rng, "random"))


def _gen_graph_dag_sorted(n: int, rng: random.Random) -> tuple[int, list[list[int]]]:
    return (n, gen_dag_edges(n, rng, "sorted"))


def _gen_graph_dag_reverse_sorted(n: int, rng: random.Random) -> tuple[int, list[list[int]]]:
    return (n, gen_dag_edges(n, rng, "reverse_sorted"))


def _gen_graph_dag_repeated(n: int, rng: random.Random) -> tuple[int, list[list[int]]]:
    return (n, gen_dag_edges(n, rng, "repeated"))


def _gen_graph_dag_degenerate(n: int, rng: random.Random) -> tuple[int, list[list[int]]]:
    return (n, gen_dag_edges(n, rng, "degenerate"))


def _gen_graph_dag_adversarial(n: int, rng: random.Random) -> tuple[int, list[list[int]]]:
    return (n, gen_dag_edges(n, rng, "adversarial"))


# ---------------------------------------------------------------------------
# Template Registry (17 built-in templates)
# ---------------------------------------------------------------------------


_TEMPLATE_METAS: Final[tuple[TemplateMeta, ...]] = (
    TemplateMeta(
        name="array",
        description="Single integer array (nums: List[int])",
        method="solve",
        param_names=("nums",),
        param_types=("List[int]",),
        return_type="int",
        default_sizes=(25, 65, 160, 400),
        input_type="integer_list",
    ),
    TemplateMeta(
        name="array-target",
        description="Integer array plus scalar target (nums: List[int], target: int)",
        method="solve",
        param_names=("nums", "target"),
        param_types=("List[int]", "int"),
        return_type="List[int]",
        default_sizes=(25, 65, 160, 400),
        input_type="integer_list_and_target",
    ),
    TemplateMeta(
        name="array-k",
        description="Integer array plus bounded parameter k in 1..N (nums: List[int], k: int)",
        method="solve",
        param_names=("nums", "k"),
        param_types=("List[int]", "int"),
        return_type="int",
        default_sizes=(25, 65, 160, 400),
        input_type="integer_list_and_k",
    ),
    TemplateMeta(
        name="sorted-array",
        description="Sorted integer array (nums: List[int])",
        method="solve",
        param_names=("nums",),
        param_types=("List[int]",),
        return_type="int",
        default_sizes=(25, 65, 160, 400),
        input_type="sorted_integer_list",
    ),
    TemplateMeta(
        name="string",
        description="Lowercase string of length N (s: str)",
        method="solve",
        param_names=("s",),
        param_types=("str",),
        return_type="int",
        default_sizes=(25, 65, 160, 400),
        input_type="lowercase_string",
    ),
    TemplateMeta(
        name="string-exp",
        description="Small-N alphanumeric string for exponential/backtracking problems (s: str)",
        method="solve",
        param_names=("s",),
        param_types=("str",),
        return_type="List[str]",
        default_sizes=(2, 4, 8, 12),
        input_type="alphanumeric_string",
    ),
    TemplateMeta(
        name="string-list",
        description="List of N strings (words: List[str])",
        method="solve",
        param_names=("words",),
        param_types=("List[str]",),
        return_type="List[str]",
        default_sizes=(25, 65, 160, 400),
        input_type="string_list",
    ),
    TemplateMeta(
        name="parens",
        description="Bracket/parentheses string over '()[]{}' (s: str)",
        method="solve",
        param_names=("s",),
        param_types=("str",),
        return_type="bool",
        default_sizes=(25, 65, 160, 400),
        input_type="parens_string",
    ),
    TemplateMeta(
        name="intervals",
        description="List of [start, end] integer intervals (intervals: List[List[int]])",
        method="solve",
        param_names=("intervals",),
        param_types=("List[List[int]]",),
        return_type="List[List[int]]",
        default_sizes=(25, 65, 160, 400),
        input_type="interval_list",
    ),
    TemplateMeta(
        name="matrix",
        description="2D integer matrix scaled to ~N cells (matrix: List[List[int]])",
        method="solve",
        param_names=("matrix",),
        param_types=("List[List[int]]",),
        return_type="int",
        default_sizes=(16, 36, 64, 144),
        input_type="integer_matrix",
    ),
    TemplateMeta(
        name="char-grid",
        description="2D character grid over {'0','1'} scaled to ~N cells (grid: List[List[str]])",
        method="solve",
        param_names=("grid",),
        param_types=("List[List[str]]",),
        return_type="int",
        default_sizes=(16, 36, 64, 144),
        input_type="char_grid",
    ),
    TemplateMeta(
        name="linked-list",
        description="Singly-linked list of N nodes (head: Optional[ListNode])",
        method="solve",
        param_names=("head",),
        param_types=("Optional[ListNode]",),
        return_type="Optional[ListNode]",
        prelude=("ListNode",),
        default_sizes=(25, 50, 100, 200),
        input_type="linked_list",
    ),
    TemplateMeta(
        name="linked-list-cycle",
        description="Singly-linked list with cyclic/acyclic strata (head: Optional[ListNode])",
        method="solve",
        param_names=("head",),
        param_types=("Optional[ListNode]",),
        return_type="bool",
        prelude=("ListNode",),
        default_sizes=(25, 50, 100, 200),
        input_type="linked_list_cycle",
    ),
    TemplateMeta(
        name="tree",
        description="Binary tree of N nodes (root: Optional[TreeNode])",
        method="solve",
        param_names=("root",),
        param_types=("Optional[TreeNode]",),
        return_type="int",
        prelude=("TreeNode",),
        default_sizes=(16, 32, 64, 128),
        input_type="binary_tree",
    ),
    TemplateMeta(
        name="bst",
        description="Binary search tree of N nodes (root: Optional[TreeNode])",
        method="solve",
        param_names=("root",),
        param_types=("Optional[TreeNode]",),
        return_type="bool",
        prelude=("TreeNode",),
        default_sizes=(16, 32, 64, 128),
        input_type="binary_search_tree",
    ),
    TemplateMeta(
        name="graph-dag",
        description="Directed acyclic graph as (n: int, edges: List[List[int]])",
        method="solve",
        param_names=("n", "edges"),
        param_types=("int", "List[List[int]]"),
        return_type="List[int]",
        default_sizes=(16, 32, 64, 128),
        input_type="dag_edges",
    ),
    TemplateMeta(
        name="graph-adj",
        description="Undirected graph adjacency list of N vertices (adj: List[List[int]])",
        method="solve",
        param_names=("adj",),
        param_types=("List[List[int]]",),
        return_type="int",
        default_sizes=(16, 32, 64, 128),
        input_type="graph_adjacency_list",
    ),
)

_TEMPLATE_BY_NAME: Final[dict[str, TemplateMeta]] = {
    meta.name: meta for meta in _TEMPLATE_METAS
}

_TEMPLATE_STRATA: Final[dict[str, tuple[Stratum, ...]]] = {
    "array": (
        Stratum("random", "list.random"),
        Stratum("sorted", "list.sorted"),
        Stratum("reverse_sorted", "list.reverse_sorted"),
        Stratum("repeated", "list.repeated"),
        Stratum("degenerate", "list.degenerate"),
        Stratum("adversarial", "list.adversarial"),
    ),
    "array-target": (
        Stratum("random", _gen_array_target_random),
        Stratum("sorted", _gen_array_target_sorted),
        Stratum("reverse_sorted", _gen_array_target_reverse_sorted),
        Stratum("repeated", _gen_array_target_repeated),
        Stratum("degenerate", _gen_array_target_degenerate),
        Stratum("adversarial", _gen_array_target_adversarial),
    ),
    "array-k": (
        Stratum("random", _gen_array_k_random),
        Stratum("sorted", _gen_array_k_sorted),
        Stratum("reverse_sorted", _gen_array_k_reverse_sorted),
        Stratum("repeated", _gen_array_k_repeated),
        Stratum("degenerate", _gen_array_k_degenerate),
        Stratum("adversarial", _gen_array_k_adversarial),
    ),
    "sorted-array": (
        Stratum("random", _gen_sorted_array_random),
        Stratum("sorted", _gen_sorted_array_sorted),
        Stratum("reverse_sorted", _gen_sorted_array_reverse_sorted),
        Stratum("repeated", _gen_sorted_array_repeated),
        Stratum("degenerate", _gen_sorted_array_degenerate),
        Stratum("adversarial", _gen_sorted_array_adversarial),
    ),
    "string": (
        Stratum("random", "string.lowercase"),
        Stratum("sorted", gen_string, kwargs={"stratum": "sorted"}),
        Stratum("reverse_sorted", gen_string, kwargs={"stratum": "reverse_sorted"}),
        Stratum("repeated", gen_string, kwargs={"stratum": "repeated"}),
        Stratum("degenerate", gen_string, kwargs={"stratum": "degenerate"}),
        Stratum("adversarial", gen_string, kwargs={"stratum": "adversarial"}),
    ),
    "string-exp": (
        Stratum(
            "random",
            gen_string,
            kwargs={"stratum": "random", "alphabet": _ALNUM},
        ),
        Stratum(
            "sorted",
            gen_string,
            kwargs={"stratum": "sorted", "alphabet": _ALNUM},
        ),
        Stratum(
            "reverse_sorted",
            gen_string,
            kwargs={"stratum": "reverse_sorted", "alphabet": _ALNUM},
        ),
        Stratum(
            "repeated",
            gen_string,
            kwargs={"stratum": "repeated", "alphabet": _ALNUM},
        ),
        Stratum("degenerate", _gen_string_exp_degenerate),
        Stratum("adversarial", _gen_string_exp_adversarial),
    ),
    "string-list": (
        Stratum("random", gen_string_list, kwargs={"stratum": "random"}),
        Stratum("sorted", gen_string_list, kwargs={"stratum": "sorted"}),
        Stratum(
            "reverse_sorted",
            gen_string_list,
            kwargs={"stratum": "reverse_sorted"},
        ),
        Stratum("repeated", gen_string_list, kwargs={"stratum": "repeated"}),
        Stratum("degenerate", gen_string_list, kwargs={"stratum": "degenerate"}),
        Stratum("adversarial", gen_string_list, kwargs={"stratum": "adversarial"}),
    ),
    "parens": (
        Stratum("random", "string.parens"),
        Stratum("sorted", gen_parens_string, kwargs={"stratum": "sorted"}),
        Stratum(
            "reverse_sorted",
            gen_parens_string,
            kwargs={"stratum": "reverse_sorted"},
        ),
        Stratum("repeated", gen_parens_string, kwargs={"stratum": "repeated"}),
        Stratum("degenerate", gen_parens_string, kwargs={"stratum": "degenerate"}),
        Stratum("adversarial", gen_parens_string, kwargs={"stratum": "adversarial"}),
    ),
    "intervals": (
        Stratum("random", "intervals.random"),
        Stratum("sorted", gen_intervals, kwargs={"stratum": "sorted"}),
        Stratum(
            "reverse_sorted",
            gen_intervals,
            kwargs={"stratum": "reverse_sorted"},
        ),
        Stratum("repeated", gen_intervals, kwargs={"stratum": "repeated"}),
        Stratum("degenerate", gen_intervals, kwargs={"stratum": "degenerate"}),
        Stratum("adversarial", gen_intervals, kwargs={"stratum": "adversarial"}),
    ),
    "matrix": (
        Stratum("random", "matrix.random"),
        Stratum("sorted", gen_matrix, kwargs={"stratum": "sorted"}),
        Stratum("reverse_sorted", gen_matrix, kwargs={"stratum": "reverse_sorted"}),
        Stratum("repeated", gen_matrix, kwargs={"stratum": "repeated"}),
        Stratum("degenerate", gen_matrix, kwargs={"stratum": "degenerate"}),
        Stratum("adversarial", gen_matrix, kwargs={"stratum": "adversarial"}),
    ),
    "char-grid": (
        Stratum("random", "char_grid.random"),
        Stratum("sorted", gen_char_grid, kwargs={"stratum": "sorted"}),
        Stratum(
            "reverse_sorted",
            gen_char_grid,
            kwargs={"stratum": "reverse_sorted"},
        ),
        Stratum("repeated", gen_char_grid, kwargs={"stratum": "repeated"}),
        Stratum("degenerate", gen_char_grid, kwargs={"stratum": "degenerate"}),
        Stratum("adversarial", gen_char_grid, kwargs={"stratum": "adversarial"}),
    ),
    "linked-list": (
        Stratum("random", "linked_list.random"),
        Stratum("sorted", gen_linked_list, kwargs={"stratum": "sorted"}),
        Stratum(
            "reverse_sorted",
            gen_linked_list,
            kwargs={"stratum": "reverse_sorted"},
        ),
        Stratum("repeated", gen_linked_list, kwargs={"stratum": "repeated"}),
        Stratum("degenerate", gen_linked_list, kwargs={"stratum": "degenerate"}),
        Stratum("adversarial", gen_linked_list, kwargs={"stratum": "adversarial"}),
    ),
    "linked-list-cycle": (
        Stratum("random", _gen_linked_list_cycle_random),
        Stratum(
            "sorted",
            gen_linked_list,
            kwargs={"stratum": "sorted", "cycle": False},
        ),
        Stratum(
            "reverse_sorted",
            gen_linked_list,
            kwargs={"stratum": "reverse_sorted", "cycle": True},
        ),
        Stratum(
            "repeated",
            gen_linked_list,
            kwargs={"stratum": "repeated", "cycle": True},
        ),
        Stratum(
            "degenerate",
            gen_linked_list,
            kwargs={"stratum": "degenerate", "cycle": False},
        ),
        Stratum(
            "adversarial",
            gen_linked_list,
            kwargs={"stratum": "adversarial", "cycle": True},
        ),
    ),
    "tree": (
        Stratum("random", "binary_tree.random"),
        Stratum("sorted", "binary_tree.skewed"),
        Stratum("reverse_sorted", gen_binary_tree, kwargs={"stratum": "reverse_sorted"}),
        Stratum("repeated", gen_binary_tree, kwargs={"stratum": "repeated"}),
        Stratum("degenerate", gen_binary_tree, kwargs={"stratum": "degenerate"}),
        Stratum("adversarial", gen_binary_tree, kwargs={"stratum": "adversarial"}),
    ),
    "bst": (
        Stratum("random", "bst.random"),
        Stratum("sorted", "bst.skewed"),
        Stratum("reverse_sorted", gen_bst, kwargs={"stratum": "reverse_sorted"}),
        Stratum("repeated", gen_bst, kwargs={"stratum": "repeated"}),
        Stratum("degenerate", gen_bst, kwargs={"stratum": "degenerate"}),
        Stratum("adversarial", gen_bst, kwargs={"stratum": "adversarial"}),
    ),
    "graph-dag": (
        Stratum("random", _gen_graph_dag_random),
        Stratum("sorted", _gen_graph_dag_sorted),
        Stratum("reverse_sorted", _gen_graph_dag_reverse_sorted),
        Stratum("repeated", _gen_graph_dag_repeated),
        Stratum("degenerate", _gen_graph_dag_degenerate),
        Stratum("adversarial", _gen_graph_dag_adversarial),
    ),
    "graph-adj": (
        Stratum("random", "graph.random"),
        Stratum("sorted", gen_graph, kwargs={"stratum": "sorted"}),
        Stratum("reverse_sorted", gen_graph, kwargs={"stratum": "reverse_sorted"}),
        Stratum("repeated", gen_graph, kwargs={"stratum": "repeated"}),
        Stratum("degenerate", gen_graph, kwargs={"stratum": "degenerate"}),
        Stratum("adversarial", gen_graph, kwargs={"stratum": "adversarial"}),
    ),
}


def list_templates() -> list[TemplateMeta]:
    """Return metadata for all built-in Tier-3 templates."""
    return list(_TEMPLATE_METAS)


def get_template_meta(name: str) -> TemplateMeta:
    """Resolve a Tier-3 template name to its TemplateMeta or raise TemplateNotFoundError."""
    if not isinstance(name, str) or not name.strip():
        raise TemplateNotFoundError(f"Invalid template name: {name!r}")
    key = name.strip().lower()
    meta = _TEMPLATE_BY_NAME.get(key)
    if meta is None:
        available = ", ".join(m.name for m in _TEMPLATE_METAS)
        raise TemplateNotFoundError(
            f"Unknown template {name!r}. Available templates: {available}"
        )
    return meta


def get_template(name: str, *, unordered: bool = False) -> BenchmarkConfig:
    """Return a BenchmarkConfig for a Tier-3 template."""
    meta = get_template_meta(name)
    strata = _TEMPLATE_STRATA[meta.name]
    cmp_fn = (
        _select_unordered_comparator(meta.return_type, input_type=meta.input_type)
        if unordered
        else None
    )
    return BenchmarkConfig(
        sizes=meta.default_sizes,
        strata=strata,
        input_type=meta.input_type,
        problem_slug=None,
        official_constraints=None,
        min_n=1,
        official_max_n=None,
        validate_fn=None,
        compare_outputs_fn=cmp_fn,
        tier="template",
        source="leetbench.templates",
        unordered=bool(unordered),
    )


__all__ = [
    "TemplateMeta",
    "TemplateNotFoundError",
    "get_template",
    "get_template_meta",
    "list_templates",
]
