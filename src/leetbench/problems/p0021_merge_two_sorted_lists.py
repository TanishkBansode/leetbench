from __future__ import annotations

import random

from leetbench.generators import DEFAULT_STRATA, gen_list, validate_stratum
from leetbench.problems.spec import ProblemSpec
from leetbench.structures import ListNode, list_to_linked_list
from leetbench.validators import validate_merge_two_sorted_lists

_STANDALONE_IMPORTS: tuple[str, ...] = (
    "from leetbench.generators import gen_list, validate_stratum",
    "from leetbench.structures import ListNode, list_to_linked_list",
)


def generate(
    n: int, rng: random.Random, stratum: str = "random"
) -> tuple[ListNode | None, ListNode | None]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(
            f"n must be an integer >= 1 for merge-two-sorted-lists, got {n!r}"
        )
    validate_stratum(stratum)

    if stratum == "degenerate":
        if n <= 50:
            n1, n2 = 0, n
        elif n <= 100:
            n1, n2 = n - 50, 50
        else:
            n1 = n // 2
            n2 = n - n1
        vals1 = [-100] * n1
        vals2 = [-100] * n2
    else:
        n1 = n // 2
        n2 = n - n1
        if stratum == "sorted":
            vals1 = sorted(rng.randint(-100, 0) for _ in range(n1))
            vals2 = sorted(rng.randint(1, 100) for _ in range(n2))
        elif stratum == "reverse_sorted":
            vals1 = sorted(rng.randint(1, 100) for _ in range(n1))
            vals2 = sorted(rng.randint(-100, 0) for _ in range(n2))
        elif stratum == "repeated":
            vals1 = sorted(gen_list(n1, rng, "repeated", low=-100, high=100))
            vals2 = sorted(gen_list(n2, rng, "repeated", low=-100, high=100))
        elif stratum == "adversarial":
            vals1 = [-100 + (i * 200) // max(1, n1) for i in range(n1)]
            vals2 = [min(100, -99 + (i * 200) // max(1, n2)) for i in range(n2)]
        else:
            vals1 = sorted(rng.randint(-100, 100) for _ in range(n1))
            vals2 = sorted(rng.randint(-100, 100) for _ in range(n2))

    return (list_to_linked_list(vals1), list_to_linked_list(vals2))


PROBLEM_SPEC = ProblemSpec(
    id=21,
    slug="merge-two-sorted-lists",
    title="Merge Two Sorted Lists",
    difficulty="Easy",
    kind="linked-list",
    tags=("linked-list", "recursion"),
    lists=("blind-75", "neetcode-150", "grind-75", "top-interview-150"),
    aliases=("merge_two_sorted_lists", "mergeTwoLists"),
    method="mergeTwoLists",
    param_names=("list1", "list2"),
    param_types=("Optional[ListNode]", "Optional[ListNode]"),
    return_type="Optional[ListNode]",
    prelude=("ListNode",),
    input_type="two_sorted_linked_lists",
    n_meaning="combined nodes in list1 + list2 (<= 50 each)",
    official_constraints={
        "min_n": 0,
        "max_n": 100,
        "max_list_len": 50,
        "val_min": -100,
        "val_max": 100,
        "sorted": True,
    },
    min_n=1,
    official_max_n=100,
    default_sizes=(10, 25, 50, 100),
    strata=DEFAULT_STRATA,
    generate=generate,
    validate=validate_merge_two_sorted_lists,
    compare_outputs=None,
    recursive_prone=True,
    standalone_imports=_STANDALONE_IMPORTS,
)
