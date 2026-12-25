from __future__ import annotations

import random

from leetbench.generators import DEFAULT_STRATA, gen_linked_list, validate_stratum
from leetbench.problems.spec import ProblemSpec
from leetbench.structures import ListNode
from leetbench.validators import validate_reverse_linked_list

_STANDALONE_IMPORTS: tuple[str, ...] = (
    "from leetbench.generators import gen_linked_list, validate_stratum",
    "from leetbench.structures import ListNode",
)


def generate(n: int, rng: random.Random, stratum: str = "random") -> tuple[ListNode | None]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(
            f"n must be an integer >= 1 for reverse-linked-list, got {n!r}"
        )
    validate_stratum(stratum)
    return (gen_linked_list(n, rng, stratum, cycle=False, low=-5000, high=5000),)


PROBLEM_SPEC = ProblemSpec(
    id=206,
    slug="reverse-linked-list",
    title="Reverse Linked List",
    difficulty="Easy",
    kind="linked-list",
    tags=("linked-list", "recursion"),
    lists=("blind-75", "neetcode-150", "grind-75"),
    aliases=("reverse_linked_list", "reverseList"),
    method="reverseList",
    param_names=("head",),
    param_types=("Optional[ListNode]",),
    return_type="Optional[ListNode]",
    prelude=("ListNode",),
    input_type="linked_list",
    n_meaning="number of nodes",
    official_constraints={
        "min_n": 0,
        "max_n": 5000,
        "val_min": -5000,
        "val_max": 5000,
    },
    min_n=1,
    official_max_n=5000,
    default_sizes=(50, 150, 350, 750),
    strata=DEFAULT_STRATA,
    generate=generate,
    validate=validate_reverse_linked_list,
    compare_outputs=None,
    recursive_prone=True,
    standalone_imports=_STANDALONE_IMPORTS,
)
