from __future__ import annotations

import random

from leetbench.generators import DEFAULT_STRATA, gen_linked_list, validate_stratum
from leetbench.problems.spec import ProblemSpec
from leetbench.structures import ListNode
from leetbench.validators import validate_linked_list_cycle

_STANDALONE_IMPORTS: tuple[str, ...] = (
    "from leetbench.generators import gen_linked_list, validate_stratum",
    "from leetbench.structures import ListNode",
)


def generate(n: int, rng: random.Random, stratum: str = "random") -> tuple[ListNode | None]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(
            f"n must be an integer >= 1 for linked-list-cycle, got {n!r}"
        )
    validate_stratum(stratum)

    if stratum in ("adversarial", "repeated"):
        has_cycle = True
    elif stratum in ("sorted", "reverse_sorted", "degenerate"):
        has_cycle = False
    else:
        has_cycle = rng.random() < 0.5

    return (
        gen_linked_list(n, rng, stratum, cycle=has_cycle, low=-100_000, high=100_000),
    )


PROBLEM_SPEC = ProblemSpec(
    id=141,
    slug="linked-list-cycle",
    title="Linked List Cycle",
    difficulty="Easy",
    kind="linked-list",
    tags=("hash-table", "linked-list", "two-pointers"),
    lists=("blind-75", "neetcode-150", "grind-75", "top-interview-150"),
    aliases=("linked_list_cycle", "hasCycle"),
    method="hasCycle",
    param_names=("head",),
    param_types=("Optional[ListNode]",),
    return_type="bool",
    prelude=("ListNode",),
    input_type="linked_list_maybe_cycle",
    n_meaning="number of nodes",
    official_constraints={
        "min_n": 0,
        "max_n": 10_000,
        "val_min": -100_000,
        "val_max": 100_000,
    },
    min_n=1,
    official_max_n=10_000,
    default_sizes=(200, 800, 3200, 10000),
    strata=DEFAULT_STRATA,
    generate=generate,
    validate=validate_linked_list_cycle,
    compare_outputs=None,
    recursive_prone=False,
    standalone_imports=_STANDALONE_IMPORTS,
)
