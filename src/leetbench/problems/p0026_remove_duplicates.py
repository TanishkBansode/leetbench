from __future__ import annotations

import random

from leetbench.generators import DEFAULT_STRATA, gen_list, validate_stratum
from leetbench.problems.spec import ProblemSpec
from leetbench.validators import (
    compare_in_place_unique_prefix,
    validate_in_place_unique_prefix,
)

_STANDALONE_IMPORTS: tuple[str, ...] = (
    "from leetbench.generators import gen_list, validate_stratum",
)


def generate(n: int, rng: random.Random, stratum: str = "random") -> tuple[list[int]]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(
            f"n must be an integer >= 1 for remove-duplicates-from-sorted-array, got {n!r}"
        )
    validate_stratum(stratum)

    if stratum == "degenerate":
        nums = [0] * n
    elif stratum == "sorted":
        nums = [-100 + min(200, (i * 201) // max(1, n)) for i in range(n)]
    elif stratum == "adversarial":
        tail_len = min(n, 200)
        nums = [-100] * (n - tail_len) + list(range(-99, -99 + tail_len))
    elif stratum == "reverse_sorted":
        # Input must stay non-decreasing for this problem, so sorting a
        # reverse_sorted gen_list() would just reproduce the random
        # stratum. Instead use a sparse strictly-increasing head of
        # distinct values followed by a long heavy tail of duplicates
        # of the maximum value, clustered at the end.
        head_len = min(200, max(1, n // 4)) if n >= 4 else 1
        head = sorted(rng.sample(range(-100, 100), head_len))
        nums = head + [100] * (n - head_len)
    else:
        nums = sorted(gen_list(n, rng, stratum, low=-100, high=100))

    return (nums,)


PROBLEM_SPEC = ProblemSpec(
    id=26,
    slug="remove-duplicates-from-sorted-array",
    title="Remove Duplicates from Sorted Array",
    difficulty="Easy",
    kind="two-pointers",
    tags=("array", "two-pointers"),
    lists=("top-interview-150",),
    aliases=("remove_duplicates", "removeDuplicates"),
    method="removeDuplicates",
    param_names=("nums",),
    param_types=("List[int]",),
    return_type="int",
    prelude=(),
    input_type="sorted_integer_list",
    n_meaning="length of sorted nums",
    official_constraints={
        "min_n": 1,
        "max_n": 30_000,
        "val_min": -100,
        "val_max": 100,
        "sorted": True,
    },
    min_n=1,
    official_max_n=30_000,
    default_sizes=(250, 1000, 4000, 16000),
    strata=DEFAULT_STRATA,
    generate=generate,
    validate=validate_in_place_unique_prefix,
    compare_outputs=compare_in_place_unique_prefix,
    recursive_prone=False,
    standalone_imports=_STANDALONE_IMPORTS,
)
