from __future__ import annotations

import random

from leetbench.generators import (
    DEFAULT_STRATA,
    gen_list,
    gen_unique_sorted_list,
    validate_stratum,
)
from leetbench.problems.spec import ProblemSpec
from leetbench.validators import validate_contains_duplicate

_STANDALONE_IMPORTS: tuple[str, ...] = (
    "from leetbench.generators import gen_list, gen_unique_sorted_list, validate_stratum",
)


def generate(n: int, rng: random.Random, stratum: str = "random") -> tuple[list[int]]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(
            f"n must be an integer >= 1 for contains-duplicate, got {n!r}"
        )
    validate_stratum(stratum)

    if stratum == "adversarial":
        nums = gen_unique_sorted_list(n, rng, "random", low=-(10**9), high=10**9)
        rng.shuffle(nums)
        return (nums,)

    if stratum == "sorted":
        return (gen_unique_sorted_list(n, rng, "sorted", low=-(10**9), high=10**9),)

    if stratum == "reverse_sorted":
        nums = gen_unique_sorted_list(n, rng, "reverse_sorted", low=-(10**9), high=10**9)
        nums.reverse()
        return (nums,)

    if stratum in ("degenerate", "repeated"):
        return (gen_list(n, rng, stratum, low=-(10**9), high=10**9),)

    nums = gen_list(n, rng, "random", low=-(10**9), high=10**9)
    if n >= 2 and rng.random() < 0.5:
        i, j = rng.sample(range(n), 2)
        nums[j] = nums[i]
    return (nums,)


PROBLEM_SPEC = ProblemSpec(
    id=217,
    slug="contains-duplicate",
    title="Contains Duplicate",
    difficulty="Easy",
    kind="hash-table",
    tags=("array", "hash-table", "sorting"),
    lists=("blind-75", "neetcode-150", "grind-75"),
    aliases=("contains_duplicate", "containsDuplicate"),
    method="containsDuplicate",
    param_names=("nums",),
    param_types=("List[int]",),
    return_type="bool",
    prelude=(),
    input_type="integer_list",
    n_meaning="length of nums",
    official_constraints={
        "min_n": 1,
        "max_n": 100_000,
        "val_min": -(10**9),
        "val_max": 10**9,
    },
    min_n=1,
    official_max_n=100_000,
    default_sizes=(250, 1000, 4000, 16000),
    strata=DEFAULT_STRATA,
    generate=generate,
    validate=validate_contains_duplicate,
    compare_outputs=None,
    recursive_prone=False,
    standalone_imports=_STANDALONE_IMPORTS,
)
