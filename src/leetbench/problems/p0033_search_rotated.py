from __future__ import annotations

import random

from leetbench.generators import (
    DEFAULT_STRATA,
    gen_rotated_sorted_list,
    validate_stratum,
)
from leetbench.problems.spec import ProblemSpec
from leetbench.validators import validate_search_rotated

_STANDALONE_IMPORTS: tuple[str, ...] = (
    "from leetbench.generators import gen_rotated_sorted_list, validate_stratum",
)


def generate(n: int, rng: random.Random, stratum: str = "random") -> tuple[list[int], int]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(
            f"n must be an integer >= 1 for search-in-rotated-sorted-array, got {n!r}"
        )
    validate_stratum(stratum)

    # Official bounds span only 20_001 distinct values. Widen them
    # symmetrically only when n exceeds official_max_n (5000) so that
    # --sizes overrides above the official maximum can still draw n
    # unique values; at/below the official max the bounds are unchanged.
    low, high = -10_000, 10_000
    if n > 5000:
        bound = max(10_000, n)
        low, high = -bound, bound

    nums = gen_rotated_sorted_list(n, rng, stratum, low=low, high=high)

    if stratum == "adversarial" or rng.random() >= 0.75:
        present = set(nums)
        target = nums[0]
        for _ in range(32):
            cand = rng.randint(low, high)
            if cand not in present:
                target = cand
                break
        else:
            if len(present) < high - low + 1:
                for cand in range(low, high + 1):
                    if cand not in present:
                        target = cand
                        break
    else:
        target = nums[rng.randrange(n)]

    return (nums, target)


PROBLEM_SPEC = ProblemSpec(
    id=33,
    slug="search-in-rotated-sorted-array",
    title="Search in Rotated Sorted Array",
    difficulty="Medium",
    kind="binary-search",
    tags=("array", "binary-search"),
    lists=("blind-75", "neetcode-150", "grind-75", "top-interview-150"),
    aliases=("search_rotated", "search-rotated"),
    method="search",
    param_names=("nums", "target"),
    param_types=("List[int]", "int"),
    return_type="int",
    prelude=(),
    input_type="rotated_sorted_unique_list_and_target",
    n_meaning="length of nums",
    official_constraints={
        "min_n": 1,
        "max_n": 5000,
        "val_min": -10_000,
        "val_max": 10_000,
        "target_min": -10_000,
        "target_max": 10_000,
        "unique": True,
    },
    min_n=1,
    official_max_n=5000,
    default_sizes=(100, 500, 2000, 5000),
    strata=DEFAULT_STRATA,
    generate=generate,
    validate=validate_search_rotated,
    compare_outputs=None,
    recursive_prone=False,
    standalone_imports=_STANDALONE_IMPORTS,
)
