from __future__ import annotations

import random

from leetbench.generators import (
    DEFAULT_STRATA,
    gen_unique_sorted_list,
    validate_stratum,
)
from leetbench.problems.spec import ProblemSpec
from leetbench.validators import validate_binary_search

_STANDALONE_IMPORTS: tuple[str, ...] = (
    "from leetbench.generators import gen_unique_sorted_list, validate_stratum",
)


def generate(n: int, rng: random.Random, stratum: str = "random") -> tuple[list[int], int]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"n must be an integer >= 1 for binary-search, got {n!r}")
    validate_stratum(stratum)

    # Official bounds span only 19_999 distinct values. Widen them
    # symmetrically only when n exceeds official_max_n (10_000) so that
    # --sizes overrides above the official maximum can still draw n
    # unique values; at/below the official max the bounds are unchanged.
    low, high = -9999, 9999
    if n > 10_000:
        bound = max(9999, n)
        low, high = -bound, bound

    nums = gen_unique_sorted_list(n, rng, stratum, low=low, high=high)

    if stratum == "adversarial" or rng.random() >= 0.75:
        if nums[-1] < high:
            target = nums[-1] + 1
        elif nums[0] > low:
            target = nums[0] - 1
        else:
            present = set(nums)
            target = nums[0]
            if len(present) < high - low + 1:
                for cand in range(low, high + 1):
                    if cand not in present:
                        target = cand
                        break
    else:
        target = nums[rng.randrange(n)]

    return (nums, target)


PROBLEM_SPEC = ProblemSpec(
    id=704,
    slug="binary-search",
    title="Binary Search",
    difficulty="Easy",
    kind="binary-search",
    tags=("array", "binary-search"),
    lists=("neetcode-150", "grind-75"),
    aliases=("binary_search",),
    method="search",
    param_names=("nums", "target"),
    param_types=("List[int]", "int"),
    return_type="int",
    prelude=(),
    input_type="sorted_unique_list_and_target",
    n_meaning="length of sorted unique nums",
    official_constraints={
        "min_n": 1,
        "max_n": 10_000,
        "val_min": -9999,
        "val_max": 9999,
        "target_min": -9999,
        "target_max": 9999,
        "strictly_increasing": True,
    },
    min_n=1,
    official_max_n=10_000,
    default_sizes=(250, 1000, 4000, 10000),
    strata=DEFAULT_STRATA,
    generate=generate,
    validate=validate_binary_search,
    compare_outputs=None,
    recursive_prone=False,
    standalone_imports=_STANDALONE_IMPORTS,
)
