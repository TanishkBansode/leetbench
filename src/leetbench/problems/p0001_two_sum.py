from __future__ import annotations

import random

from leetbench.generators import DEFAULT_STRATA, gen_list, validate_stratum
from leetbench.problems.spec import ProblemSpec
from leetbench.validators import validate_two_sum

_STANDALONE_IMPORTS: tuple[str, ...] = (
    "from leetbench.generators import gen_list, validate_stratum",
)


def generate(n: int, rng: random.Random, stratum: str = "random") -> tuple[list[int], int]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 2:
        raise ValueError(f"n must be an integer >= 2 for two-sum, got {n!r}")
    validate_stratum(stratum)

    nums = gen_list(n, rng, stratum, low=-10_000, high=10_000)
    a = 400_000_001
    b = 400_000_003
    target = 800_000_004

    if stratum in ("sorted", "adversarial"):
        nums[n - 2] = a
        nums[n - 1] = b
    elif stratum == "reverse_sorted":
        # Plant the pair at a randomized adjacent position in the tail
        # half (not nums[0]/nums[1]) so a brute-force O(N^2) scan must
        # work through most pairs and a hashmap scan reaches the pair
        # only near the end, instead of exiting on the first comparison.
        i = rng.randrange(n // 2, n - 1) if n > 2 else 0
        nums[i] = a
        nums[i + 1] = b
    else:
        i, j = sorted(rng.sample(range(n), 2))
        nums[i] = a
        nums[j] = b

    return (nums, target)


PROBLEM_SPEC = ProblemSpec(
    id=1,
    slug="two-sum",
    title="Two Sum",
    difficulty="Easy",
    kind="hash-table",
    tags=("array", "hash-table"),
    lists=("blind-75", "neetcode-150", "grind-75", "top-interview-150"),
    aliases=("two_sum", "twoSum"),
    method="twoSum",
    param_names=("nums", "target"),
    param_types=("List[int]", "int"),
    return_type="List[int]",
    prelude=(),
    input_type="integer_list_and_target",
    n_meaning="length of nums",
    official_constraints={
        "min_n": 2,
        "max_n": 10_000,
        "val_min": -(10**9),
        "val_max": 10**9,
        "target_min": -(10**9),
        "target_max": 10**9,
        "unique_solution": True,
    },
    min_n=2,
    official_max_n=10_000,
    default_sizes=(250, 500, 1000, 2000, 4000),
    strata=DEFAULT_STRATA,
    generate=generate,
    validate=validate_two_sum,
    compare_outputs=None,
    recursive_prone=False,
    standalone_imports=_STANDALONE_IMPORTS,
)
