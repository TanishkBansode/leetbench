from __future__ import annotations

import random

from leetbench.generators import DEFAULT_STRATA, gen_list, validate_stratum
from leetbench.problems.spec import ProblemSpec
from leetbench.validators import compare_three_sum, validate_three_sum

_STANDALONE_IMPORTS: tuple[str, ...] = (
    "from leetbench.generators import gen_list, validate_stratum",
)


def generate(n: int, rng: random.Random, stratum: str = "random") -> tuple[list[int]]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 3:
        raise ValueError(f"n must be an integer >= 3 for 3sum, got {n!r}")
    validate_stratum(stratum)

    bound = min(100_000, max(100, n))
    nums = gen_list(n, rng, stratum, low=-bound, high=bound)
    return (nums,)


PROBLEM_SPEC = ProblemSpec(
    id=15,
    slug="3sum",
    title="3Sum",
    difficulty="Medium",
    kind="two-pointers",
    tags=("array", "two-pointers", "sorting"),
    lists=("blind-75", "neetcode-150", "grind-75", "top-interview-150"),
    aliases=("three-sum", "three_sum", "threeSum"),
    method="threeSum",
    param_names=("nums",),
    param_types=("List[int]",),
    return_type="List[List[int]]",
    prelude=(),
    input_type="integer_list",
    n_meaning="length of nums",
    official_constraints={
        "min_n": 3,
        "max_n": 3000,
        "val_min": -100_000,
        "val_max": 100_000,
    },
    min_n=3,
    official_max_n=3000,
    default_sizes=(50, 150, 400, 800),
    strata=DEFAULT_STRATA,
    generate=generate,
    validate=validate_three_sum,
    compare_outputs=compare_three_sum,
    recursive_prone=False,
    standalone_imports=_STANDALONE_IMPORTS,
)
