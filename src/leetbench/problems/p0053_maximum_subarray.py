from __future__ import annotations

import random

from leetbench.generators import DEFAULT_STRATA, gen_list, validate_stratum
from leetbench.problems.spec import ProblemSpec
from leetbench.validators import validate_maximum_subarray

_STANDALONE_IMPORTS: tuple[str, ...] = (
    "from leetbench.generators import gen_list, validate_stratum",
)


def generate(n: int, rng: random.Random, stratum: str = "random") -> tuple[list[int]]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"n must be an integer >= 1 for maximum-subarray, got {n!r}")
    validate_stratum(stratum)
    return (gen_list(n, rng, stratum, low=-10_000, high=10_000),)


PROBLEM_SPEC = ProblemSpec(
    id=53,
    slug="maximum-subarray",
    title="Maximum Subarray",
    difficulty="Medium",
    kind="dynamic-programming",
    tags=("array", "divide-and-conquer", "dynamic-programming"),
    lists=("blind-75", "neetcode-150", "grind-75", "top-interview-150"),
    aliases=("maximum_subarray", "maxSubArray"),
    method="maxSubArray",
    param_names=("nums",),
    param_types=("List[int]",),
    return_type="int",
    prelude=(),
    input_type="integer_list",
    n_meaning="length of nums",
    official_constraints={
        "min_n": 1,
        "max_n": 100_000,
        "val_min": -10_000,
        "val_max": 10_000,
    },
    min_n=1,
    official_max_n=100_000,
    default_sizes=(250, 1000, 4000, 16000),
    strata=DEFAULT_STRATA,
    generate=generate,
    validate=validate_maximum_subarray,
    compare_outputs=None,
    recursive_prone=False,
    standalone_imports=_STANDALONE_IMPORTS,
)
