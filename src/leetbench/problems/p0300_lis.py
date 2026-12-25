from __future__ import annotations

import random

from leetbench.generators import DEFAULT_STRATA, gen_list, validate_stratum
from leetbench.problems.spec import ProblemSpec
from leetbench.validators import validate_lis

_STANDALONE_IMPORTS: tuple[str, ...] = (
    "from leetbench.generators import gen_list, validate_stratum",
)


def generate(n: int, rng: random.Random, stratum: str = "random") -> tuple[list[int]]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(
            f"n must be an integer >= 1 for longest-increasing-subsequence, got {n!r}"
        )
    validate_stratum(stratum)
    return (gen_list(n, rng, stratum, low=-10_000, high=10_000),)


PROBLEM_SPEC = ProblemSpec(
    id=300,
    slug="longest-increasing-subsequence",
    title="Longest Increasing Subsequence",
    difficulty="Medium",
    kind="dynamic-programming",
    tags=("array", "binary-search", "dynamic-programming"),
    lists=("blind-75", "neetcode-150", "grind-75", "top-interview-150"),
    aliases=("lis", "lengthOfLIS"),
    method="lengthOfLIS",
    param_names=("nums",),
    param_types=("List[int]",),
    return_type="int",
    prelude=(),
    input_type="integer_list",
    n_meaning="length of nums",
    official_constraints={
        "min_n": 1,
        "max_n": 2500,
        "val_min": -10_000,
        "val_max": 10_000,
    },
    min_n=1,
    official_max_n=2500,
    default_sizes=(100, 300, 900, 2500),
    strata=DEFAULT_STRATA,
    generate=generate,
    validate=validate_lis,
    compare_outputs=None,
    recursive_prone=False,
    standalone_imports=_STANDALONE_IMPORTS,
)
