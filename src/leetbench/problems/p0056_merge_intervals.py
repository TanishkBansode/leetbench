from __future__ import annotations

import random

from leetbench.generators import DEFAULT_STRATA, gen_intervals, validate_stratum
from leetbench.problems.spec import ProblemSpec
from leetbench.validators import validate_merge_intervals

_STANDALONE_IMPORTS: tuple[str, ...] = (
    "from leetbench.generators import gen_intervals, validate_stratum",
)


def generate(
    n: int, rng: random.Random, stratum: str = "random"
) -> tuple[list[list[int]]]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"n must be an integer >= 1 for merge-intervals, got {n!r}")
    validate_stratum(stratum)
    return (gen_intervals(n, rng, stratum, low=0, high=10_000),)


PROBLEM_SPEC = ProblemSpec(
    id=56,
    slug="merge-intervals",
    title="Merge Intervals",
    difficulty="Medium",
    kind="intervals",
    tags=("array", "sorting", "intervals"),
    lists=("blind-75", "neetcode-150", "grind-75", "top-interview-150"),
    aliases=("merge_intervals",),
    method="merge",
    param_names=("intervals",),
    param_types=("List[List[int]]",),
    return_type="List[List[int]]",
    prelude=(),
    input_type="intervals_list",
    n_meaning="number of intervals",
    official_constraints={
        "min_n": 1,
        "max_n": 10_000,
        "val_min": 0,
        "val_max": 10_000,
    },
    min_n=1,
    official_max_n=10_000,
    default_sizes=(200, 800, 3200, 10000),
    strata=DEFAULT_STRATA,
    generate=generate,
    validate=validate_merge_intervals,
    compare_outputs=None,
    recursive_prone=False,
    standalone_imports=_STANDALONE_IMPORTS,
)
