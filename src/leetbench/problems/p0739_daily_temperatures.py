from __future__ import annotations

import random

from leetbench.generators import DEFAULT_STRATA, gen_list, validate_stratum
from leetbench.problems.spec import ProblemSpec
from leetbench.validators import validate_daily_temperatures

_STANDALONE_IMPORTS: tuple[str, ...] = (
    "from leetbench.generators import gen_list, validate_stratum",
)


def generate(n: int, rng: random.Random, stratum: str = "random") -> tuple[list[int]]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(
            f"n must be an integer >= 1 for daily-temperatures, got {n!r}"
        )
    validate_stratum(stratum)
    return (gen_list(n, rng, stratum, low=30, high=100),)


PROBLEM_SPEC = ProblemSpec(
    id=739,
    slug="daily-temperatures",
    title="Daily Temperatures",
    difficulty="Medium",
    kind="stack",
    tags=("array", "stack", "monotonic-stack"),
    lists=("neetcode-150", "grind-75"),
    aliases=("daily_temperatures", "dailyTemperatures"),
    method="dailyTemperatures",
    param_names=("temperatures",),
    param_types=("List[int]",),
    return_type="List[int]",
    prelude=(),
    input_type="integer_list",
    n_meaning="length of temperatures",
    official_constraints={
        "min_n": 1,
        "max_n": 100_000,
        "val_min": 30,
        "val_max": 100,
    },
    min_n=1,
    official_max_n=100_000,
    default_sizes=(250, 1000, 4000, 16000),
    strata=DEFAULT_STRATA,
    generate=generate,
    validate=validate_daily_temperatures,
    compare_outputs=None,
    recursive_prone=False,
    standalone_imports=_STANDALONE_IMPORTS,
)
