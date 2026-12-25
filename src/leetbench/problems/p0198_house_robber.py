from __future__ import annotations

import random

from leetbench.generators import DEFAULT_STRATA, gen_list, validate_stratum
from leetbench.problems.spec import ProblemSpec
from leetbench.validators import validate_house_robber

_STANDALONE_IMPORTS: tuple[str, ...] = (
    "from leetbench.generators import gen_list, validate_stratum",
)


def generate(n: int, rng: random.Random, stratum: str = "random") -> tuple[list[int]]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"n must be an integer >= 1 for house-robber, got {n!r}")
    validate_stratum(stratum)
    return (gen_list(n, rng, stratum, low=0, high=400),)


PROBLEM_SPEC = ProblemSpec(
    id=198,
    slug="house-robber",
    title="House Robber",
    difficulty="Medium",
    kind="dynamic-programming",
    tags=("array", "dynamic-programming"),
    lists=("blind-75", "neetcode-150", "grind-75", "top-interview-150"),
    aliases=("house_robber", "rob"),
    method="rob",
    param_names=("nums",),
    param_types=("List[int]",),
    return_type="int",
    prelude=(),
    input_type="integer_list",
    n_meaning="length of nums",
    official_constraints={
        "min_n": 1,
        "max_n": 100,
        "val_min": 0,
        "val_max": 400,
    },
    min_n=1,
    official_max_n=100,
    default_sizes=(10, 25, 50, 100),
    strata=DEFAULT_STRATA,
    generate=generate,
    validate=validate_house_robber,
    compare_outputs=None,
    recursive_prone=False,
    standalone_imports=_STANDALONE_IMPORTS,
)
