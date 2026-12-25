from __future__ import annotations

import random

from leetbench.generators import DEFAULT_STRATA, gen_list, validate_stratum
from leetbench.problems.spec import ProblemSpec
from leetbench.validators import validate_buy_sell_stock

_STANDALONE_IMPORTS: tuple[str, ...] = (
    "from leetbench.generators import gen_list, validate_stratum",
)


def generate(n: int, rng: random.Random, stratum: str = "random") -> tuple[list[int]]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(
            f"n must be an integer >= 1 for best-time-to-buy-and-sell-stock, got {n!r}"
        )
    validate_stratum(stratum)
    return (gen_list(n, rng, stratum, low=0, high=10_000),)


PROBLEM_SPEC = ProblemSpec(
    id=121,
    slug="best-time-to-buy-and-sell-stock",
    title="Best Time to Buy and Sell Stock",
    difficulty="Easy",
    kind="sliding-window",
    tags=("array", "dynamic-programming", "greedy"),
    lists=("blind-75", "neetcode-150", "grind-75", "top-interview-150"),
    aliases=("buy_sell_stock", "maxProfit"),
    method="maxProfit",
    param_names=("prices",),
    param_types=("List[int]",),
    return_type="int",
    prelude=(),
    input_type="integer_list",
    n_meaning="length of prices",
    official_constraints={
        "min_n": 1,
        "max_n": 100_000,
        "val_min": 0,
        "val_max": 10_000,
    },
    min_n=1,
    official_max_n=100_000,
    default_sizes=(250, 1000, 4000, 16000),
    strata=DEFAULT_STRATA,
    generate=generate,
    validate=validate_buy_sell_stock,
    compare_outputs=None,
    recursive_prone=False,
    standalone_imports=_STANDALONE_IMPORTS,
)
