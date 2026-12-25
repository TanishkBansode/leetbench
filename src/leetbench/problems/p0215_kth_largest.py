from __future__ import annotations

import random

from leetbench.generators import DEFAULT_STRATA, gen_list, validate_stratum
from leetbench.problems.spec import ProblemSpec
from leetbench.validators import validate_kth_largest

_STANDALONE_IMPORTS: tuple[str, ...] = (
    "from leetbench.generators import gen_list, validate_stratum",
)


def generate(n: int, rng: random.Random, stratum: str = "random") -> tuple[list[int], int]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(
            f"n must be an integer >= 1 for kth-largest-element-in-an-array, got {n!r}"
        )
    validate_stratum(stratum)

    nums = gen_list(n, rng, stratum, low=-10_000, high=10_000)
    if stratum == "degenerate":
        k = 1
    elif stratum in ("adversarial", "repeated"):
        k = (n + 1) // 2
    else:
        k = rng.randint(1, n)
    return (nums, k)


PROBLEM_SPEC = ProblemSpec(
    id=215,
    slug="kth-largest-element-in-an-array",
    title="Kth Largest Element in an Array",
    difficulty="Medium",
    kind="heap",
    tags=("array", "divide-and-conquer", "sorting", "heap", "quickselect"),
    lists=("neetcode-150", "top-interview-150"),
    aliases=("kth_largest", "findKthLargest"),
    method="findKthLargest",
    param_names=("nums", "k"),
    param_types=("List[int]", "int"),
    return_type="int",
    prelude=(),
    input_type="integer_list_and_k",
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
    validate=validate_kth_largest,
    compare_outputs=None,
    recursive_prone=False,
    standalone_imports=_STANDALONE_IMPORTS,
)
