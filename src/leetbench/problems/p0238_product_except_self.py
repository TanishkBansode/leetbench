from __future__ import annotations

import random

from leetbench.generators import DEFAULT_STRATA, validate_stratum
from leetbench.problems.spec import ProblemSpec
from leetbench.validators import validate_product_except_self

_STANDALONE_IMPORTS: tuple[str, ...] = (
    "from leetbench.generators import validate_stratum",
)


def generate(n: int, rng: random.Random, stratum: str = "random") -> tuple[list[int]]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 2:
        raise ValueError(
            f"n must be an integer >= 2 for product-of-array-except-self, got {n!r}"
        )
    validate_stratum(stratum)

    if stratum == "degenerate":
        return ([0] * n,)
    if stratum == "sorted":
        half = n // 2
        return ([-1] * half + [1] * (n - half),)
    if stratum == "reverse_sorted":
        half = n // 2
        return ([1] * half + [-1] * (n - half),)
    if stratum == "repeated":
        return ([rng.choice((-1, 1)) for _ in range(n)],)

    nums = [rng.choice((-1, 1)) for _ in range(n)]
    max_abs_product = 2_000_000_000
    running_abs = 1

    if stratum == "adversarial":
        mid = n // 2
        nums[mid] = 0
        candidates = [i for i in (0, 1, n - 2, n - 1) if i != mid]
        for idx in candidates:
            val = rng.choice((-30, -17, -7, -2, 2, 7, 17, 30))
            if running_abs * abs(val) <= max_abs_product:
                nums[idx] = val
                running_abs *= abs(val)
        return (nums,)

    # random
    zero_idx: int | None = rng.randrange(n) if rng.random() < 0.3 else None
    if zero_idx is not None:
        nums[zero_idx] = 0
    for idx in rng.sample(range(n), min(n, 10)):
        if idx == zero_idx:
            continue
        val = rng.randint(-30, 30)
        if val == 0:
            continue
        if running_abs * abs(val) <= max_abs_product:
            nums[idx] = val
            running_abs *= abs(val)
    return (nums,)


PROBLEM_SPEC = ProblemSpec(
    id=238,
    slug="product-of-array-except-self",
    title="Product of Array Except Self",
    difficulty="Medium",
    kind="array",
    tags=("array", "prefix-sum"),
    lists=("blind-75", "neetcode-150", "grind-75", "top-interview-150"),
    aliases=("product_except_self", "productExceptSelf"),
    method="productExceptSelf",
    param_names=("nums",),
    param_types=("List[int]",),
    return_type="List[int]",
    prelude=(),
    input_type="integer_list",
    n_meaning="length of nums",
    official_constraints={
        "min_n": 2,
        "max_n": 100_000,
        "val_min": -30,
        "val_max": 30,
        "32bit_product": True,
    },
    min_n=2,
    official_max_n=100_000,
    default_sizes=(250, 1000, 4000, 16000),
    strata=DEFAULT_STRATA,
    generate=generate,
    validate=validate_product_except_self,
    compare_outputs=None,
    recursive_prone=False,
    standalone_imports=_STANDALONE_IMPORTS,
)
