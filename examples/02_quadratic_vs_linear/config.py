from __future__ import annotations

import random

from leetbench.generators import gen_list

INPUT_TYPE = "integer_list_and_target"
SIZES = [250, 500, 1000, 2000, 4000]
STRATA = ["random", "adversarial"]
MIN_N = 2
OFFICIAL_MAX_N = 10_000
OFFICIAL_CONSTRAINTS = {
    "n_min": 2,
    "n_max": 10_000,
    "val_min": -1_000_000_000,
    "val_max": 1_000_000_000,
    "target_min": -1_000_000_000,
    "target_max": 1_000_000_000,
}


def generate(n: int, rng: random.Random, stratum: str) -> tuple[list[int], int]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 2:
        raise ValueError(f"Two Sum requires n >= 2, got {n!r}")
    # Background values stay within [0, 10_000] so the planted pair is unique.
    nums = gen_list(n, rng, "random" if stratum == "random" else "repeated", low=0, high=10_000)
    if stratum == "adversarial":
        i, j = n - 2, n - 1
    else:
        i, j = sorted(rng.sample(range(n), 2))
    nums[i] = 400_000_001
    nums[j] = 400_000_003
    target = nums[i] + nums[j]
    return (nums, target)


def validate(inputs: tuple[list[int], int], output: list[int]) -> bool:
    nums, target = inputs
    if not isinstance(output, list) or len(output) != 2:
        return False
    i, j = output
    if not (isinstance(i, int) and isinstance(j, int)) or isinstance(i, bool) or isinstance(j, bool):
        return False
    if i == j or not (0 <= i < len(nums)) or not (0 <= j < len(nums)):
        return False
    return nums[i] + nums[j] == target
