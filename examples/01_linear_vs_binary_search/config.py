from __future__ import annotations

import random

from leetbench.generators import gen_unique_sorted_list

INPUT_TYPE = "sorted_list_and_target"
SIZES = [250, 1000, 4000, 10000]
STRATA = ["random", "adversarial"]
MIN_N = 1
OFFICIAL_MAX_N = 10_000
OFFICIAL_CONSTRAINTS = {
    "n_min": 1,
    "n_max": 10_000,
    "val_min": -9999,
    "val_max": 9999,
    "target_min": -9999,
    "target_max": 9999,
    "unique": True,
    "strictly_increasing": True,
}


def _pick_absent_target(nums: list[int], rng: random.Random) -> int:
    if len(nums) >= 19_999:
        return nums[-1]
    num_set = set(nums)
    if len(nums) <= 15_000:
        while True:
            cand = rng.randint(-9999, 9999)
            if cand not in num_set:
                return cand
    missing = [v for v in range(-9999, 10_000) if v not in num_set]
    return rng.choice(missing)


def generate(n: int, rng: random.Random, stratum: str) -> tuple[list[int], int]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"Binary Search requires n >= 1, got {n!r}")

    if stratum == "adversarial":
        nums = gen_unique_sorted_list(n, rng, "adversarial", low=-9999, high=9999)
        if nums[-1] < 9999:
            target = nums[-1] + 1
        else:
            num_set = set(nums)
            target = nums[-1]
            for cand in range(9998, -10_000, -1):
                if cand not in num_set:
                    target = cand
                    break
        return (nums, target)

    nums = gen_unique_sorted_list(n, rng, "random", low=-9999, high=9999)
    if rng.random() < 0.75:
        target = nums[rng.randrange(n)]
    else:
        target = _pick_absent_target(nums, rng)
    return (nums, target)


def validate(inputs: tuple[list[int], int], output: int) -> bool:
    nums, target = inputs
    if not isinstance(output, int) or isinstance(output, bool):
        return False
    if output == -1:
        return target not in nums
    return 0 <= output < len(nums) and nums[output] == target
