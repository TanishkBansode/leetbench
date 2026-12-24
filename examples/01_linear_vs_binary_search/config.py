from __future__ import annotations

import random

from leetbench.generators import gen_list

INPUT_TYPE = "sorted_list_and_target"
SIZES = [1000, 5000, 20000, 80000]
STRATA = ["random", "adversarial"]


def generate(n: int, rng: random.Random, stratum: str) -> tuple[list[int], int]:
    if stratum == "adversarial":
        nums = sorted(gen_list(n, rng, "random", low=0, high=n * 10))
        # Target strictly larger than all elements forces full scan in linear search.
        target = nums[-1] + 1 if nums else 0
        return (nums, target)

    # Strict increasing values in random stratum for clear unique target index.
    nums: list[int] = []
    cur = 0
    for _ in range(n):
        cur += rng.randint(1, 5)
        nums.append(cur)
    if rng.random() < 0.75:
        target = nums[rng.randrange(n)]
    else:
        target = nums[rng.randrange(n)] + 100_000_000
    return (nums, target)


def validate(inputs: tuple[list[int], int], output: int) -> bool:
    nums, target = inputs
    if not isinstance(output, int) or isinstance(output, bool):
        return False
    if output == -1:
        return target not in nums
    return 0 <= output < len(nums) and nums[output] == target
