from __future__ import annotations

import random

from leetbench.generators import gen_list

INPUT_TYPE = "integer_list"
SIZES = [1000, 3000, 6000, 12000]
STRATA = ["random", "degenerate"]


def generate(n: int, rng: random.Random, stratum: str) -> tuple[list[int]]:
    tasks = gen_list(n, rng, stratum, low=1, high=1000)
    return (tasks,)


def validate(inputs: tuple[list[int]], output: int) -> bool:
    (tasks,) = inputs
    if not isinstance(output, int) or isinstance(output, bool):
        return False
    expected = 0
    for step, item in enumerate(tasks, start=1):
        expected = (expected + item * step) % 1_000_000_007
    return output == expected
