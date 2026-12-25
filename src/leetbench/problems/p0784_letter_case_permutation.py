from __future__ import annotations

import random

from leetbench.generators import DEFAULT_STRATA, gen_string, validate_stratum
from leetbench.problems.spec import ProblemSpec
from leetbench.validators import (
    compare_letter_case_permutation,
    validate_letter_case_permutation,
)

_STANDALONE_IMPORTS: tuple[str, ...] = (
    "from leetbench.generators import gen_string, validate_stratum",
)


def generate(n: int, rng: random.Random, stratum: str = "random") -> tuple[str]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(
            f"n must be an integer >= 1 for letter-case-permutation, got {n!r}"
        )
    validate_stratum(stratum)

    alpha = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    alnum = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"

    if stratum == "degenerate":
        return ("0" * n,)
    if stratum == "adversarial":
        return ("".join("a" if i % 2 == 0 else "B" for i in range(n)),)
    if stratum in ("sorted", "reverse_sorted", "repeated"):
        return (gen_string(n, rng, stratum, alphabet=alnum),)

    return (
        "".join(
            rng.choice(alpha) if rng.random() < 0.7 else rng.choice("0123456789")
            for _ in range(n)
        ),
    )


PROBLEM_SPEC = ProblemSpec(
    id=784,
    slug="letter-case-permutation",
    title="Letter Case Permutation",
    difficulty="Medium",
    kind="backtracking",
    tags=("string", "backtracking", "bit-manipulation"),
    lists=(),
    aliases=("letter_case_permutation", "letterCasePermutation"),
    method="letterCasePermutation",
    param_names=("s",),
    param_types=("str",),
    return_type="List[str]",
    prelude=(),
    input_type="alphanumeric_string",
    n_meaning="length of string s",
    official_constraints={
        "min_n": 1,
        "max_n": 12,
        "chars": "a-zA-Z0-9",
        "output_order": "any",
    },
    min_n=1,
    official_max_n=12,
    default_sizes=(2, 4, 8, 12),
    strata=DEFAULT_STRATA,
    generate=generate,
    validate=validate_letter_case_permutation,
    compare_outputs=compare_letter_case_permutation,
    recursive_prone=False,
    standalone_imports=_STANDALONE_IMPORTS,
)
