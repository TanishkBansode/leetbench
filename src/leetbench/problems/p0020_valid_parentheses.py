from __future__ import annotations

import random

from leetbench.generators import DEFAULT_STRATA, gen_parens_string, validate_stratum
from leetbench.problems.spec import ProblemSpec
from leetbench.validators import validate_valid_parentheses

_STANDALONE_IMPORTS: tuple[str, ...] = (
    "from leetbench.generators import gen_parens_string, validate_stratum",
)


def generate(n: int, rng: random.Random, stratum: str = "random") -> tuple[str]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"n must be an integer >= 1 for valid-parentheses, got {n!r}")
    validate_stratum(stratum)
    return (gen_parens_string(n, rng, stratum),)


PROBLEM_SPEC = ProblemSpec(
    id=20,
    slug="valid-parentheses",
    title="Valid Parentheses",
    difficulty="Easy",
    kind="stack",
    tags=("string", "stack"),
    lists=("blind-75", "neetcode-150", "grind-75", "top-interview-150"),
    aliases=("valid_parentheses", "isValid"),
    method="isValid",
    param_names=("s",),
    param_types=("str",),
    return_type="bool",
    prelude=(),
    input_type="bracket_string",
    n_meaning="length of s",
    official_constraints={
        "min_n": 1,
        "max_n": 10_000,
        "alphabet": "()[]{}",
    },
    min_n=1,
    official_max_n=10_000,
    default_sizes=(250, 1000, 4000, 10000),
    strata=DEFAULT_STRATA,
    generate=generate,
    validate=validate_valid_parentheses,
    compare_outputs=None,
    recursive_prone=False,
    standalone_imports=_STANDALONE_IMPORTS,
)
