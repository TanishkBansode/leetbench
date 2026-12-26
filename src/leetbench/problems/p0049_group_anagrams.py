from __future__ import annotations

import random

from leetbench.generators import DEFAULT_STRATA, gen_string_list, validate_stratum
from leetbench.problems.spec import ProblemSpec
from leetbench.validators import compare_group_anagrams, validate_group_anagrams

_STANDALONE_IMPORTS: tuple[str, ...] = (
    "from leetbench.generators import gen_string_list, validate_stratum",
)


def generate(n: int, rng: random.Random, stratum: str = "random") -> tuple[list[str]]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"n must be an integer >= 1 for group-anagrams, got {n!r}")
    validate_stratum(stratum)

    if stratum == "degenerate":
        return ([""] * n,)

    if stratum in ("sorted", "reverse_sorted", "adversarial"):
        # Use long words (100 chars, the official max_str_len) so the
        # O(K log K) sorting-key cost is not masked by tiny word_len=6
        # strings. Total work stays bounded at n * 100 characters.
        return (
            gen_string_list(n, rng, stratum, word_len=100, alphabet="abcdefghij"),
        )

    alphabet = "abcdefghijklm"
    if stratum == "repeated":
        num_bases = max(1, min(5, n))
        bases = [
            "".join(rng.choice(alphabet) for _ in range(5))
            for _ in range(num_bases)
        ]
    else:
        num_bases = max(1, min(n // 3 + 1, 200))
        # Mostly short bases, but ~10% long bases (50-100 chars, within
        # max_str_len=100) so long-word sorting cost is exercised too;
        # total characters stay bounded (n words, each <= 100 chars).
        bases = [
            "".join(
                rng.choice(alphabet)
                for _ in range(
                    rng.randint(50, 100) if rng.random() < 0.1 else rng.randint(1, 10)
                )
            )
            for _ in range(num_bases)
        ]

    strs: list[str] = []
    for _ in range(n):
        chars = list(rng.choice(bases))
        rng.shuffle(chars)
        strs.append("".join(chars))
    if stratum == "random" and strs and max(len(s) for s in strs) < 50:
        # Guarantee at least one long (50-100 char) word regardless of
        # how the probabilistic base lengths landed.
        long_chars = [
            rng.choice(alphabet) for _ in range(rng.randint(50, 100))
        ]
        rng.shuffle(long_chars)
        strs[0] = "".join(long_chars)
    return (strs,)


PROBLEM_SPEC = ProblemSpec(
    id=49,
    slug="group-anagrams",
    title="Group Anagrams",
    difficulty="Medium",
    kind="hash-table",
    tags=("array", "hash-table", "string", "sorting"),
    lists=("blind-75", "neetcode-150", "grind-75", "top-interview-150"),
    aliases=("group_anagrams", "groupAnagrams"),
    method="groupAnagrams",
    param_names=("strs",),
    param_types=("List[str]",),
    return_type="List[List[str]]",
    prelude=(),
    input_type="string_list",
    n_meaning="number of strings in strs",
    official_constraints={
        "min_n": 1,
        "max_n": 10_000,
        "max_str_len": 100,
        "alphabet": "a-z",
    },
    min_n=1,
    official_max_n=10_000,
    default_sizes=(100, 500, 2000, 8000),
    strata=DEFAULT_STRATA,
    generate=generate,
    validate=validate_group_anagrams,
    compare_outputs=compare_group_anagrams,
    recursive_prone=False,
    standalone_imports=_STANDALONE_IMPORTS,
)
