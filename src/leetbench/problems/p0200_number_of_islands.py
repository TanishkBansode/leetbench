from __future__ import annotations

import random

from leetbench.generators import DEFAULT_STRATA, gen_char_grid, validate_stratum
from leetbench.problems.spec import ProblemSpec
from leetbench.validators import validate_number_of_islands

_STANDALONE_IMPORTS: tuple[str, ...] = (
    "from leetbench.generators import gen_char_grid, validate_stratum",
)


def generate(
    n: int, rng: random.Random, stratum: str = "random"
) -> tuple[list[list[str]]]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(
            f"n must be an integer >= 1 for number-of-islands, got {n!r}"
        )
    validate_stratum(stratum)
    if stratum == "adversarial":
        # Serpentine single land component covering ~half the cells:
        # alternate rows are fully land, joined by a single-cell
        # connector in each intervening row (alternating ends). This
        # intentionally exercises deep DFS/BFS traversal of one large
        # component, unlike a checkerboard whose components are size 1.
        rows = max(1, min(300, int(n**0.5)))
        cols = max(1, min(300, (n + rows - 1) // rows))
        grid = [["0"] * cols for _ in range(rows)]
        for r in range(rows):
            if r % 2 == 0:
                grid[r] = ["1"] * cols
            else:
                grid[r][cols - 1 if (r // 2) % 2 == 0 else 0] = "1"
        return (grid,)
    return (
        gen_char_grid(n, rng, stratum, chars=("0", "1"), fill_prob=0.45, max_dim=300),
    )


PROBLEM_SPEC = ProblemSpec(
    id=200,
    slug="number-of-islands",
    title="Number of Islands",
    difficulty="Medium",
    kind="grid",
    tags=(
        "array",
        "depth-first-search",
        "breadth-first-search",
        "union-find",
        "matrix",
    ),
    lists=("blind-75", "neetcode-150", "grind-75", "top-interview-150"),
    aliases=("number_of_islands", "numIslands"),
    method="numIslands",
    param_names=("grid",),
    param_types=("List[List[str]]",),
    return_type="int",
    prelude=(),
    input_type="char_grid",
    n_meaning="approximate total grid cells (m, n <= 300)",
    official_constraints={
        "min_n": 1,
        "max_n": 90_000,
        "max_rows": 300,
        "max_cols": 300,
        "chars": ["0", "1"],
    },
    min_n=1,
    official_max_n=90_000,
    default_sizes=(64, 196, 484, 729),
    strata=DEFAULT_STRATA,
    generate=generate,
    validate=validate_number_of_islands,
    compare_outputs=None,
    recursive_prone=True,
    standalone_imports=_STANDALONE_IMPORTS,
)
