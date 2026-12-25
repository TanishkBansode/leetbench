from __future__ import annotations

import random

from leetbench.generators import DEFAULT_STRATA, gen_binary_tree, validate_stratum
from leetbench.problems.spec import ProblemSpec
from leetbench.structures import TreeNode
from leetbench.validators import validate_max_depth

_STANDALONE_IMPORTS: tuple[str, ...] = (
    "from leetbench.generators import gen_binary_tree, validate_stratum",
    "from leetbench.structures import TreeNode",
)


def generate(n: int, rng: random.Random, stratum: str = "random") -> tuple[TreeNode | None]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(
            f"n must be an integer >= 1 for maximum-depth-of-binary-tree, got {n!r}"
        )
    validate_stratum(stratum)
    return (gen_binary_tree(n, rng, stratum, low=-100, high=100),)


PROBLEM_SPEC = ProblemSpec(
    id=104,
    slug="maximum-depth-of-binary-tree",
    title="Maximum Depth of Binary Tree",
    difficulty="Easy",
    kind="tree",
    tags=("tree", "depth-first-search", "breadth-first-search", "binary-tree"),
    lists=("blind-75", "neetcode-150", "grind-75", "top-interview-150"),
    aliases=("max_depth", "maxDepth"),
    method="maxDepth",
    param_names=("root",),
    param_types=("Optional[TreeNode]",),
    return_type="int",
    prelude=("TreeNode",),
    input_type="binary_tree",
    n_meaning="number of tree nodes",
    official_constraints={
        "min_n": 0,
        "max_n": 10_000,
        "val_min": -100,
        "val_max": 100,
    },
    min_n=1,
    official_max_n=10_000,
    default_sizes=(50, 150, 350, 750),
    strata=DEFAULT_STRATA,
    generate=generate,
    validate=validate_max_depth,
    compare_outputs=None,
    recursive_prone=True,
    standalone_imports=_STANDALONE_IMPORTS,
)
