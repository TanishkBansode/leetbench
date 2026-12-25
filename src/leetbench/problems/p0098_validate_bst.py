from __future__ import annotations

import random

from leetbench.generators import (
    DEFAULT_STRATA,
    gen_binary_tree,
    gen_bst,
    validate_stratum,
)
from leetbench.problems.spec import ProblemSpec
from leetbench.structures import TreeNode
from leetbench.validators import validate_bst

_STANDALONE_IMPORTS: tuple[str, ...] = (
    "from leetbench.generators import gen_binary_tree, gen_bst, validate_stratum",
    "from leetbench.structures import TreeNode",
)


def generate(n: int, rng: random.Random, stratum: str = "random") -> tuple[TreeNode | None]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(
            f"n must be an integer >= 1 for validate-binary-search-tree, got {n!r}"
        )
    validate_stratum(stratum)

    if stratum in ("sorted", "reverse_sorted", "degenerate", "repeated"):
        return (gen_bst(n, rng, stratum),)

    if stratum == "adversarial":
        root = gen_bst(n, rng, "random")
        if root is not None:
            if root.right is not None:
                curr = root.right
                while curr.left is not None:
                    curr = curr.left
                curr.val = root.val - 1
            elif root.left is not None:
                curr = root.left
                while curr.right is not None:
                    curr = curr.right
                curr.val = root.val + 1
        return (root,)

    if rng.random() < 0.5:
        return (gen_bst(n, rng, "random"),)
    return (gen_binary_tree(n, rng, "random", low=-1000, high=1000),)


PROBLEM_SPEC = ProblemSpec(
    id=98,
    slug="validate-binary-search-tree",
    title="Validate Binary Search Tree",
    difficulty="Medium",
    kind="tree",
    tags=("tree", "depth-first-search", "binary-search-tree", "binary-tree"),
    lists=("blind-75", "neetcode-150", "grind-75", "top-interview-150"),
    aliases=("validate_bst", "isValidBST"),
    method="isValidBST",
    param_names=("root",),
    param_types=("Optional[TreeNode]",),
    return_type="bool",
    prelude=("TreeNode",),
    input_type="binary_tree",
    n_meaning="number of tree nodes",
    official_constraints={
        "min_n": 1,
        "max_n": 10_000,
        "val_min": -(2**31),
        "val_max": 2**31 - 1,
    },
    min_n=1,
    official_max_n=10_000,
    default_sizes=(50, 150, 350, 750),
    strata=DEFAULT_STRATA,
    generate=generate,
    validate=validate_bst,
    compare_outputs=None,
    recursive_prone=True,
    standalone_imports=_STANDALONE_IMPORTS,
)
