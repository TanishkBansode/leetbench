from __future__ import annotations

import math
import random
from collections import deque
from typing import Final

from leetbench.structures import ListNode, TreeNode, list_to_linked_list

DEFAULT_STRATA: Final[tuple[str, ...]] = (
    "random",
    "sorted",
    "reverse_sorted",
    "repeated",
    "degenerate",
    "adversarial",
)


def supported_strata() -> tuple[str, ...]:
    """Return the built-in supported stratum names."""
    return DEFAULT_STRATA


def validate_stratum(stratum: str) -> str:
    """Validate that a stratum name is one of DEFAULT_STRATA."""
    if not isinstance(stratum, str) or stratum not in DEFAULT_STRATA:
        raise ValueError(
            f"Unsupported stratum {stratum!r}; expected one of {DEFAULT_STRATA}"
        )
    return stratum


def _validate_n(n: int) -> None:
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError(f"n must be a non-negative integer, got {n!r}")


def gen_list(
    n: int,
    rng: random.Random,
    stratum: str = "random",
    *,
    low: int = 0,
    high: int | None = None,
) -> list[int]:
    """Generate a deterministic stratified list of integers of length n."""
    _validate_n(n)
    validate_stratum(stratum)
    if n == 0:
        return []

    hi = high if high is not None else low + max(n * 10, 100)
    if hi < low:
        raise ValueError(f"high ({hi}) must be >= low ({low})")

    if stratum == "random":
        return [rng.randint(low, hi) for _ in range(n)]
    if stratum == "sorted":
        return sorted(rng.randint(low, hi) for _ in range(n))
    if stratum == "reverse_sorted":
        return sorted((rng.randint(low, hi) for _ in range(n)), reverse=True)
    if stratum == "repeated":
        alphabet_size = max(1, min(5, n // 4 + 1))
        choices = [rng.randint(low, hi) for _ in range(alphabet_size)]
        return [rng.choice(choices) for _ in range(n)]
    if stratum == "degenerate":
        return [low] * n

    # adversarial: alternating extremes / sawtooth
    span = hi - low
    out: list[int] = []
    for i in range(n):
        step = (i // 2) % (span + 1) if span > 0 else 0
        if i % 2 == 0:
            out.append(hi - step)
        else:
            out.append(low + step)
    return out


def gen_linked_list(
    n: int,
    rng: random.Random,
    stratum: str = "random",
    *,
    cycle: bool = False,
) -> ListNode | None:
    """Generate a deterministic stratified singly-linked list iteratively."""
    _validate_n(n)
    validate_stratum(stratum)
    if n == 0:
        return None
    vals = gen_list(n, rng, stratum)
    cycle_pos = (n // 2) if cycle else -1
    return list_to_linked_list(vals, cycle_pos=cycle_pos)


def gen_binary_tree(
    n: int,
    rng: random.Random,
    stratum: str = "random",
) -> TreeNode | None:
    """Generate a deterministic stratified binary tree iteratively."""
    _validate_n(n)
    validate_stratum(stratum)
    if n == 0:
        return None

    vals = gen_list(n, rng, stratum)
    root = TreeNode(vals[0])
    if n == 1:
        return root

    if stratum in ("sorted", "degenerate"):
        curr = root
        for v in vals[1:]:
            node = TreeNode(v)
            curr.right = node
            curr = node
        return root

    if stratum == "reverse_sorted":
        curr = root
        for v in vals[1:]:
            node = TreeNode(v)
            curr.left = node
            curr = node
        return root

    if stratum == "repeated":
        queue: deque[TreeNode] = deque([root])
        idx = 1
        while queue and idx < n:
            parent = queue.popleft()
            parent.left = TreeNode(vals[idx])
            queue.append(parent.left)
            idx += 1
            if idx < n:
                parent.right = TreeNode(vals[idx])
                queue.append(parent.right)
                idx += 1
        return root

    if stratum == "adversarial":
        curr = root
        go_right = True
        for v in vals[1:]:
            node = TreeNode(v)
            if go_right:
                curr.right = node
            else:
                curr.left = node
            curr = node
            go_right = not go_right
        return root

    # random: attach iteratively to uniformly chosen open child slot
    slots: list[tuple[TreeNode, bool]] = [(root, True), (root, False)]
    for v in vals[1:]:
        pick = rng.randrange(len(slots))
        parent, is_left = slots[pick]
        slots[pick] = slots[-1]
        slots.pop()
        child = TreeNode(v)
        if is_left:
            parent.left = child
        else:
            parent.right = child
        slots.append((child, True))
        slots.append((child, False))
    return root


def gen_bst(
    n: int,
    rng: random.Random,
    stratum: str = "random",
) -> TreeNode | None:
    """Generate a deterministic stratified binary search tree iteratively."""
    _validate_n(n)
    validate_stratum(stratum)
    if n == 0:
        return None

    if n == 1:
        val = gen_list(1, rng, stratum)[0]
        return TreeNode(val)

    if stratum in ("sorted", "degenerate"):
        root = TreeNode(1)
        curr = root
        for v in range(2, n + 1):
            node = TreeNode(v)
            curr.right = node
            curr = node
        return root

    if stratum == "reverse_sorted":
        root = TreeNode(n)
        curr = root
        for v in range(n - 1, 0, -1):
            node = TreeNode(v)
            curr.left = node
            curr = node
        return root

    if stratum == "adversarial":
        # Strict BST zig-zag chain of height n: 1 -> n -> 2 -> n-1 -> ...
        lo = 1
        hi = n
        root = TreeNode(lo)
        lo += 1
        curr = root
        place_right = True
        while lo <= hi:
            if place_right:
                node = TreeNode(hi)
                hi -= 1
                curr.right = node
            else:
                node = TreeNode(lo)
                lo += 1
                curr.left = node
            curr = node
            place_right = not place_right
        return root

    if stratum == "repeated":
        vals = sorted(gen_list(n, rng, "repeated"))
        mid = (n - 1) // 2
        root = TreeNode(vals[mid])
        build_stack: list[tuple[int, int, TreeNode, bool]] = []
        if mid + 1 <= n - 1:
            build_stack.append((mid + 1, n - 1, root, False))
        if 0 <= mid - 1:
            build_stack.append((0, mid - 1, root, True))
        while build_stack:
            lo, hi, parent, is_left = build_stack.pop()
            m = (lo + hi) // 2
            node = TreeNode(vals[m])
            if is_left:
                parent.left = node
            else:
                parent.right = node
            if m + 1 <= hi:
                build_stack.append((m + 1, hi, node, False))
            if lo <= m - 1:
                build_stack.append((lo, m - 1, node, True))
        return root

    # random: unique sample inserted iteratively
    hi_bound = max(n * 10, 100)
    vals = rng.sample(range(1, hi_bound + 1), n)
    root = TreeNode(vals[0])
    for v in vals[1:]:
        curr = root
        while True:
            if v < curr.val:
                if curr.left is None:
                    curr.left = TreeNode(v)
                    break
                curr = curr.left
            else:
                if curr.right is None:
                    curr.right = TreeNode(v)
                    break
                curr = curr.right
    return root


def gen_graph(
    n: int,
    rng: random.Random,
    stratum: str = "random",
    *,
    directed: bool = False,
    edge_factor: int = 2,
) -> list[list[int]]:
    """Generate a deterministic stratified adjacency list for n vertices."""
    _validate_n(n)
    validate_stratum(stratum)
    if edge_factor < 0:
        raise ValueError(f"edge_factor must be >= 0, got {edge_factor!r}")
    if n == 0:
        return []

    adj: list[list[int]] = [[] for _ in range(n)]
    if n == 1:
        return adj

    def _add_edge(u: int, v: int) -> None:
        adj[u].append(v)
        if not directed:
            adj[v].append(u)

    if stratum == "degenerate":
        return adj

    if stratum == "sorted":
        for i in range(n - 1):
            _add_edge(i, i + 1)
        return adj

    if stratum == "reverse_sorted":
        for i in range(n - 1, 0, -1):
            _add_edge(i, i - 1)
        return adj

    if stratum == "repeated":
        for i in range(1, n):
            _add_edge(0, i)
        return adj

    if stratum == "adversarial":
        split = n // 2
        left_nodes = range(0, split)
        right_nodes = list(range(split, n))
        max_deg = len(right_nodes) if n <= 300 else min(len(right_nodes), 100)
        for u in left_nodes:
            targets = (
                right_nodes
                if max_deg == len(right_nodes)
                else rng.sample(right_nodes, max_deg)
            )
            for v in targets:
                _add_edge(u, v)
                if directed and u < len(right_nodes):
                    pass
        return adj

    # random sparse graph without self-loops or parallel edges
    max_edges = n * (n - 1) if directed else (n * (n - 1)) // 2
    target_edges = min(n * edge_factor, max_edges)
    seen_edges: set[tuple[int, int]] = set()
    attempts = 0
    max_attempts = max(target_edges * 8, 32)
    while len(seen_edges) < target_edges and attempts < max_attempts:
        attempts += 1
        u = rng.randrange(n)
        v = rng.randrange(n)
        if u == v:
            continue
        edge = (u, v) if (directed or u < v) else (v, u)
        if edge in seen_edges:
            continue
        seen_edges.add(edge)
        _add_edge(u, v)
    return adj


def gen_matrix(
    n: int,
    rng: random.Random,
    stratum: str = "random",
    *,
    low: int = 0,
    high: int = 100,
) -> list[list[int]]:
    """Generate a deterministic stratified 2D integer matrix scaled by n."""
    _validate_n(n)
    validate_stratum(stratum)
    if n == 0:
        return []
    if high < low:
        raise ValueError(f"high ({high}) must be >= low ({low})")

    if stratum == "degenerate":
        return [gen_list(n, rng, "random", low=low, high=high)]

    rows = max(1, int(math.isqrt(n)))
    cols = max(1, n // rows)
    flat = gen_list(rows * cols, rng, stratum, low=low, high=high)
    return [flat[r * cols : (r + 1) * cols] for r in range(rows)]
