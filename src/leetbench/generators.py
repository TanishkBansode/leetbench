from __future__ import annotations

import math
import random
from collections import deque
from typing import Any, Callable, Final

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
    low: int = 0,
    high: int | None = None,
) -> ListNode | None:
    """Generate a deterministic stratified singly-linked list iteratively."""
    _validate_n(n)
    validate_stratum(stratum)
    if n == 0:
        return None
    vals = gen_list(n, rng, stratum, low=low, high=high)
    cycle_pos = (n // 2) if cycle else -1
    return list_to_linked_list(vals, cycle_pos=cycle_pos)


def gen_binary_tree(
    n: int,
    rng: random.Random,
    stratum: str = "random",
    *,
    low: int = 0,
    high: int | None = None,
) -> TreeNode | None:
    """Generate a deterministic stratified binary tree iteratively."""
    _validate_n(n)
    validate_stratum(stratum)
    if n == 0:
        return None

    vals = gen_list(n, rng, stratum, low=low, high=high)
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


def gen_unique_sorted_list(
    n: int,
    rng: random.Random,
    stratum: str = "random",
    *,
    low: int = -10_000,
    high: int = 10_000,
) -> list[int]:
    """Generate a deterministic strictly increasing list of n unique ints in [low, high]."""
    _validate_n(n)
    validate_stratum(stratum)
    if high < low:
        raise ValueError(f"high ({high}) must be >= low ({low})")
    if n == 0:
        return []

    span = high - low + 1
    if span < n:
        raise ValueError(
            f"Range [{low}, {high}] has only {span} values, cannot sample n={n} unique ints"
        )

    if stratum == "sorted":
        offset = rng.randint(0, span - n)
        return [low + offset + i for i in range(n)]

    if stratum == "reverse_sorted":
        start = high - n + 1
        return list(range(start, high + 1))

    if stratum == "degenerate":
        return list(range(low, low + n))

    if stratum == "repeated":
        # Tightly clustered steps with occasional small jumps, strictly increasing.
        max_step = max(1, span // n)
        cur = low
        out: list[int] = []
        for idx in range(n):
            remaining = n - 1 - idx
            max_allowed = high - remaining
            step = 1 if idx == 0 else rng.randint(1, min(max_step, max(1, max_allowed - cur)))
            if idx == 0:
                cur = low + rng.randint(0, max(0, max_allowed - low) // 2)
            else:
                cur += step
            out.append(cur)
        return out

    if stratum == "adversarial":
        if n == 1:
            return [low]
        total_delta = high - low
        return [low + (i * total_delta) // (n - 1) for i in range(n)]

    # random
    return sorted(rng.sample(range(low, high + 1), n))


def gen_rotated_sorted_list(
    n: int,
    rng: random.Random,
    stratum: str = "random",
    *,
    low: int = -10_000,
    high: int = 10_000,
) -> list[int]:
    """Generate a deterministic rotated strictly-sorted unique integer list."""
    _validate_n(n)
    validate_stratum(stratum)
    if n == 0:
        return []
    base = gen_unique_sorted_list(n, rng, stratum, low=low, high=high)
    if n == 1:
        return base

    if stratum == "degenerate":
        k = 0
    elif stratum == "sorted":
        k = 0
    elif stratum == "reverse_sorted":
        k = n - 1
    elif stratum == "repeated":
        k = 1
    elif stratum == "adversarial":
        k = n // 2
    else:
        k = rng.randrange(n)
    return base[k:] + base[:k]


def gen_string(
    n: int,
    rng: random.Random,
    stratum: str = "random",
    *,
    alphabet: str = "abcdefghijklmnopqrstuvwxyz",
) -> str:
    """Generate a deterministic stratified string of length n over alphabet."""
    _validate_n(n)
    validate_stratum(stratum)
    if not isinstance(alphabet, str) or len(alphabet) == 0:
        raise ValueError("alphabet must be a non-empty string")
    if n == 0:
        return ""

    if stratum == "degenerate":
        return alphabet[0] * n
    if stratum == "sorted":
        return "".join(sorted(rng.choice(alphabet) for _ in range(n)))
    if stratum == "reverse_sorted":
        return "".join(sorted((rng.choice(alphabet) for _ in range(n)), reverse=True))
    if stratum == "repeated":
        k = max(1, min(3, len(alphabet)))
        pool = [rng.choice(alphabet) for _ in range(k)]
        return "".join(rng.choice(pool) for _ in range(n))
    if stratum == "adversarial":
        a, b = alphabet[0], alphabet[-1]
        return "".join(a if i % 2 == 0 else b for i in range(n))
    return "".join(rng.choice(alphabet) for _ in range(n))


def gen_string_list(
    n: int,
    rng: random.Random,
    stratum: str = "random",
    *,
    word_len: int = 5,
    alphabet: str = "abc",
) -> list[str]:
    """Generate a deterministic stratified list of n strings."""
    _validate_n(n)
    validate_stratum(stratum)
    if isinstance(word_len, bool) or not isinstance(word_len, int) or word_len < 0:
        raise ValueError(f"word_len must be a non-negative integer, got {word_len!r}")
    if word_len > 0 and (not isinstance(alphabet, str) or len(alphabet) == 0):
        raise ValueError("alphabet must be a non-empty string")
    if n == 0:
        return []
    if word_len == 0:
        return [""] * n

    if stratum == "degenerate":
        return [alphabet[0] * word_len] * n
    if stratum == "sorted":
        return sorted(
            gen_string(word_len, rng, "random", alphabet=alphabet) for _ in range(n)
        )
    if stratum == "reverse_sorted":
        return sorted(
            (gen_string(word_len, rng, "random", alphabet=alphabet) for _ in range(n)),
            reverse=True,
        )
    if stratum == "repeated":
        pool_size = max(1, min(5, n // 4 + 1))
        pool = [
            gen_string(word_len, rng, "random", alphabet=alphabet)
            for _ in range(pool_size)
        ]
        return [rng.choice(pool) for _ in range(n)]
    if stratum == "adversarial":
        m = len(alphabet)
        out: list[str] = []
        for i in range(n):
            v = i
            chars: list[str] = []
            for _ in range(word_len):
                chars.append(alphabet[v % m])
                v //= m
            out.append("".join(chars))
        return out
    return [gen_string(word_len, rng, "random", alphabet=alphabet) for _ in range(n)]


def _gen_balanced_parens(n: int, rng: random.Random) -> str:
    pairs = (("(", ")"), ("[", "]"), ("{", "}"))
    stack: list[str] = []
    out: list[str] = []
    for i in range(n):
        remaining = n - i
        if len(stack) == remaining:
            out.append(stack.pop())
        elif not stack or (len(stack) + 2 <= remaining and rng.random() < 0.55):
            op, cl = rng.choice(pairs)
            out.append(op)
            stack.append(cl)
        else:
            out.append(stack.pop())
    return "".join(out)


def gen_parens_string(
    n: int,
    rng: random.Random,
    stratum: str = "random",
) -> str:
    """Generate a deterministic stratified bracket string over '()[]{}'."""
    _validate_n(n)
    validate_stratum(stratum)
    if n == 0:
        return ""
    if n == 1:
        return "(" if stratum != "reverse_sorted" else ")"

    if stratum == "degenerate":
        return "(" * n
    if stratum == "sorted":
        half = n // 2
        return "(" * half + ")" * (n - half)
    if stratum == "reverse_sorted":
        half = n // 2
        return ")" * half + "(" * (n - half)
    if stratum == "repeated":
        return ("()" * ((n + 1) // 2))[:n]
    if stratum == "adversarial":
        pairs = (("(", ")"), ("[", "]"), ("{", "}"))
        half = n // 2
        opens = [pairs[i % 3][0] for i in range(half)]
        closes = [pairs[(half - 1 - i) % 3][1] for i in range(half)]
        extra = ["("] if n % 2 == 1 else []
        return "".join(opens + closes + extra)

    # random
    if n % 2 == 0 and rng.random() < 0.5:
        return _gen_balanced_parens(n, rng)
    return "".join(rng.choice("()[]{}") for _ in range(n))


def gen_intervals(
    n: int,
    rng: random.Random,
    stratum: str = "random",
    *,
    low: int = 0,
    high: int | None = None,
) -> list[list[int]]:
    """Generate a deterministic stratified list of [start, end] intervals."""
    _validate_n(n)
    validate_stratum(stratum)
    hi = high if high is not None else low + max(n * 10, 100)
    if hi < low:
        raise ValueError(f"high ({hi}) must be >= low ({low})")
    if n == 0:
        return []

    if stratum == "degenerate":
        return [[low, low] for _ in range(n)]

    span = hi - low
    max_width = max(1, span // max(2, n // 4)) if span > 0 else 0

    if stratum == "repeated":
        pool_size = max(1, min(5, n // 4 + 1))
        pool: list[list[int]] = []
        for _ in range(pool_size):
            a = rng.randint(low, hi)
            b = min(hi, a + rng.randint(0, max_width))
            pool.append([a, b])
        return [list(rng.choice(pool)) for _ in range(n)]

    if stratum == "adversarial":
        out: list[list[int]] = []
        step = max(1, span // max(n, 1)) if span >= n else 0
        for i in range(n - 1, -1, -1):
            if i == 0:
                out.append([low, hi])
            else:
                a = min(hi, low + (i * step) % (span + 1))
                b = min(hi, a + (1 if step >= 2 else 0))
                out.append([a, b])
        return out

    intervals: list[list[int]] = []
    for _ in range(n):
        a = rng.randint(low, hi)
        b = min(hi, a + rng.randint(0, max_width))
        intervals.append([a, b])

    if stratum == "sorted":
        intervals.sort(key=lambda iv: (iv[0], iv[1]))
    elif stratum == "reverse_sorted":
        intervals.sort(key=lambda iv: (iv[0], iv[1]), reverse=True)
    return intervals


def gen_dag_edges(
    n: int,
    rng: random.Random,
    stratum: str = "random",
    *,
    edge_factor: int = 2,
    max_edges: int | None = None,
) -> list[list[int]]:
    """Generate a deterministic stratified DAG edge list [[course, prereq], ...]."""
    _validate_n(n)
    validate_stratum(stratum)
    if isinstance(edge_factor, bool) or not isinstance(edge_factor, int) or edge_factor < 0:
        raise ValueError(f"edge_factor must be a non-negative integer, got {edge_factor!r}")
    if max_edges is not None and (
        isinstance(max_edges, bool) or not isinstance(max_edges, int) or max_edges < 0
    ):
        raise ValueError(f"max_edges must be a non-negative integer, got {max_edges!r}")

    if n <= 1 or max_edges == 0:
        return []

    max_possible = (n * (n - 1)) // 2
    cap = min(max_possible, max_edges) if max_edges is not None else max_possible
    if cap == 0:
        return []

    if stratum == "degenerate":
        return []

    if stratum == "sorted":
        limit = min(n - 1, cap)
        return [[i + 1, i] for i in range(limit)]

    if stratum == "reverse_sorted":
        limit = min(n - 1, cap)
        return [[i, i + 1] for i in range(limit - 1, -1, -1)]

    if stratum == "repeated":
        limit = min(n - 1, cap)
        return [[i + 1, 0] for i in range(limit)]

    if stratum == "adversarial":
        split = n // 2
        target = min(cap, max_edges) if max_edges is not None else min(cap, n * max(edge_factor, 4))
        edges: list[list[int]] = []
        for u in range(split):
            for v in range(split, n):
                if len(edges) >= target:
                    return edges
                edges.append([v, u])
        return edges

    # random DAG via shuffled topological order
    order = list(range(n))
    rng.shuffle(order)
    target = min(n * edge_factor, cap)
    seen: set[tuple[int, int]] = set()
    edges = []
    attempts = 0
    max_attempts = max(target * 8, 32)
    while len(edges) < target and attempts < max_attempts:
        attempts += 1
        i = rng.randrange(n)
        j = rng.randrange(n)
        if i == j:
            continue
        if i > j:
            i, j = j, i
        prereq = order[i]
        course = order[j]
        if (course, prereq) in seen:
            continue
        seen.add((course, prereq))
        edges.append([course, prereq])
    return edges


def gen_char_grid(
    n: int,
    rng: random.Random,
    stratum: str = "random",
    *,
    chars: tuple[str, ...] = ("0", "1"),
    fill_prob: float = 0.45,
    max_dim: int = 300,
) -> list[list[str]]:
    """Generate a deterministic stratified 2D character grid bounded by max_dim."""
    _validate_n(n)
    validate_stratum(stratum)
    if isinstance(max_dim, bool) or not isinstance(max_dim, int) or max_dim < 1:
        raise ValueError(f"max_dim must be a positive integer, got {max_dim!r}")
    if not chars or any(not isinstance(c, str) or len(c) == 0 for c in chars):
        raise ValueError("chars must be a non-empty sequence of non-empty strings")
    if n == 0:
        return []

    rows = max(1, min(max_dim, math.isqrt(n)))
    cols = max(1, min(max_dim, (n + rows - 1) // rows))
    c0 = chars[0]
    c1 = chars[1] if len(chars) > 1 else chars[0]

    if stratum == "degenerate":
        return [[c0] * cols for _ in range(rows)]

    if stratum == "adversarial":
        return [
            [c1 if (r + c) % 2 == 0 else c0 for c in range(cols)]
            for r in range(rows)
        ]

    if stratum == "repeated":
        return [
            [c1 if r % 2 == 0 else c0 for _ in range(cols)]
            for r in range(rows)
        ]

    if stratum in ("sorted", "reverse_sorted"):
        total = rows * cols
        if len(chars) > 2:
            flat = [rng.choice(chars) for _ in range(total)]
        else:
            flat = [c1 if rng.random() < fill_prob else c0 for _ in range(total)]
        flat.sort(reverse=(stratum == "reverse_sorted"))
        return [flat[r * cols : (r + 1) * cols] for r in range(rows)]

    # random
    if len(chars) > 2:
        return [[rng.choice(chars) for _ in range(cols)] for _ in range(rows)]
    return [
        [c1 if rng.random() < fill_prob else c0 for _ in range(cols)]
        for _ in range(rows)
    ]


def _make_strata_gen(fn: Callable[..., Any], **fixed_kwargs: Any) -> Callable[..., Any]:
    def _runner(n: int, rng: random.Random, **kwargs: Any) -> Any:
        merged = dict(fixed_kwargs)
        merged.update(kwargs)
        return fn(n, rng, **merged)

    return _runner


STRATA_GENERATORS: Final[dict[str, Callable[..., Any]]] = {
    "list.random": _make_strata_gen(gen_list, stratum="random"),
    "list.sorted": _make_strata_gen(gen_list, stratum="sorted"),
    "list.reverse_sorted": _make_strata_gen(gen_list, stratum="reverse_sorted"),
    "list.repeated": _make_strata_gen(gen_list, stratum="repeated"),
    "list.degenerate": _make_strata_gen(gen_list, stratum="degenerate"),
    "list.adversarial": _make_strata_gen(gen_list, stratum="adversarial"),
    "linked_list.random": _make_strata_gen(gen_linked_list, stratum="random"),
    "linked_list.cycle": _make_strata_gen(gen_linked_list, stratum="random", cycle=True),
    "binary_tree.random": _make_strata_gen(gen_binary_tree, stratum="random"),
    "binary_tree.skewed": _make_strata_gen(gen_binary_tree, stratum="sorted"),
    "bst.random": _make_strata_gen(gen_bst, stratum="random"),
    "bst.skewed": _make_strata_gen(gen_bst, stratum="sorted"),
    "graph.random": _make_strata_gen(gen_graph, stratum="random"),
    "graph.dag": _make_strata_gen(gen_dag_edges, stratum="random"),
    "matrix.random": _make_strata_gen(gen_matrix, stratum="random"),
    "intervals.random": _make_strata_gen(gen_intervals, stratum="random"),
    "string.lowercase": _make_strata_gen(gen_string, stratum="random"),
    "string.parens": _make_strata_gen(gen_parens_string, stratum="random"),
    "char_grid.random": _make_strata_gen(gen_char_grid, stratum="random"),
}
