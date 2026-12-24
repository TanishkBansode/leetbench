from __future__ import annotations

import copy
import math
from collections import deque
from typing import Any, Sequence

_PRIMITIVE_TYPES = frozenset((int, float, str, bool, bytes, type(None)))

_STORE_LIST = 0
_STORE_ATTR = 1
_STORE_SET = 2
_STORE_DEQUE = 3

_TASK_CLONE = 0
_TASK_FINALIZE_TUPLE = 1
_TASK_FINALIZE_FROZENSET = 2
_TASK_SET_DICT_ENTRY = 3

_CMP_PAIR = 0
_CMP_POP_ANCESTOR = 1


class ListNode:
    """LeetCode-compatible singly-linked list node."""

    def __init__(self, val: Any = 0, next: ListNode | None = None) -> None:
        self.val = val
        self.next = next

    def __repr__(self) -> str:
        return _safe_repr_impl(self, max_len=120, active_ids=set(), depth=0)


class TreeNode:
    """LeetCode-compatible binary tree node."""

    def __init__(
        self,
        val: Any = 0,
        left: TreeNode | None = None,
        right: TreeNode | None = None,
    ) -> None:
        self.val = val
        self.left = left
        self.right = right

    def __repr__(self) -> str:
        return _safe_repr_impl(self, max_len=120, active_ids=set(), depth=0)


class GraphNode:
    """LeetCode-compatible graph node with adjacency neighbors."""

    def __init__(
        self,
        val: Any = 0,
        neighbors: list[GraphNode] | None = None,
    ) -> None:
        self.val = val
        self.neighbors: list[GraphNode] = (
            list(neighbors) if neighbors is not None else []
        )

    def __repr__(self) -> str:
        return _safe_repr_impl(self, max_len=120, active_ids=set(), depth=0)


def list_to_linked_list(
    values: Sequence[Any],
    *,
    cycle_pos: int = -1,
) -> ListNode | None:
    """Build a singly-linked list iteratively, optionally linking tail to cycle_pos."""
    n = len(values)
    if n == 0:
        if cycle_pos != -1:
            raise ValueError(
                f"cycle_pos={cycle_pos} is invalid for an empty sequence"
            )
        return None
    if cycle_pos < -1 or cycle_pos >= n:
        raise ValueError(f"cycle_pos={cycle_pos} out of range for length {n}")

    head = ListNode(values[0])
    tail = head
    cycle_target: ListNode | None = head if cycle_pos == 0 else None
    for idx in range(1, n):
        node = ListNode(values[idx])
        tail.next = node
        tail = node
        if idx == cycle_pos:
            cycle_target = node

    if cycle_target is not None:
        tail.next = cycle_target
    return head


def linked_list_has_cycle(head: ListNode | None) -> bool:
    """Return True if the linked list contains a cycle (Floyd's algorithm)."""
    slow = head
    fast = head
    while fast is not None and fast.next is not None:
        assert slow is not None
        slow = slow.next
        fast = fast.next.next
        if slow is fast:
            return True
    return False


def linked_list_to_list(
    head: ListNode | None,
    *,
    max_nodes: int = 1_000_000,
) -> list[Any]:
    """Convert an acyclic linked list to a Python list. Raises ValueError on cycles."""
    if head is None:
        return []
    if linked_list_has_cycle(head):
        raise ValueError("Cycle detected in linked list")

    out: list[Any] = []
    curr: ListNode | None = head
    while curr is not None:
        if len(out) >= max_nodes:
            raise ValueError(f"Linked list exceeded max_nodes={max_nodes}")
        out.append(curr.val)
        curr = curr.next
    return out


def list_to_tree(values: Sequence[Any | None]) -> TreeNode | None:
    """Build a binary tree iteratively from LeetCode level-order representation."""
    if not values or values[0] is None:
        return None

    root = TreeNode(values[0])
    queue: deque[TreeNode] = deque([root])
    idx = 1
    n = len(values)
    while queue and idx < n:
        node = queue.popleft()
        left_val = values[idx]
        idx += 1
        if left_val is not None:
            node.left = TreeNode(left_val)
            queue.append(node.left)
        if idx < n:
            right_val = values[idx]
            idx += 1
            if right_val is not None:
                node.right = TreeNode(right_val)
                queue.append(node.right)
    return root


def tree_to_list(root: TreeNode | None) -> list[Any | None]:
    """Convert a binary tree iteratively to LeetCode level-order list."""
    if root is None:
        return []

    out: list[Any | None] = []
    seen: set[int] = set()
    queue: deque[TreeNode | None] = deque([root])
    while queue:
        node = queue.popleft()
        if node is None:
            out.append(None)
            continue
        obj_id = id(node)
        if obj_id in seen:
            raise ValueError("Cycle detected in binary tree")
        seen.add(obj_id)
        out.append(node.val)
        queue.append(node.left)
        queue.append(node.right)

    while out and out[-1] is None:
        out.pop()
    return out


def _node_kind(obj: Any) -> str | None:
    if isinstance(
        obj,
        (int, float, str, bool, bytes, type(None), list, tuple, dict, set, frozenset, deque, type),
    ):
        return None
    if isinstance(obj, TreeNode):
        return "tree"
    if isinstance(obj, GraphNode):
        return "graph"
    if isinstance(obj, ListNode):
        return "list"
    if hasattr(obj, "val"):
        if hasattr(obj, "left") and hasattr(obj, "right"):
            return "tree"
        if hasattr(obj, "neighbors"):
            return "graph"
        if hasattr(obj, "next"):
            return "list"
    return None


def _store_cloned(kind: int, target: Any, key: Any, value: Any) -> None:
    if kind == _STORE_LIST:
        target[key] = value
    elif kind == _STORE_ATTR:
        setattr(target, key, value)
    elif kind == _STORE_SET:
        target.add(value)
    elif kind == _STORE_DEQUE:
        target.append(value)


def _iter_slots(cls: type) -> list[str]:
    slots: list[str] = []
    for base in cls.__mro__:
        raw = base.__dict__.get("__slots__")
        if not raw:
            continue
        if isinstance(raw, str):
            slots.append(raw)
        else:
            slots.extend(raw)
    return slots


def _collect_instance_attrs(obj: Any) -> list[str]:
    attrs: list[str] = []
    seen: set[str] = set()
    if hasattr(obj, "__dict__"):
        for k in obj.__dict__:
            if k not in seen:
                seen.add(k)
                attrs.append(k)
    for slot in _iter_slots(type(obj)):
        if slot in ("__dict__", "__weakref__"):
            continue
        if slot not in seen and hasattr(obj, slot):
            seen.add(slot)
            attrs.append(slot)
    return attrs


def clone_value(val: Any) -> Any:
    """Iteratively and cycle-safely clone values without hitting RecursionError."""
    if type(val) in _PRIMITIVE_TYPES:
        return val

    memo: dict[int, Any] = {}
    root_holder: list[Any] = [None]
    stack: list[tuple[Any, ...]] = [(_TASK_CLONE, val, _STORE_LIST, root_holder, 0)]

    while stack:
        task = stack.pop()
        op = task[0]

        if op == _TASK_FINALIZE_TUPLE:
            _, src_id, buf, kind, target, key = task
            tup = tuple(buf)
            memo[src_id] = tup
            _store_cloned(kind, target, key, tup)
            continue

        if op == _TASK_FINALIZE_FROZENSET:
            _, src_id, buf, kind, target, key = task
            fset = frozenset(buf)
            memo[src_id] = fset
            _store_cloned(kind, target, key, fset)
            continue

        if op == _TASK_SET_DICT_ENTRY:
            _, dst_dict, key_holder, val_holder = task
            dst_dict[key_holder[0]] = val_holder[0]
            continue

        _, src, kind, target, key = task
        src_type = type(src)
        if src_type in _PRIMITIVE_TYPES:
            _store_cloned(kind, target, key, src)
            continue

        src_id = id(src)
        if src_id in memo:
            _store_cloned(kind, target, key, memo[src_id])
            continue

        if src_type is list:
            n = len(src)
            dst_list: list[Any] = [None] * n
            memo[src_id] = dst_list
            _store_cloned(kind, target, key, dst_list)
            for i in range(n - 1, -1, -1):
                item = src[i]
                if type(item) in _PRIMITIVE_TYPES:
                    dst_list[i] = item
                else:
                    stack.append((_TASK_CLONE, item, _STORE_LIST, dst_list, i))
            continue

        if src_type is tuple:
            n = len(src)
            if n == 0:
                memo[src_id] = ()
                _store_cloned(kind, target, key, ())
                continue
            all_prim = True
            for item in src:
                if type(item) not in _PRIMITIVE_TYPES:
                    all_prim = False
                    break
            if all_prim:
                dst_tup = tuple(src)
                memo[src_id] = dst_tup
                _store_cloned(kind, target, key, dst_tup)
                continue
            buf = [None] * n
            stack.append((_TASK_FINALIZE_TUPLE, src_id, buf, kind, target, key))
            for i in range(n - 1, -1, -1):
                item = src[i]
                if type(item) in _PRIMITIVE_TYPES:
                    buf[i] = item
                else:
                    stack.append((_TASK_CLONE, item, _STORE_LIST, buf, i))
            continue

        if src_type is deque:
            dst_dq: deque[Any] = deque(maxlen=src.maxlen)
            memo[src_id] = dst_dq
            _store_cloned(kind, target, key, dst_dq)
            if all(type(item) in _PRIMITIVE_TYPES for item in src):
                dst_dq.extend(src)
            else:
                for item in reversed(src):
                    stack.append((_TASK_CLONE, item, _STORE_DEQUE, dst_dq, None))
            continue

        if src_type is dict:
            dst_dict: dict[Any, Any] = {}
            memo[src_id] = dst_dict
            _store_cloned(kind, target, key, dst_dict)
            for k, v in src.items():
                if type(k) in _PRIMITIVE_TYPES:
                    if type(v) in _PRIMITIVE_TYPES:
                        dst_dict[k] = v
                    else:
                        stack.append((_TASK_CLONE, v, _STORE_LIST, dst_dict, k))
                else:
                    k_holder = [None]
                    v_holder = [None]
                    stack.append((_TASK_SET_DICT_ENTRY, dst_dict, k_holder, v_holder))
                    stack.append((_TASK_CLONE, v, _STORE_LIST, v_holder, 0))
                    stack.append((_TASK_CLONE, k, _STORE_LIST, k_holder, 0))
            continue

        if src_type is set:
            dst_set: set[Any] = set()
            memo[src_id] = dst_set
            _store_cloned(kind, target, key, dst_set)
            for item in src:
                if type(item) in _PRIMITIVE_TYPES:
                    dst_set.add(item)
                else:
                    stack.append((_TASK_CLONE, item, _STORE_SET, dst_set, None))
            continue

        if src_type is frozenset:
            n = len(src)
            if n == 0:
                memo[src_id] = frozenset()
                _store_cloned(kind, target, key, frozenset())
                continue
            if all(type(item) in _PRIMITIVE_TYPES for item in src):
                dst_fset = frozenset(src)
                memo[src_id] = dst_fset
                _store_cloned(kind, target, key, dst_fset)
                continue
            buf = [None] * n
            stack.append((_TASK_FINALIZE_FROZENSET, src_id, buf, kind, target, key))
            for i, item in enumerate(src):
                if type(item) in _PRIMITIVE_TYPES:
                    buf[i] = item
                else:
                    stack.append((_TASK_CLONE, item, _STORE_LIST, buf, i))
            continue

        node_kind = _node_kind(src)
        if node_kind is not None or hasattr(src, "__dict__") or _iter_slots(src_type):
            if not isinstance(src, type) and (
                node_kind is not None
                or src_type.__module__ != "builtins"
            ):
                dst_obj = src_type.__new__(src_type)
                memo[src_id] = dst_obj
                _store_cloned(kind, target, key, dst_obj)

                attr_names = _collect_instance_attrs(src)
                for attr in reversed(attr_names):
                    attr_val = getattr(src, attr)
                    if type(attr_val) in _PRIMITIVE_TYPES:
                        setattr(dst_obj, attr, attr_val)
                    else:
                        stack.append(
                            (_TASK_CLONE, attr_val, _STORE_ATTR, dst_obj, attr)
                        )
                continue

        cloned_fallback = copy.deepcopy(src, memo)
        memo[src_id] = cloned_fallback
        _store_cloned(kind, target, key, cloned_fallback)

    return root_holder[0]


def _primitives_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, float) or isinstance(b, float):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
        return False
    if isinstance(a, (int, str, bytes, type(None))) and isinstance(
        b, (int, str, bytes, type(None))
    ):
        if isinstance(a, int) and isinstance(b, int):
            return a == b
        return type(a) is type(b) and a == b
    return False


def _canonicalize_hashable(val: Any) -> Any:
    """Iteratively wrap hashable keys/elements so bool never collides with int/float."""
    t = type(val)
    if t is bool:
        return (bool, val)
    if t is int:
        return ("num", val)
    if t is float:
        if math.isnan(val):
            return (float, "nan", id(val))
        return ("num", val)
    if t in (str, bytes, type(None)):
        return (t, val)

    if t not in (tuple, frozenset):
        if isinstance(val, bool):
            return (bool, val)
        if isinstance(val, int):
            return ("num", val)
        if isinstance(val, float):
            if math.isnan(val):
                return (float, "nan", id(val))
            return ("num", val)
        return (t, val)

    out_holder: list[Any] = [None]
    work: list[tuple[Any, ...]] = [(0, val, out_holder, 0)]
    while work:
        step = work.pop()
        op = step[0]
        if op == 1:
            _, container_type, buf, parent_buf, parent_idx = step
            if container_type is tuple:
                parent_buf[parent_idx] = (tuple, tuple(buf))
            else:
                parent_buf[parent_idx] = (frozenset, frozenset(buf))
            continue

        _, item, target_buf, target_idx = step
        it = type(item)
        if it is bool:
            target_buf[target_idx] = (bool, item)
        elif it is int:
            target_buf[target_idx] = ("num", item)
        elif it is float:
            target_buf[target_idx] = (
                (float, "nan", id(item)) if math.isnan(item) else ("num", item)
            )
        elif it in (str, bytes, type(None)):
            target_buf[target_idx] = (it, item)
        elif it is tuple or it is frozenset:
            buf = [None] * len(item)
            work.append((1, it, buf, target_buf, target_idx))
            for idx, sub in enumerate(item):
                work.append((0, sub, buf, idx))
        elif isinstance(item, bool):
            target_buf[target_idx] = (bool, item)
        elif isinstance(item, int):
            target_buf[target_idx] = ("num", item)
        elif isinstance(item, float):
            target_buf[target_idx] = (
                (float, "nan", id(item)) if math.isnan(item) else ("num", item)
            )
        else:
            target_buf[target_idx] = (it, item)

    return out_holder[0]


def values_equal(a: Any, b: Any) -> bool:
    """Iterative structural equality with float tolerance and cycle isomorphism."""
    outer_stack: list[tuple[Any, ...]] = [(_CMP_PAIR, a, b)]
    anc_a: dict[int, int] = {}
    anc_b: dict[int, int] = {}
    depth = 0

    while outer_stack:
        frame = outer_stack.pop()
        if frame[0] == _CMP_POP_ANCESTOR:
            _, id_a, id_b = frame
            del anc_a[id_a]
            del anc_b[id_b]
            depth -= 1
            continue

        _, cur_a, cur_b = frame

        if isinstance(cur_a, float) and math.isnan(cur_a):
            return False
        if isinstance(cur_b, float) and math.isnan(cur_b):
            return False
        if cur_a is cur_b:
            continue

        if isinstance(
            cur_a, (int, float, str, bool, bytes, type(None))
        ) or isinstance(cur_b, (int, float, str, bool, bytes, type(None))):
            if not _primitives_equal(cur_a, cur_b):
                return False
            continue

        if (
            (isinstance(cur_a, list) and isinstance(cur_b, list))
            or (isinstance(cur_a, deque) and isinstance(cur_b, deque))
            or (isinstance(cur_a, tuple) and isinstance(cur_b, tuple))
        ):
            if len(cur_a) != len(cur_b):
                return False
            if len(cur_a) == 0:
                continue

            ida = id(cur_a)
            idb = id(cur_b)
            da = anc_a.get(ida)
            db = anc_b.get(idb)
            if da is not None or db is not None:
                if da != db:
                    return False
                continue

            anc_a[ida] = depth
            anc_b[idb] = depth
            depth += 1
            outer_stack.append((_CMP_POP_ANCESTOR, ida, idb))
            for i in range(len(cur_a) - 1, -1, -1):
                ea = cur_a[i]
                eb = cur_b[i]
                if type(ea) in _PRIMITIVE_TYPES and type(eb) in _PRIMITIVE_TYPES:
                    if not _primitives_equal(ea, eb):
                        return False
                else:
                    outer_stack.append((_CMP_PAIR, ea, eb))
            continue

        if isinstance(cur_a, dict) and isinstance(cur_b, dict):
            if len(cur_a) != len(cur_b):
                return False
            if len(cur_a) == 0:
                continue

            ida = id(cur_a)
            idb = id(cur_b)
            da = anc_a.get(ida)
            db = anc_b.get(idb)
            if da is not None or db is not None:
                if da != db:
                    return False
                continue

            canon_a = {_canonicalize_hashable(k): k for k in cur_a}
            canon_b = {_canonicalize_hashable(k): k for k in cur_b}
            if canon_a.keys() != canon_b.keys():
                return False

            anc_a[ida] = depth
            anc_b[idb] = depth
            depth += 1
            outer_stack.append((_CMP_POP_ANCESTOR, ida, idb))
            for ck, orig_ka in canon_a.items():
                orig_kb = canon_b[ck]
                va = cur_a[orig_ka]
                vb = cur_b[orig_kb]
                if type(va) in _PRIMITIVE_TYPES and type(vb) in _PRIMITIVE_TYPES:
                    if not _primitives_equal(va, vb):
                        return False
                else:
                    outer_stack.append((_CMP_PAIR, va, vb))
            continue

        if (isinstance(cur_a, set) and isinstance(cur_b, set)) or (
            isinstance(cur_a, frozenset) and isinstance(cur_b, frozenset)
        ):
            if len(cur_a) != len(cur_b):
                return False
            canon_set_a = {_canonicalize_hashable(x) for x in cur_a}
            canon_set_b = {_canonicalize_hashable(x) for x in cur_b}
            if canon_set_a != canon_set_b:
                return False
            continue

        kind_a = _node_kind(cur_a)
        kind_b = _node_kind(cur_b)
        if kind_a is not None or kind_b is not None:
            if kind_a != kind_b:
                return False

            visited_a: dict[int, int] = {}
            visited_b: dict[int, int] = {}
            step_idx = 0
            g_stack: list[tuple[Any, Any]] = [(cur_a, cur_b)]

            while g_stack:
                na, nb = g_stack.pop()
                if na is None and nb is None:
                    continue
                if na is None or nb is None:
                    return False
                if _node_kind(na) != kind_a or _node_kind(nb) != kind_a:
                    return False

                ida = id(na)
                idb = id(nb)
                step_a = visited_a.get(ida)
                step_b = visited_b.get(idb)
                if step_a is not None or step_b is not None:
                    if step_a != step_b:
                        return False
                    continue

                visited_a[ida] = step_idx
                visited_b[idb] = step_idx
                step_idx += 1

                va = na.val
                vb = nb.val
                if type(va) in _PRIMITIVE_TYPES and type(vb) in _PRIMITIVE_TYPES:
                    if not _primitives_equal(va, vb):
                        return False
                else:
                    outer_stack.append((_CMP_PAIR, va, vb))

                if kind_a == "list":
                    g_stack.append((na.next, nb.next))
                elif kind_a == "tree":
                    g_stack.append((na.right, nb.right))
                    g_stack.append((na.left, nb.left))
                else:  # "graph"
                    na_nbrs = na.neighbors if na.neighbors is not None else ()
                    nb_nbrs = nb.neighbors if nb.neighbors is not None else ()
                    if len(na_nbrs) != len(nb_nbrs):
                        return False
                    for i in range(len(na_nbrs) - 1, -1, -1):
                        g_stack.append((na_nbrs[i], nb_nbrs[i]))
            continue

        if type(cur_a) is not type(cur_b):
            return False
        if cur_a != cur_b:
            return False

    return True


def _truncate_repr(s: str, max_len: int) -> str:
    if len(s) <= max_len:
        return s
    if max_len <= 3:
        return s[:max_len]
    return s[: max_len - 3] + "..."


def _safe_repr_impl(
    val: Any,
    max_len: int,
    active_ids: set[int],
    depth: int,
) -> str:
    if max_len <= 0:
        return ""

    if type(val) in _PRIMITIVE_TYPES:
        return _truncate_repr(repr(val), max_len)

    if depth > 24:
        return _truncate_repr("...", max_len)

    obj_id = id(val)
    node_kind = _node_kind(val)

    if obj_id in active_ids:
        if isinstance(val, list):
            return "[...]"
        if isinstance(val, tuple):
            return "(...)"
        if isinstance(val, deque):
            return "deque([...])"
        if isinstance(val, dict):
            return "{...}"
        return "<cycle>"

    budget = max_len + 24
    active_ids.add(obj_id)
    try:
        if node_kind == "list":
            parts: list[str] = []
            seen: dict[int, int] = {}
            curr = val
            total_len = 12
            while curr is not None and total_len < budget:
                cid = id(curr)
                if cid in seen:
                    parts.append(f"<cycle@{seen[cid]}>")
                    break
                seen[cid] = len(parts)
                active_ids.add(cid)
                try:
                    item_s = _safe_repr_impl(
                        curr.val,
                        max_len=min(30, max_len),
                        active_ids=active_ids,
                        depth=depth + 1,
                    )
                finally:
                    if cid != obj_id:
                        active_ids.discard(cid)
                parts.append(item_s)
                total_len += len(item_s) + 2
                curr = curr.next
            else:
                if curr is not None:
                    parts.append("...")
            return _truncate_repr(f"ListNode([{', '.join(parts)}])", max_len)

        if node_kind == "tree":
            parts = []
            seen_ids: set[int] = set()
            queue: deque[Any] = deque([val])
            total_len = 12
            while queue and total_len < budget and len(parts) < 31:
                node = queue.popleft()
                if node is None:
                    parts.append("None")
                    total_len += 6
                    continue
                nid = id(node)
                if nid in seen_ids:
                    parts.append("<cycle>")
                    total_len += 9
                    continue
                seen_ids.add(nid)
                active_ids.add(nid)
                try:
                    item_s = _safe_repr_impl(
                        node.val,
                        max_len=min(30, max_len),
                        active_ids=active_ids,
                        depth=depth + 1,
                    )
                finally:
                    if nid != obj_id:
                        active_ids.discard(nid)
                parts.append(item_s)
                total_len += len(item_s) + 2
                queue.append(node.left)
                queue.append(node.right)
            while parts and parts[-1] == "None":
                parts.pop()
            if queue:
                parts.append("...")
            return _truncate_repr(f"TreeNode([{', '.join(parts)}])", max_len)

        if node_kind == "graph":
            parts = []
            seen_ids = {obj_id}
            g_queue: deque[Any] = deque([val])
            total_len = 12
            while g_queue and total_len < budget and len(parts) < 16:
                node = g_queue.popleft()
                nid = id(node)
                nbrs = node.neighbors if node.neighbors is not None else ()
                nbr_parts: list[str] = []
                active_ids.add(nid)
                try:
                    node_val_s = _safe_repr_impl(
                        node.val,
                        max_len=min(16, max_len),
                        active_ids=active_ids,
                        depth=depth + 1,
                    )
                    for nbr in nbrs[:8]:
                        nbr_parts.append(
                            _safe_repr_impl(
                                nbr.val,
                                max_len=min(16, max_len),
                                active_ids=active_ids,
                                depth=depth + 1,
                            )
                        )
                        if id(nbr) not in seen_ids:
                            seen_ids.add(id(nbr))
                            g_queue.append(nbr)
                finally:
                    if nid != obj_id:
                        active_ids.discard(nid)
                if len(nbrs) > 8:
                    nbr_parts.append("...")
                entry = f"{node_val_s}->[{', '.join(nbr_parts)}]"
                parts.append(entry)
                total_len += len(entry) + 2
            if g_queue:
                parts.append("...")
            return _truncate_repr(f"GraphNode({', '.join(parts)})", max_len)

        if isinstance(val, (list, tuple, deque)):
            open_ch, close_ch = (
                ("[", "]")
                if isinstance(val, list)
                else (("(", ")") if isinstance(val, tuple) else ("deque([", "])"))
            )
            parts = []
            total_len = len(open_ch) + len(close_ch)
            for idx, item in enumerate(val):
                if total_len >= budget or idx >= 20:
                    parts.append("...")
                    break
                item_s = _safe_repr_impl(
                    item,
                    max_len=min(40, max_len),
                    active_ids=active_ids,
                    depth=depth + 1,
                )
                parts.append(item_s)
                total_len += len(item_s) + 2
            if isinstance(val, tuple) and len(val) == 1:
                return _truncate_repr(f"({parts[0]},)", max_len)
            return _truncate_repr(f"{open_ch}{', '.join(parts)}{close_ch}", max_len)

        if isinstance(val, dict):
            parts = []
            total_len = 2
            for idx, (k, v) in enumerate(val.items()):
                if total_len >= budget or idx >= 15:
                    parts.append("...")
                    break
                ks = _safe_repr_impl(
                    k,
                    max_len=min(24, max_len),
                    active_ids=active_ids,
                    depth=depth + 1,
                )
                vs = _safe_repr_impl(
                    v,
                    max_len=min(32, max_len),
                    active_ids=active_ids,
                    depth=depth + 1,
                )
                entry = f"{ks}: {vs}"
                parts.append(entry)
                total_len += len(entry) + 2
            return _truncate_repr("{" + ", ".join(parts) + "}", max_len)

        if isinstance(val, (set, frozenset)):
            parts = []
            total_len = 4
            for idx, item in enumerate(val):
                if total_len >= budget or idx >= 20:
                    parts.append("...")
                    break
                item_s = _safe_repr_impl(
                    item,
                    max_len=min(24, max_len),
                    active_ids=active_ids,
                    depth=depth + 1,
                )
                parts.append(item_s)
                total_len += len(item_s) + 2
            body = "{" + ", ".join(parts) + "}" if parts else "set()"
            if isinstance(val, frozenset):
                body = f"frozenset({body})" if parts else "frozenset()"
            return _truncate_repr(body, max_len)

        try:
            text = repr(val)
        except Exception as exc:
            text = f"<{type(val).__name__} repr failed: {exc}>"
        return _truncate_repr(text, max_len)
    finally:
        active_ids.discard(obj_id)


def safe_repr(val: Any, max_len: int = 120) -> str:
    """Return a cycle-safe, bounded-length string representation."""
    return _safe_repr_impl(val, max_len=max_len, active_ids=set(), depth=0)
