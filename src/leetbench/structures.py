from __future__ import annotations

import copy
from enum import Enum
import math
from collections import deque
from typing import Any, Sequence

_PRIMITIVE_TYPES = frozenset((int, float, str, bool, bytes, type(None)))
_NON_PLAIN_BASES = (
    int,
    float,
    str,
    bytes,
    bytearray,
    complex,
    list,
    tuple,
    dict,
    set,
    frozenset,
    deque,
    Enum,
)

_STORE_LIST = 0
_STORE_ATTR = 1
_STORE_SET = 2
_STORE_DEQUE_SLOT = 3
_STORE_TUPLE_SLOT = 4
_STORE_DICT_SLOT = 5
_STORE_FROZENSET_SLOT = 6

_TASK_CLONE = 0

_CMP_PAIR = 0
_CMP_POP_ANCESTOR = 1
_CMP_POP_NODE_GROUP = 2
_HAS_NAN = object()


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
    pending_tuples: dict[int, list[Any]] = {}
    pending_deques: dict[int, list[Any]] = {}
    pending_frozensets: dict[int, list[Any]] = {}
    pending_dict_entries: dict[int, list[Any]] = {}

    def _deliver(
        dst_kind: int,
        dst_target: Any,
        dst_key: Any,
        value: Any,
    ) -> None:
        ready: list[tuple[int, Any, Any, Any]] = [
            (dst_kind, dst_target, dst_key, value)
        ]
        while ready:
            rk, rt, rkey, rv = ready.pop()
            if rk == _STORE_TUPLE_SLOT:
                entry = pending_tuples[rt]
                entry[0][rkey] = rv
                entry[1] -= 1
                if entry[1] == 0:
                    buf, _, waiters = pending_tuples.pop(rt)
                    tup = tuple(buf)
                    memo[rt] = tup
                    for wk, wt, wkey in waiters:
                        ready.append((wk, wt, wkey, tup))
            elif rk == _STORE_DEQUE_SLOT:
                entry = pending_deques[rt]
                entry[1][rkey] = rv
                entry[2] -= 1
                if entry[2] == 0:
                    dst_dq_done, buf, _ = pending_deques.pop(rt)
                    dst_dq_done.extend(buf)
            elif rk == _STORE_FROZENSET_SLOT:
                entry = pending_frozensets[rt]
                entry[0][rkey] = rv
                entry[1] -= 1
                if entry[1] == 0:
                    buf, _, waiters = pending_frozensets.pop(rt)
                    fset = frozenset(buf)
                    memo[rt] = fset
                    for wk, wt, wkey in waiters:
                        ready.append((wk, wt, wkey, fset))
            elif rk == _STORE_DICT_SLOT:
                entry = pending_dict_entries[rt]
                entry[rkey] = rv
                entry[2] -= 1
                if entry[2] == 0:
                    kv, vv, _, dst_d = pending_dict_entries.pop(rt)
                    dst_d[kv] = vv
            else:
                _store_cloned(rk, rt, rkey, rv)

    while stack:
        task = stack.pop()
        op = task[0]

        _, src, kind, target, key = task
        src_type = type(src)
        if src_type in _PRIMITIVE_TYPES:
            _deliver(kind, target, key, src)
            continue

        src_id = id(src)
        if src_id in memo:
            _deliver(kind, target, key, memo[src_id])
            continue

        if src_id in pending_tuples:
            pending_tuples[src_id][2].append((kind, target, key))
            continue

        if src_id in pending_frozensets:
            pending_frozensets[src_id][2].append((kind, target, key))
            continue

        if src_type is list:
            if set(map(type, src)) <= _PRIMITIVE_TYPES:
                dst_list = list(src)
                memo[src_id] = dst_list
                _deliver(kind, target, key, dst_list)
                continue
            n = len(src)
            dst_list = [None] * n
            memo[src_id] = dst_list
            _deliver(kind, target, key, dst_list)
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
                _deliver(kind, target, key, ())
                continue
            if set(map(type, src)) <= _PRIMITIVE_TYPES:
                dst_tup = tuple(src)
                memo[src_id] = dst_tup
                _deliver(kind, target, key, dst_tup)
                continue
            buf = [None] * n
            rem = n
            for i in range(n - 1, -1, -1):
                item = src[i]
                if type(item) in _PRIMITIVE_TYPES:
                    buf[i] = item
                    rem -= 1
                else:
                    stack.append((_TASK_CLONE, item, _STORE_TUPLE_SLOT, src_id, i))
            pending_tuples[src_id] = [buf, rem, [(kind, target, key)]]
            continue

        if src_type is deque:
            dst_dq: deque[Any] = deque(maxlen=src.maxlen)
            memo[src_id] = dst_dq
            _deliver(kind, target, key, dst_dq)
            if not src:
                continue
            items = list(src)
            if all(type(item) in _PRIMITIVE_TYPES for item in items):
                dst_dq.extend(items)
            else:
                n = len(items)
                buf = [None] * n
                rem = n
                for i in range(n - 1, -1, -1):
                    item = items[i]
                    if type(item) in _PRIMITIVE_TYPES:
                        buf[i] = item
                        rem -= 1
                    else:
                        stack.append((_TASK_CLONE, item, _STORE_DEQUE_SLOT, src_id, i))
                pending_deques[src_id] = [dst_dq, buf, rem]
            continue

        if src_type is dict:
            if set(map(type, src)) <= _PRIMITIVE_TYPES and set(
                map(type, src.values())
            ) <= _PRIMITIVE_TYPES:
                dst_dict = dict(src)
                memo[src_id] = dst_dict
                _deliver(kind, target, key, dst_dict)
                continue
            dst_dict = {}
            memo[src_id] = dst_dict
            _deliver(kind, target, key, dst_dict)
            for k, v in src.items():
                if type(k) in _PRIMITIVE_TYPES:
                    if type(v) in _PRIMITIVE_TYPES:
                        dst_dict[k] = v
                    else:
                        stack.append((_TASK_CLONE, v, _STORE_LIST, dst_dict, k))
                elif type(v) in _PRIMITIVE_TYPES:
                    entry = [None, v, 1, dst_dict]
                    did = id(entry)
                    pending_dict_entries[did] = entry
                    stack.append((_TASK_CLONE, k, _STORE_DICT_SLOT, did, 0))
                else:
                    entry = [None, None, 2, dst_dict]
                    did = id(entry)
                    pending_dict_entries[did] = entry
                    stack.append((_TASK_CLONE, v, _STORE_DICT_SLOT, did, 1))
                    stack.append((_TASK_CLONE, k, _STORE_DICT_SLOT, did, 0))
            continue

        if src_type is set:
            dst_set: set[Any] = set()
            memo[src_id] = dst_set
            _deliver(kind, target, key, dst_set)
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
                _deliver(kind, target, key, frozenset())
                continue
            if all(type(item) in _PRIMITIVE_TYPES for item in src):
                dst_fset = frozenset(src)
                memo[src_id] = dst_fset
                _deliver(kind, target, key, dst_fset)
                continue
            buf = [None] * n
            rem = n
            for i, item in enumerate(src):
                if type(item) in _PRIMITIVE_TYPES:
                    buf[i] = item
                    rem -= 1
                else:
                    stack.append(
                        (_TASK_CLONE, item, _STORE_FROZENSET_SLOT, src_id, i)
                    )
            pending_frozensets[src_id] = [buf, rem, [(kind, target, key)]]
            continue

        node_kind = _node_kind(src)
        if (
            not isinstance(src, type)
            and not isinstance(src, _NON_PLAIN_BASES)
            and (
                node_kind is not None
                or (
                    src_type.__module__ != "builtins"
                    and (hasattr(src, "__dict__") or _iter_slots(src_type))
                    and src_type.__new__ is object.__new__
                )
            )
        ):
            dst_obj = src_type.__new__(src_type)
            memo[src_id] = dst_obj
            _deliver(kind, target, key, dst_obj)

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

        # deepcopy preserves subtypes like NamedTuple (type(src) is not tuple);
        # values_equal treats them as plain tuples via isinstance.
        cloned_fallback = copy.deepcopy(src, memo)
        memo[src_id] = cloned_fallback
        _deliver(kind, target, key, cloned_fallback)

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
    """Iteratively wrap hashable keys/elements so bool never collides with int/float.

    Returns _HAS_NAN when the value contains a float NaN so callers match IEEE-754
    NaN != NaN semantics consistently across lists, dicts, sets, and frozensets.
    """
    t = type(val)
    if t is bool:
        return (bool, val)
    if t is int:
        return ("num", val)
    if t is float:
        if math.isnan(val):
            return _HAS_NAN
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
                return _HAS_NAN
            return ("num", val)
        if _contains_nan(val):
            return _HAS_NAN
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
            if math.isnan(item):
                return _HAS_NAN
            target_buf[target_idx] = ("num", item)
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
            if math.isnan(item):
                return _HAS_NAN
            target_buf[target_idx] = ("num", item)
        else:
            if _contains_nan(item):
                return _HAS_NAN
            target_buf[target_idx] = (it, item)

    return out_holder[0]


def _contains_nan(val: Any) -> bool:
    """Cycle-safe scan for a float NaN reachable from val."""
    seen: set[int] = set()
    stack: list[Any] = [val]
    while stack:
        cur = stack.pop()
        if isinstance(cur, float):
            if math.isnan(cur):
                return True
            continue
        if isinstance(cur, complex):
            if math.isnan(cur.real) or math.isnan(cur.imag):
                return True
            continue
        if isinstance(cur, dict):
            oid = id(cur)
            if oid in seen:
                continue
            seen.add(oid)
            stack.extend(cur.keys())
            stack.extend(cur.values())
            continue
        if isinstance(cur, (list, tuple, set, frozenset, deque)):
            oid = id(cur)
            if oid in seen:
                continue
            seen.add(oid)
            stack.extend(cur)
            continue
        if type(cur) in _PRIMITIVE_TYPES:
            continue
        oid = id(cur)
        if oid in seen:
            continue
        seen.add(oid)
        attrs = getattr(cur, "__dict__", None)
        if isinstance(attrs, dict):
            stack.extend(attrs.values())
        for slot in _iter_slots(type(cur)):
            if slot in ("__dict__", "__weakref__"):
                continue
            try:
                if hasattr(cur, slot):
                    stack.append(getattr(cur, slot))
            except Exception:
                continue
    return False


def values_equal(a: Any, b: Any) -> bool:
    """Iterative structural equality with float tolerance and cycle isomorphism."""
    outer_stack: list[tuple[Any, ...]] = [(_CMP_PAIR, a, b)]
    anc_a: dict[int, tuple[int, int]] = {}
    anc_b: dict[int, tuple[int, int]] = {}
    depth = 0

    while outer_stack:
        frame = outer_stack.pop()
        if frame[0] == _CMP_POP_ANCESTOR:
            _, id_a, id_b = frame
            del anc_a[id_a]
            del anc_b[id_b]
            depth -= 1
            continue
        if frame[0] == _CMP_POP_NODE_GROUP:
            _, ids_a, ids_b = frame
            for oid in ids_a:
                anc_a.pop(oid, None)
            for oid in ids_b:
                anc_b.pop(oid, None)
            depth -= 1
            continue

        _, cur_a, cur_b = frame

        if isinstance(cur_a, float) and math.isnan(cur_a):
            return False
        if isinstance(cur_b, float) and math.isnan(cur_b):
            return False
        if cur_a is cur_b:
            if type(cur_a) in _PRIMITIVE_TYPES:
                continue
            if _contains_nan(cur_a):
                return False
            if isinstance(
                cur_a, (list, tuple, dict, set, frozenset, deque)
            ) or _node_kind(cur_a) is not None:
                # Fall through so a contained NaN is seen (NaN != NaN even
                # for the identical container); ancestors stop cycles.
                pass
            else:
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

            anc_a[ida] = (depth, 0)
            anc_b[idb] = (depth, 0)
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

            canon_a: dict[Any, Any] = {}
            for k in cur_a:
                ck = _canonicalize_hashable(k)
                if ck is _HAS_NAN:
                    return False
                canon_a[ck] = k
            canon_b: dict[Any, Any] = {}
            for k in cur_b:
                ck = _canonicalize_hashable(k)
                if ck is _HAS_NAN:
                    return False
                canon_b[ck] = k
            if canon_a.keys() != canon_b.keys():
                return False

            anc_a[ida] = (depth, 0)
            anc_b[idb] = (depth, 0)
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

        if isinstance(cur_a, (set, frozenset)) and isinstance(
            cur_b, (set, frozenset)
        ):
            if len(cur_a) != len(cur_b):
                return False
            canon_set_a: set[Any] = set()
            for x in cur_a:
                cx = _canonicalize_hashable(x)
                if cx is _HAS_NAN:
                    return False
                canon_set_a.add(cx)
            canon_set_b: set[Any] = set()
            for x in cur_b:
                cx = _canonicalize_hashable(x)
                if cx is _HAS_NAN:
                    return False
                canon_set_b.add(cx)
            if canon_set_a != canon_set_b:
                return False
            continue

        kind_a = _node_kind(cur_a)
        kind_b = _node_kind(cur_b)
        if kind_a is not None or kind_b is not None:
            if kind_a != kind_b:
                return False

            root_da = anc_a.get(id(cur_a))
            root_db = anc_b.get(id(cur_b))
            if root_da is not None or root_db is not None:
                if root_da != root_db:
                    return False
                continue

            group_depth = depth
            depth += 1
            group_ids_a: list[int] = []
            group_ids_b: list[int] = []
            deferred_vals: list[tuple[Any, Any]] = []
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
                step_a = anc_a.get(ida)
                step_b = anc_b.get(idb)
                if step_a is not None or step_b is not None:
                    if step_a != step_b:
                        return False
                    continue

                tag = (group_depth, step_idx)
                anc_a[ida] = tag
                anc_b[idb] = tag
                group_ids_a.append(ida)
                group_ids_b.append(idb)
                step_idx += 1

                va = na.val
                vb = nb.val
                if type(va) in _PRIMITIVE_TYPES and type(vb) in _PRIMITIVE_TYPES:
                    if not _primitives_equal(va, vb):
                        return False
                else:
                    deferred_vals.append((va, vb))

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

            outer_stack.append((_CMP_POP_NODE_GROUP, group_ids_a, group_ids_b))
            for va, vb in reversed(deferred_vals):
                outer_stack.append((_CMP_PAIR, va, vb))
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
