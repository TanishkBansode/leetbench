from __future__ import annotations

import bisect
import math
from collections import Counter, deque
from typing import Any

from leetbench.structures import (
    ListNode,
    TreeNode,
    _HAS_NAN,
    _node_kind,
    linked_list_has_cycle,
    linked_list_to_list,
)


def is_strict_int(val: Any) -> bool:
    """Return True iff val is an int and not a bool."""
    return isinstance(val, int) and not isinstance(val, bool)


def is_int_list(val: Any) -> bool:
    """Return True iff val is a list of strict ints (never bools)."""
    return isinstance(val, list) and all(is_strict_int(x) for x in val)


def _is_ascii_letter(ch: str) -> bool:
    return ("a" <= ch <= "z") or ("A" <= ch <= "Z")


def _canon_key(val: Any) -> Any:
    """Iteratively convert arbitrary values into sortable, hashable canonical keys."""
    root_holder: list[Any] = [None]
    stack: list[tuple[Any, ...]] = [(0, val, root_holder, 0)]
    active_depth: dict[int, tuple[int, int]] = {}
    depth = 0

    while stack:
        frame = stack.pop()
        op = frame[0]
        if op == 1:
            _, obj_id, tag, buf, dst, idx = frame
            active_depth.pop(obj_id, None)
            depth -= 1
            if tag in ("8_dict", "8_set"):
                dst[idx] = (tag, tuple(sorted(buf)))
            else:
                dst[idx] = (tag, tuple(buf))
            continue
        if op == 2:
            _, pair_buf, dst, idx = frame
            dst[idx] = ("pair", pair_buf[0], pair_buf[1])
            continue
        if op == 3:
            _, obj_id, kind_tag, buf, dst, idx = frame
            active_depth.pop(obj_id, None)
            depth -= 1
            dst[idx] = (kind_tag, tuple(buf))
            continue
        if op == 4:
            _, chain_ids, cycle_ref, vals_buf, dst, idx = frame
            for cid in chain_ids:
                active_depth.pop(cid, None)
            depth -= 1
            dst[idx] = ("8_listnode", tuple(vals_buf), cycle_ref)
            continue

        _, item, dst, idx = frame
        if isinstance(item, bool):
            dst[idx] = ("0_bool", int(item))
        elif isinstance(item, int):
            dst[idx] = ("1_num", item)
        elif isinstance(item, float):
            if math.isnan(item):
                return _HAS_NAN
            # int/float share ("1_num", ...) like values_equal (bool stays
            # separate above); hashing cannot apply float tolerance.
            dst[idx] = ("1_num", item)
        elif isinstance(item, str):
            dst[idx] = ("3_str", item)
        elif isinstance(item, bytes):
            dst[idx] = ("4_bytes", item)
        elif item is None:
            dst[idx] = ("5_none", 0)
        elif isinstance(item, (list, tuple, deque)):
            obj_id = id(item)
            if obj_id in active_depth:
                dst[idx] = ("6_cycle", active_depth[obj_id])
                continue
            active_depth[obj_id] = (depth, 0)
            depth += 1
            if isinstance(item, list):
                tag = "6_list"
                seq: Any = item
            elif isinstance(item, tuple):
                tag = "7_tuple"
                seq = item
            else:
                tag = "7_deque"
                seq = list(item)
            buf = [None] * len(seq)
            stack.append((1, obj_id, tag, buf, dst, idx))
            for i in range(len(seq) - 1, -1, -1):
                stack.append((0, seq[i], buf, i))
        elif isinstance(item, dict):
            obj_id = id(item)
            if obj_id in active_depth:
                dst[idx] = ("6_cycle", active_depth[obj_id])
                continue
            active_depth[obj_id] = (depth, 0)
            depth += 1
            entries = list(item.items())
            buf = [None] * len(entries)
            stack.append((1, obj_id, "8_dict", buf, dst, idx))
            for i in range(len(entries) - 1, -1, -1):
                k, v = entries[i]
                pair_buf: list[Any] = [None, None]
                stack.append((2, pair_buf, buf, i))
                stack.append((0, v, pair_buf, 1))
                stack.append((0, k, pair_buf, 0))
        elif isinstance(item, (set, frozenset)):
            elems = list(item)
            buf = [None] * len(elems)
            tag = "8_set"
            obj_id = id(item)
            active_depth[obj_id] = (depth, 0)
            depth += 1
            stack.append((1, obj_id, tag, buf, dst, idx))
            for i in range(len(elems) - 1, -1, -1):
                stack.append((0, elems[i], buf, i))
        else:
            nk = _node_kind(item)
            if nk is not None:
                obj_id = id(item)
                if obj_id in active_depth:
                    dst[idx] = ("6_cycle", active_depth[obj_id])
                    continue
                if nk == "list":
                    chain_nodes: list[Any] = []
                    chain_ids: list[int] = []
                    local_pos: dict[int, int] = {}
                    cycle_ref: tuple[str, int, int] = ("none", -1, -1)
                    curr: Any = item
                    while curr is not None:
                        if _node_kind(curr) != "list":
                            break
                        cid = id(curr)
                        if cid in local_pos:
                            cycle_ref = ("self", depth, local_pos[cid])
                            break
                        if cid in active_depth:
                            outer_d, outer_p = active_depth[cid]
                            cycle_ref = ("outer", outer_d, outer_p)
                            break
                        pos = len(chain_nodes)
                        local_pos[cid] = pos
                        active_depth[cid] = (depth, pos)
                        chain_ids.append(cid)
                        chain_nodes.append(curr)
                        curr = curr.next
                    depth += 1
                    vals_buf: list[Any] = [None] * len(chain_nodes)
                    if curr is not None and cycle_ref[0] == "none":
                        # Non-list tail sentinel stored explicitly
                        vals_buf.append(None)
                        stack.append((4, chain_ids, ("tail", 0, 1), vals_buf, dst, idx))
                        stack.append((0, curr, vals_buf, len(chain_nodes)))
                    else:
                        stack.append((4, chain_ids, cycle_ref, vals_buf, dst, idx))
                    for i in range(len(chain_nodes) - 1, -1, -1):
                        stack.append((0, chain_nodes[i].val, vals_buf, i))
                    continue
                active_depth[obj_id] = (depth, 0)
                depth += 1
                if nk == "tree":
                    buf = [None, None, None]
                    stack.append((3, obj_id, "8_treenode", buf, dst, idx))
                    stack.append((0, item.right, buf, 2))
                    stack.append((0, item.left, buf, 1))
                    stack.append((0, item.val, buf, 0))
                else:
                    nbrs = item.neighbors if item.neighbors is not None else ()
                    buf = [None] * (1 + len(nbrs))
                    stack.append((3, obj_id, "8_graphnode", buf, dst, idx))
                    for i in range(len(nbrs) - 1, -1, -1):
                        stack.append((0, nbrs[i], buf, i + 1))
                    stack.append((0, item.val, buf, 0))
            else:
                dst[idx] = ("9_other", type(item).__qualname__, repr(item))

    return root_holder[0]


def compare_unordered_elements(
    orig_inputs: tuple[Any, ...],
    out_a: Any,
    out_b: Any,
) -> bool:
    """Compare two list outputs as unordered multisets."""
    _ = orig_inputs
    if not isinstance(out_a, list) or not isinstance(out_b, list):
        return False
    if len(out_a) != len(out_b):
        return False
    keys_a = [_canon_key(x) for x in out_a]
    if any(k is _HAS_NAN for k in keys_a):
        return False
    keys_b = [_canon_key(x) for x in out_b]
    if any(k is _HAS_NAN for k in keys_b):
        return False
    return Counter(keys_a) == Counter(keys_b)


def compare_unordered_lists_of_lists(
    orig_inputs: tuple[Any, ...],
    out_a: Any,
    out_b: Any,
) -> bool:
    """Compare two list-of-lists outputs ignoring both inner and outer ordering."""
    _ = orig_inputs
    if not isinstance(out_a, list) or not isinstance(out_b, list):
        return False
    if len(out_a) != len(out_b):
        return False
    groups_a: list[tuple[Any, ...]] = []
    for sub in out_a:
        if not isinstance(sub, list):
            return False
        sub_keys = [_canon_key(x) for x in sub]
        if any(k is _HAS_NAN for k in sub_keys):
            return False
        groups_a.append(tuple(sorted(sub_keys)))
    groups_b: list[tuple[Any, ...]] = []
    for sub in out_b:
        if not isinstance(sub, list):
            return False
        sub_keys = [_canon_key(x) for x in sub]
        if any(k is _HAS_NAN for k in sub_keys):
            return False
        groups_b.append(tuple(sorted(sub_keys)))
    return Counter(groups_a) == Counter(groups_b)


def validate_two_sum(inputs: tuple[list[int], int], output: Any) -> bool:
    """Validate LC #1 Two Sum output."""
    nums, target = inputs
    if not isinstance(output, list) or len(output) != 2:
        return False
    i, j = output
    if not (is_strict_int(i) and is_strict_int(j)):
        return False
    if i == j or not (0 <= i < len(nums)) or not (0 <= j < len(nums)):
        return False
    return nums[i] + nums[j] == target


def _expected_three_sum(nums: list[int]) -> set[tuple[int, int, int]]:
    snums = sorted(nums)
    n = len(snums)
    expected: set[tuple[int, int, int]] = set()
    for i in range(n - 2):
        if i > 0 and snums[i] == snums[i - 1]:
            continue
        if snums[i] > 0:
            break
        lo = i + 1
        hi = n - 1
        while lo < hi:
            total = snums[i] + snums[lo] + snums[hi]
            if total < 0:
                lo += 1
            elif total > 0:
                hi -= 1
            else:
                expected.add((snums[i], snums[lo], snums[hi]))
                lo += 1
                hi -= 1
                while lo < hi and snums[lo] == snums[lo - 1]:
                    lo += 1
                while lo < hi and snums[hi] == snums[hi + 1]:
                    hi -= 1
    return expected


def validate_three_sum(inputs: tuple[list[int]], output: Any) -> bool:
    """Validate LC #15 3Sum output (unique triplets summing to 0, order-independent)."""
    nums = inputs[0]
    if not isinstance(output, list):
        return False
    seen: set[tuple[int, int, int]] = set()
    for triplet in output:
        if not isinstance(triplet, list) or len(triplet) != 3:
            return False
        a, b, c = triplet
        if not (is_strict_int(a) and is_strict_int(b) and is_strict_int(c)):
            return False
        if a + b + c != 0:
            return False
        key = tuple(sorted((a, b, c)))
        if key in seen:
            return False
        seen.add(key)
    return seen == _expected_three_sum(nums)


def compare_three_sum(
    orig_inputs: tuple[list[int]],
    out_a: Any,
    out_b: Any,
) -> bool:
    """Compare two LC #15 3Sum outputs up to triplet and element ordering."""
    return validate_three_sum(orig_inputs, out_a) and validate_three_sum(
        orig_inputs, out_b
    )


def validate_valid_parentheses(inputs: tuple[str], output: Any) -> bool:
    """Validate LC #20 Valid Parentheses output."""
    if not isinstance(output, bool):
        return False
    s = inputs[0]
    match = {")": "(", "]": "[", "}": "{"}
    stack: list[str] = []
    expected = True
    for ch in s:
        if ch in ("(", "[", "{"):
            stack.append(ch)
        elif ch in match:
            if not stack or stack.pop() != match[ch]:
                expected = False
                break
        else:
            expected = False
            break
    if expected and stack:
        expected = False
    return output is expected


def validate_merge_two_sorted_lists(
    orig_inputs: tuple[ListNode | None, ListNode | None],
    output: Any,
    final_inputs: tuple[Any, ...],
) -> bool:
    """Validate LC #21 Merge Two Sorted Lists output (3-arg, cycle-safe)."""
    _ = final_inputs
    if output is not None and not isinstance(output, ListNode):
        return False
    list1, list2 = orig_inputs
    try:
        vals1 = linked_list_to_list(list1)
        vals2 = linked_list_to_list(list2)
        out_vals = linked_list_to_list(output)
    except ValueError:
        return False
    if not all(is_strict_int(x) for x in out_vals):
        return False
    return out_vals == sorted(vals1 + vals2)


def validate_in_place_unique_prefix(
    orig_inputs: tuple[list[int]],
    output: Any,
    final_inputs: tuple[list[int]],
) -> bool:
    """Validate LC #26 Remove Duplicates from Sorted Array (3-arg in-place check)."""
    if not is_strict_int(output):
        return False
    orig_nums = orig_inputs[0]
    final_nums = final_inputs[0]
    if not isinstance(final_nums, list):
        return False
    expected: list[int] = []
    for x in orig_nums:
        if not expected or x != expected[-1]:
            expected.append(x)
    if output != len(expected):
        return False
    if len(final_nums) < output:
        return False
    prefix = final_nums[:output]
    return all(is_strict_int(x) for x in prefix) and prefix == expected


def compare_in_place_unique_prefix(
    orig_inputs: tuple[list[int]],
    out_a: Any,
    final_a: tuple[list[int]],
    out_b: Any,
    final_b: tuple[list[int]],
) -> bool:
    """Compare two LC #26 in-place unique prefix results (5-arg)."""
    return validate_in_place_unique_prefix(
        orig_inputs, out_a, final_a
    ) and validate_in_place_unique_prefix(orig_inputs, out_b, final_b)


def validate_search_rotated(inputs: tuple[list[int], int], output: Any) -> bool:
    """Validate LC #33 Search in Rotated Sorted Array output."""
    if not is_strict_int(output):
        return False
    nums, target = inputs
    if output == -1:
        return target not in nums
    return 0 <= output < len(nums) and nums[output] == target


def validate_binary_search(inputs: tuple[list[int], int], output: Any) -> bool:
    """Validate LC #704 Binary Search output."""
    if not is_strict_int(output):
        return False
    nums, target = inputs
    if output == -1:
        return target not in nums
    return 0 <= output < len(nums) and nums[output] == target


def validate_group_anagrams(inputs: tuple[list[str]], output: Any) -> bool:
    """Validate LC #49 Group Anagrams output (order-independent partition)."""
    if not isinstance(output, list):
        return False
    strs = inputs[0]
    seen_keys: set[str] = set()
    flattened: list[str] = []
    for group in output:
        if not isinstance(group, list) or len(group) == 0:
            return False
        if not all(isinstance(s, str) for s in group):
            return False
        key = "".join(sorted(group[0]))
        if key in seen_keys:
            return False
        for s in group[1:]:
            if "".join(sorted(s)) != key:
                return False
        seen_keys.add(key)
        flattened.extend(group)
    return Counter(flattened) == Counter(strs)


def compare_group_anagrams(
    orig_inputs: tuple[list[str]],
    out_a: Any,
    out_b: Any,
) -> bool:
    """Compare two LC #49 Group Anagrams outputs up to group/element ordering."""
    return validate_group_anagrams(orig_inputs, out_a) and validate_group_anagrams(
        orig_inputs, out_b
    )


def validate_maximum_subarray(inputs: tuple[list[int]], output: Any) -> bool:
    """Validate LC #53 Maximum Subarray output via Kadane's algorithm."""
    if not is_strict_int(output):
        return False
    nums = inputs[0]
    if not nums:
        return False
    best = cur = nums[0]
    for x in nums[1:]:
        cur = x if cur + x < x else cur + x
        if cur > best:
            best = cur
    return output == best


def validate_merge_intervals(
    orig_inputs: tuple[list[list[int]]],
    output: Any,
    final_inputs: tuple[Any, ...],
) -> bool:
    """Validate LC #56 Merge Intervals output (3-arg)."""
    _ = final_inputs
    if not isinstance(output, list):
        return False
    out_tuples: list[tuple[int, int]] = []
    for iv in output:
        if not isinstance(iv, list) or len(iv) != 2:
            return False
        s, e = iv
        if not (is_strict_int(s) and is_strict_int(e)) or s > e:
            return False
        out_tuples.append((s, e))

    intervals = orig_inputs[0]
    if not intervals:
        return len(out_tuples) == 0

    sorted_ivs = sorted((iv[0], iv[1]) for iv in intervals)
    merged: list[tuple[int, int]] = [sorted_ivs[0]]
    for s, e in sorted_ivs[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            if e > prev_e:
                merged[-1] = (prev_s, e)
        else:
            merged.append((s, e))
    return sorted(out_tuples) == merged


def validate_bst(inputs: tuple[TreeNode | None], output: Any) -> bool:
    """Validate LC #98 Validate Binary Search Tree output iteratively."""
    if not isinstance(output, bool):
        return False
    root = inputs[0]
    if root is None:
        return output is True

    stack: list[TreeNode] = []
    curr: TreeNode | None = root
    prev_val: int | None = None
    seen: set[int] = set()
    is_valid = True

    while curr is not None or stack:
        while curr is not None:
            nid = id(curr)
            if nid in seen:
                return False
            seen.add(nid)
            stack.append(curr)
            curr = curr.left
        curr = stack.pop()
        if not is_strict_int(curr.val):
            return False
        if prev_val is not None and curr.val <= prev_val:
            is_valid = False
        prev_val = curr.val
        curr = curr.right

    return output is is_valid


def validate_max_depth(inputs: tuple[TreeNode | None], output: Any) -> bool:
    """Validate LC #104 Maximum Depth of Binary Tree output iteratively."""
    if not is_strict_int(output):
        return False
    root = inputs[0]
    if root is None:
        return output == 0

    depth = 0
    queue: deque[TreeNode] = deque([root])
    seen: set[int] = {id(root)}
    while queue:
        depth += 1
        for _ in range(len(queue)):
            node = queue.popleft()
            if node.left is not None:
                lid = id(node.left)
                if lid in seen:
                    return False
                seen.add(lid)
                queue.append(node.left)
            if node.right is not None:
                rid = id(node.right)
                if rid in seen:
                    return False
                seen.add(rid)
                queue.append(node.right)
    return output == depth


def validate_buy_sell_stock(inputs: tuple[list[int]], output: Any) -> bool:
    """Validate LC #121 Best Time to Buy and Sell Stock output."""
    if not is_strict_int(output):
        return False
    prices = inputs[0]
    if not prices:
        return output == 0
    min_price = prices[0]
    best = 0
    for p in prices[1:]:
        if p < min_price:
            min_price = p
        elif p - min_price > best:
            best = p - min_price
    return output == best


def validate_linked_list_cycle(inputs: tuple[ListNode | None], output: Any) -> bool:
    """Validate LC #141 Linked List Cycle output."""
    if not isinstance(output, bool):
        return False
    return output is linked_list_has_cycle(inputs[0])


def validate_house_robber(inputs: tuple[list[int]], output: Any) -> bool:
    """Validate LC #198 House Robber output."""
    if not is_strict_int(output):
        return False
    nums = inputs[0]
    prev2 = 0
    prev1 = 0
    for x in nums:
        prev2, prev1 = prev1, max(prev1, prev2 + x)
    return output == prev1


def validate_number_of_islands(
    orig_inputs: tuple[list[list[str]]],
    output: Any,
    final_inputs: tuple[Any, ...],
) -> bool:
    """Validate LC #200 Number of Islands output via iterative BFS (3-arg)."""
    _ = final_inputs
    if not is_strict_int(output):
        return False
    grid = orig_inputs[0]
    if not grid or not grid[0]:
        return output == 0

    rows = len(grid)
    cols = len(grid[0])
    visited = [bytearray(cols) for _ in range(rows)]
    islands = 0

    for r in range(rows):
        row_g = grid[r]
        row_v = visited[r]
        for c in range(cols):
            if row_g[c] == "1" and not row_v[c]:
                islands += 1
                row_v[c] = 1
                q: deque[tuple[int, int]] = deque([(r, c)])
                while q:
                    cr, cc = q.popleft()
                    if cr > 0 and grid[cr - 1][cc] == "1" and not visited[cr - 1][cc]:
                        visited[cr - 1][cc] = 1
                        q.append((cr - 1, cc))
                    if cr + 1 < rows and grid[cr + 1][cc] == "1" and not visited[cr + 1][cc]:
                        visited[cr + 1][cc] = 1
                        q.append((cr + 1, cc))
                    if cc > 0 and grid[cr][cc - 1] == "1" and not visited[cr][cc - 1]:
                        visited[cr][cc - 1] = 1
                        q.append((cr, cc - 1))
                    if cc + 1 < cols and grid[cr][cc + 1] == "1" and not visited[cr][cc + 1]:
                        visited[cr][cc + 1] = 1
                        q.append((cr, cc + 1))

    return output == islands


def validate_reverse_linked_list(
    orig_inputs: tuple[ListNode | None],
    output: Any,
    final_inputs: tuple[Any, ...],
) -> bool:
    """Validate LC #206 Reverse Linked List output (3-arg, cycle-safe)."""
    _ = final_inputs
    if output is not None and not isinstance(output, ListNode):
        return False
    try:
        expected_vals = linked_list_to_list(orig_inputs[0])
        expected_vals.reverse()
        out_vals = linked_list_to_list(output)
    except ValueError:
        return False
    if not all(is_strict_int(x) for x in out_vals):
        return False
    return out_vals == expected_vals


def validate_course_schedule(
    inputs: tuple[int, list[list[int]]],
    output: Any,
) -> bool:
    """Validate LC #207 Course Schedule output via Kahn's BFS."""
    if not isinstance(output, bool):
        return False
    num_courses, prerequisites = inputs
    indeg = [0] * num_courses
    adj: list[list[int]] = [[] for _ in range(num_courses)]
    for course, prereq in prerequisites:
        adj[prereq].append(course)
        indeg[course] += 1
    q: deque[int] = deque(i for i in range(num_courses) if indeg[i] == 0)
    visited = 0
    while q:
        u = q.popleft()
        visited += 1
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return output is (visited == num_courses)


def _has_cycle_kahn(num_courses: int, prerequisites: list[list[int]]) -> bool:
    indeg = [0] * num_courses
    adj: list[list[int]] = [[] for _ in range(num_courses)]
    for course, prereq in prerequisites:
        adj[prereq].append(course)
        indeg[course] += 1
    q: deque[int] = deque(i for i in range(num_courses) if indeg[i] == 0)
    visited = 0
    while q:
        u = q.popleft()
        visited += 1
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return visited != num_courses


def validate_topological_order(
    inputs: tuple[int, list[list[int]]],
    output: Any,
) -> bool:
    """Validate LC #210 Course Schedule II topological order output."""
    if not isinstance(output, list):
        return False
    num_courses, prerequisites = inputs
    if _has_cycle_kahn(num_courses, prerequisites):
        return len(output) == 0

    if len(output) != num_courses:
        return False
    pos = [-1] * num_courses
    for idx, node in enumerate(output):
        if not is_strict_int(node) or node < 0 or node >= num_courses or pos[node] != -1:
            return False
        pos[node] = idx
    for course, prereq in prerequisites:
        if pos[prereq] >= pos[course]:
            return False
    return True


def compare_topological_order(
    orig_inputs: tuple[int, list[list[int]]],
    out_a: Any,
    out_b: Any,
) -> bool:
    """Compare two LC #210 Course Schedule II topological order outputs."""
    return validate_topological_order(orig_inputs, out_a) and validate_topological_order(
        orig_inputs, out_b
    )


def validate_kth_largest(
    orig_inputs: tuple[list[int], int],
    output: Any,
    final_inputs: tuple[Any, ...],
) -> bool:
    """Validate LC #215 Kth Largest Element in an Array output (3-arg)."""
    _ = final_inputs
    if not is_strict_int(output):
        return False
    nums, k = orig_inputs
    if not isinstance(nums, list) or not is_strict_int(k):
        return False
    if k < 1 or k > len(nums):
        return False
    return output == sorted(nums, reverse=True)[k - 1]


def validate_contains_duplicate(inputs: tuple[list[int]], output: Any) -> bool:
    """Validate LC #217 Contains Duplicate output."""
    if not isinstance(output, bool):
        return False
    nums = inputs[0]
    return output is (len(set(nums)) < len(nums))


def validate_product_except_self(inputs: tuple[list[int]], output: Any) -> bool:
    """Validate LC #238 Product of Array Except Self output."""
    nums = inputs[0]
    if not is_int_list(output) or len(output) != len(nums):
        return False
    n = len(nums)
    expected = [1] * n
    prefix = 1
    for i in range(n):
        expected[i] = prefix
        prefix *= nums[i]
    suffix = 1
    for i in range(n - 1, -1, -1):
        expected[i] *= suffix
        suffix *= nums[i]
    return output == expected


def validate_move_zeroes(
    orig_inputs: tuple[list[int]],
    output: Any,
    final_inputs: tuple[list[int]],
) -> bool:
    """Validate LC #283 Move Zeroes output (3-arg in-place check)."""
    if output is not None:
        return False
    orig_nums = orig_inputs[0]
    final_nums = final_inputs[0]
    if not is_int_list(final_nums) or len(final_nums) != len(orig_nums):
        return False
    non_zero = [x for x in orig_nums if x != 0]
    expected = non_zero + [0] * (len(orig_nums) - len(non_zero))
    return final_nums == expected


def validate_lis(inputs: tuple[list[int]], output: Any) -> bool:
    """Validate LC #300 Longest Increasing Subsequence output."""
    if not is_strict_int(output):
        return False
    nums = inputs[0]
    tails: list[int] = []
    for x in nums:
        idx = bisect.bisect_left(tails, x)
        if idx == len(tails):
            tails.append(x)
        else:
            tails[idx] = x
    return output == len(tails)


def validate_daily_temperatures(inputs: tuple[list[int]], output: Any) -> bool:
    """Validate LC #739 Daily Temperatures output via monotonic stack."""
    temps = inputs[0]
    if not is_int_list(output) or len(output) != len(temps):
        return False
    n = len(temps)
    expected = [0] * n
    stack: list[int] = []
    for i, t in enumerate(temps):
        while stack and temps[stack[-1]] < t:
            prev = stack.pop()
            expected[prev] = i - prev
        stack.append(i)
    return output == expected


def validate_letter_case_permutation(inputs: tuple[str], output: Any) -> bool:
    """Validate LC #784 Letter Case Permutation output (order-independent)."""
    if not isinstance(inputs, tuple) or len(inputs) != 1 or not isinstance(inputs[0], str):
        return False
    (s,) = inputs
    if not isinstance(output, list):
        return False
    expected_count = 1 << sum(1 for ch in s if _is_ascii_letter(ch))
    if len(output) != expected_count:
        return False

    seen: set[str] = set()
    for item in output:
        if not isinstance(item, str) or len(item) != len(s) or item in seen:
            return False
        for c_out, c_src in zip(item, s):
            if _is_ascii_letter(c_src):
                if not (_is_ascii_letter(c_out) and c_out.lower() == c_src.lower()):
                    return False
            elif c_out != c_src:
                return False
        seen.add(item)
    return True


def compare_letter_case_permutation(
    orig_inputs: tuple[str],
    out_a: Any,
    out_b: Any,
) -> bool:
    """Compare two LC #784 Letter Case Permutation outputs up to ordering."""
    return validate_letter_case_permutation(
        orig_inputs, out_a
    ) and validate_letter_case_permutation(orig_inputs, out_b)
