from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from leetbench.structures import (
    ListNode,
    TreeNode,
    linked_list_to_list,
)

_I32_MIN = -(2**31)
_I32_MAX = 2**31 - 1


@dataclass(frozen=True, slots=True)
class PresetOracle:
    """Reference valid and intentionally buggy Solution sources for a preset."""

    id: int
    slug: str
    method: str
    prelude: tuple[str, ...]
    valid_source: str
    buggy_sources: dict[str, str]

    @property
    def buggy_source(self) -> str:
        """Primary buggy Solution source guaranteed to fail validation."""
        return next(iter(self.buggy_sources.values()))


def compile_solution_class(source: str) -> type:
    """Compile a Solution source string in-process with LeetCode prelude."""
    namespace: dict[str, Any] = {
        "ListNode": ListNode,
        "TreeNode": TreeNode,
    }
    exec(compile(source, "<preset_oracle>", "exec"), namespace)
    solution_cls = namespace.get("Solution")
    if not isinstance(solution_cls, type):
        raise AssertionError("Oracle source did not define a Solution class")
    return solution_cls


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _assert_int_list(
    values: Any,
    *,
    min_len: int,
    max_len: int,
    low: int,
    high: int,
    label: str = "nums",
) -> None:
    assert isinstance(values, list), f"{label} must be a list, got {type(values).__name__}"
    assert min_len <= len(values) <= max_len, (
        f"len({label})={len(values)} out of bounds [{min_len}, {max_len}]"
    )
    for idx, v in enumerate(values):
        assert _is_strict_int(v), f"{label}[{idx}] must be strict int, got {v!r}"
        assert low <= v <= high, f"{label}[{idx}]={v} out of bounds [{low}, {high}]"


def _collect_tree_values(root: Any, *, max_nodes: int, low: int, high: int) -> list[int]:
    if root is None:
        return []
    assert isinstance(root, TreeNode), f"Expected TreeNode, got {type(root).__name__}"
    seen: set[int] = set()
    vals: list[int] = []
    stack: list[TreeNode] = [root]
    while stack:
        node = stack.pop()
        obj_id = id(node)
        assert obj_id not in seen, "Cycle detected in binary tree"
        seen.add(obj_id)
        assert _is_strict_int(node.val), f"TreeNode.val must be strict int, got {node.val!r}"
        assert low <= node.val <= high, (
            f"TreeNode.val={node.val} out of bounds [{low}, {high}]"
        )
        vals.append(node.val)
        assert len(vals) <= max_nodes, f"Tree exceeded max_nodes={max_nodes}"
        if node.right is not None:
            assert isinstance(node.right, TreeNode), "TreeNode.right must be TreeNode"
            stack.append(node.right)
        if node.left is not None:
            assert isinstance(node.left, TreeNode), "TreeNode.left must be TreeNode"
            stack.append(node.left)
    return vals


def _collect_linked_list_values_allowing_cycle(
    head: Any, *, max_nodes: int, low: int, high: int
) -> list[int]:
    if head is None:
        return []
    assert isinstance(head, ListNode), f"Expected ListNode, got {type(head).__name__}"
    seen: set[int] = set()
    vals: list[int] = []
    curr: ListNode | None = head
    while curr is not None:
        obj_id = id(curr)
        if obj_id in seen:
            break
        seen.add(obj_id)
        assert _is_strict_int(curr.val), f"ListNode.val must be strict int, got {curr.val!r}"
        assert low <= curr.val <= high, (
            f"ListNode.val={curr.val} out of bounds [{low}, {high}]"
        )
        vals.append(curr.val)
        assert len(vals) <= max_nodes, f"Linked list exceeded max_nodes={max_nodes}"
        if curr.next is not None:
            assert isinstance(curr.next, ListNode), "ListNode.next must be ListNode"
        curr = curr.next
    return vals


ORACLES: dict[str, PresetOracle] = {
    "two-sum": PresetOracle(
        id=1,
        slug="two-sum",
        method="twoSum",
        prelude=(),
        valid_source="""\
from __future__ import annotations
from typing import List


class Solution:
    def twoSum(self, nums: List[int], target: int) -> List[int]:
        seen: dict[int, int] = {}
        for idx, num in enumerate(nums):
            comp = target - num
            if comp in seen:
                return [seen[comp], idx]
            seen[num] = idx
        return []
""",
        buggy_sources={
            "invalid_indices": """\
from __future__ import annotations
from typing import List


class Solution:
    def twoSum(self, nums: List[int], target: int) -> List[int]:
        return [-1, -1]
""",
            "same_index": """\
from __future__ import annotations
from typing import List


class Solution:
    def twoSum(self, nums: List[int], target: int) -> List[int]:
        return [0, 0]
""",
        },
    ),
    "3sum": PresetOracle(
        id=15,
        slug="3sum",
        method="threeSum",
        prelude=(),
        valid_source="""\
from __future__ import annotations
from typing import List


class Solution:
    def threeSum(self, nums: List[int]) -> List[List[int]]:
        arr = sorted(nums)
        n = len(arr)
        res: List[List[int]] = []
        for i in range(n - 2):
            if i > 0 and arr[i] == arr[i - 1]:
                continue
            if arr[i] > 0:
                break
            lo = i + 1
            hi = n - 1
            while lo < hi:
                total = arr[i] + arr[lo] + arr[hi]
                if total < 0:
                    lo += 1
                elif total > 0:
                    hi -= 1
                else:
                    res.append([arr[i], arr[lo], arr[hi]])
                    lo += 1
                    hi -= 1
                    while lo < hi and arr[lo] == arr[lo - 1]:
                        lo += 1
                    while lo < hi and arr[hi] == arr[hi + 1]:
                        hi -= 1
        return res
""",
        buggy_sources={
            "nonzero_triplet": """\
from __future__ import annotations
from typing import List


class Solution:
    def threeSum(self, nums: List[int]) -> List[List[int]]:
        return [[1, 2, 3]]
""",
        },
    ),
    "valid-parentheses": PresetOracle(
        id=20,
        slug="valid-parentheses",
        method="isValid",
        prelude=(),
        valid_source="""\
from __future__ import annotations


class Solution:
    def isValid(self, s: str) -> bool:
        pairs = {")": "(", "]": "[", "}": "{"}
        stack: list[str] = []
        for ch in s:
            if ch in pairs:
                if not stack or stack[-1] != pairs[ch]:
                    return False
                stack.pop()
            else:
                stack.append(ch)
        return not stack
""",
        buggy_sources={
            "inverted_result": """\
from __future__ import annotations


class Solution:
    def isValid(self, s: str) -> bool:
        pairs = {")": "(", "]": "[", "}": "{"}
        stack: list[str] = []
        for ch in s:
            if ch in pairs:
                if not stack or stack[-1] != pairs[ch]:
                    return True
                stack.pop()
            else:
                stack.append(ch)
        return bool(stack)
""",
        },
    ),
    "merge-two-sorted-lists": PresetOracle(
        id=21,
        slug="merge-two-sorted-lists",
        method="mergeTwoLists",
        prelude=("ListNode",),
        valid_source="""\
from __future__ import annotations
from typing import Optional
from leetbench.structures import ListNode


class Solution:
    def mergeTwoLists(
        self, list1: Optional[ListNode], list2: Optional[ListNode]
    ) -> Optional[ListNode]:
        dummy = ListNode(0)
        tail = dummy
        p1, p2 = list1, list2
        while p1 is not None and p2 is not None:
            if p1.val <= p2.val:
                tail.next = p1
                p1 = p1.next
            else:
                tail.next = p2
                p2 = p2.next
            tail = tail.next
        tail.next = p1 if p1 is not None else p2
        return dummy.next
""",
        buggy_sources={
            "returns_cycle": """\
from __future__ import annotations
from typing import Optional
from leetbench.structures import ListNode


class Solution:
    def mergeTwoLists(
        self, list1: Optional[ListNode], list2: Optional[ListNode]
    ) -> Optional[ListNode]:
        node = ListNode(0)
        node.next = node
        return node
""",
            "out_of_range_single_node": """\
from __future__ import annotations
from typing import Optional
from leetbench.structures import ListNode


class Solution:
    def mergeTwoLists(
        self, list1: Optional[ListNode], list2: Optional[ListNode]
    ) -> Optional[ListNode]:
        return ListNode(999)
""",
        },
    ),
    "remove-duplicates-from-sorted-array": PresetOracle(
        id=26,
        slug="remove-duplicates-from-sorted-array",
        method="removeDuplicates",
        prelude=(),
        valid_source="""\
from __future__ import annotations
from typing import List


class Solution:
    def removeDuplicates(self, nums: List[int]) -> int:
        if not nums:
            return 0
        write = 1
        for read in range(1, len(nums)):
            if nums[read] != nums[write - 1]:
                nums[write] = nums[read]
                write += 1
        return write
""",
        buggy_sources={
            "returns_zero": """\
from __future__ import annotations
from typing import List


class Solution:
    def removeDuplicates(self, nums: List[int]) -> int:
        return 0
""",
            "corrupts_prefix": """\
from __future__ import annotations
from typing import List


class Solution:
    def removeDuplicates(self, nums: List[int]) -> int:
        if nums:
            nums[0] = 999_999
        return 1
""",
        },
    ),
    "search-in-rotated-sorted-array": PresetOracle(
        id=33,
        slug="search-in-rotated-sorted-array",
        method="search",
        prelude=(),
        valid_source="""\
from __future__ import annotations
from typing import List


class Solution:
    def search(self, nums: List[int], target: int) -> int:
        lo, hi = 0, len(nums) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if nums[mid] == target:
                return mid
            if nums[lo] <= nums[mid]:
                if nums[lo] <= target < nums[mid]:
                    hi = mid - 1
                else:
                    lo = mid + 1
            else:
                if nums[mid] < target <= nums[hi]:
                    lo = mid + 1
                else:
                    hi = mid - 1
        return -1
""",
        buggy_sources={
            "invalid_index": """\
from __future__ import annotations
from typing import List


class Solution:
    def search(self, nums: List[int], target: int) -> int:
        return -2
""",
        },
    ),
    "group-anagrams": PresetOracle(
        id=49,
        slug="group-anagrams",
        method="groupAnagrams",
        prelude=(),
        valid_source="""\
from __future__ import annotations
from collections import defaultdict
from typing import List


class Solution:
    def groupAnagrams(self, strs: List[str]) -> List[List[str]]:
        groups: dict[str, List[str]] = defaultdict(list)
        for word in strs:
            groups["".join(sorted(word))].append(word)
        return list(groups.values())
""",
        buggy_sources={
            "returns_empty": """\
from __future__ import annotations
from typing import List


class Solution:
    def groupAnagrams(self, strs: List[str]) -> List[List[str]]:
        return []
""",
        },
    ),
    "maximum-subarray": PresetOracle(
        id=53,
        slug="maximum-subarray",
        method="maxSubArray",
        prelude=(),
        valid_source="""\
from __future__ import annotations
from typing import List


class Solution:
    def maxSubArray(self, nums: List[int]) -> int:
        curr = nums[0]
        best = nums[0]
        for x in nums[1:]:
            curr = x if curr < 0 else curr + x
            if curr > best:
                best = curr
        return best
""",
        buggy_sources={
            "off_by_one": """\
from __future__ import annotations
from typing import List


class Solution:
    def maxSubArray(self, nums: List[int]) -> int:
        curr = nums[0]
        best = nums[0]
        for x in nums[1:]:
            curr = x if curr < 0 else curr + x
            if curr > best:
                best = curr
        return best + 1
""",
        },
    ),
    "merge-intervals": PresetOracle(
        id=56,
        slug="merge-intervals",
        method="merge",
        prelude=(),
        valid_source="""\
from __future__ import annotations
from typing import List


class Solution:
    def merge(self, intervals: List[List[int]]) -> List[List[int]]:
        ordered = sorted(intervals, key=lambda pair: (pair[0], pair[1]))
        merged: List[List[int]] = []
        for start, end in ordered:
            if not merged or start > merged[-1][1]:
                merged.append([start, end])
            elif end > merged[-1][1]:
                merged[-1][1] = end
        return merged
""",
        buggy_sources={
            "returns_empty": """\
from __future__ import annotations
from typing import List


class Solution:
    def merge(self, intervals: List[List[int]]) -> List[List[int]]:
        return []
""",
        },
    ),
    "validate-binary-search-tree": PresetOracle(
        id=98,
        slug="validate-binary-search-tree",
        method="isValidBST",
        prelude=("TreeNode",),
        valid_source="""\
from __future__ import annotations
from typing import Optional
from leetbench.structures import TreeNode


class Solution:
    def isValidBST(self, root: Optional[TreeNode]) -> bool:
        stack: list[TreeNode] = []
        curr = root
        prev: int | None = None
        while curr is not None or stack:
            while curr is not None:
                stack.append(curr)
                curr = curr.left
            curr = stack.pop()
            if prev is not None and curr.val <= prev:
                return False
            prev = curr.val
            curr = curr.right
        return True
""",
        buggy_sources={
            "inverted_result": """\
from __future__ import annotations
from typing import Optional
from leetbench.structures import TreeNode


class Solution:
    def isValidBST(self, root: Optional[TreeNode]) -> bool:
        stack: list[TreeNode] = []
        curr = root
        prev: int | None = None
        while curr is not None or stack:
            while curr is not None:
                stack.append(curr)
                curr = curr.left
            curr = stack.pop()
            if prev is not None and curr.val <= prev:
                return True
            prev = curr.val
            curr = curr.right
        return False
""",
        },
    ),
    "maximum-depth-of-binary-tree": PresetOracle(
        id=104,
        slug="maximum-depth-of-binary-tree",
        method="maxDepth",
        prelude=("TreeNode",),
        valid_source="""\
from __future__ import annotations
from collections import deque
from typing import Optional
from leetbench.structures import TreeNode


class Solution:
    def maxDepth(self, root: Optional[TreeNode]) -> int:
        if root is None:
            return 0
        depth = 0
        queue: deque[TreeNode] = deque([root])
        while queue:
            depth += 1
            for _ in range(len(queue)):
                node = queue.popleft()
                if node.left is not None:
                    queue.append(node.left)
                if node.right is not None:
                    queue.append(node.right)
        return depth
""",
        buggy_sources={
            "off_by_one": """\
from __future__ import annotations
from collections import deque
from typing import Optional
from leetbench.structures import TreeNode


class Solution:
    def maxDepth(self, root: Optional[TreeNode]) -> int:
        if root is None:
            return 1
        depth = 0
        queue: deque[TreeNode] = deque([root])
        while queue:
            depth += 1
            for _ in range(len(queue)):
                node = queue.popleft()
                if node.left is not None:
                    queue.append(node.left)
                if node.right is not None:
                    queue.append(node.right)
        return depth + 1
""",
        },
    ),
    "best-time-to-buy-and-sell-stock": PresetOracle(
        id=121,
        slug="best-time-to-buy-and-sell-stock",
        method="maxProfit",
        prelude=(),
        valid_source="""\
from __future__ import annotations
from typing import List


class Solution:
    def maxProfit(self, prices: List[int]) -> int:
        min_price = prices[0]
        best = 0
        for p in prices[1:]:
            if p < min_price:
                min_price = p
            elif p - min_price > best:
                best = p - min_price
        return best
""",
        buggy_sources={
            "negative_profit": """\
from __future__ import annotations
from typing import List


class Solution:
    def maxProfit(self, prices: List[int]) -> int:
        return -1
""",
        },
    ),
    "linked-list-cycle": PresetOracle(
        id=141,
        slug="linked-list-cycle",
        method="hasCycle",
        prelude=("ListNode",),
        valid_source="""\
from __future__ import annotations
from typing import Optional
from leetbench.structures import ListNode


class Solution:
    def hasCycle(self, head: Optional[ListNode]) -> bool:
        slow = head
        fast = head
        while fast is not None and fast.next is not None:
            assert slow is not None
            slow = slow.next
            fast = fast.next.next
            if slow is fast:
                return True
        return False
""",
        buggy_sources={
            "inverted_result": """\
from __future__ import annotations
from typing import Optional
from leetbench.structures import ListNode


class Solution:
    def hasCycle(self, head: Optional[ListNode]) -> bool:
        slow = head
        fast = head
        while fast is not None and fast.next is not None:
            assert slow is not None
            slow = slow.next
            fast = fast.next.next
            if slow is fast:
                return False
        return True
""",
        },
    ),
    "house-robber": PresetOracle(
        id=198,
        slug="house-robber",
        method="rob",
        prelude=(),
        valid_source="""\
from __future__ import annotations
from typing import List


class Solution:
    def rob(self, nums: List[int]) -> int:
        prev2 = 0
        prev1 = 0
        for val in nums:
            cand = prev2 + val
            prev2 = prev1
            prev1 = cand if cand > prev1 else prev1
        return prev1
""",
        buggy_sources={
            "negative_amount": """\
from __future__ import annotations
from typing import List


class Solution:
    def rob(self, nums: List[int]) -> int:
        return -1
""",
        },
    ),
    "number-of-islands": PresetOracle(
        id=200,
        slug="number-of-islands",
        method="numIslands",
        prelude=(),
        valid_source="""\
from __future__ import annotations
from collections import deque
from typing import List


class Solution:
    def numIslands(self, grid: List[List[str]]) -> int:
        if not grid or not grid[0]:
            return 0
        rows, cols = len(grid), len(grid[0])
        islands = 0
        for r in range(rows):
            for c in range(cols):
                if grid[r][c] != "1":
                    continue
                islands += 1
                grid[r][c] = "0"
                queue: deque[tuple[int, int]] = deque([(r, c)])
                while queue:
                    cr, cc = queue.popleft()
                    if cr > 0 and grid[cr - 1][cc] == "1":
                        grid[cr - 1][cc] = "0"
                        queue.append((cr - 1, cc))
                    if cr + 1 < rows and grid[cr + 1][cc] == "1":
                        grid[cr + 1][cc] = "0"
                        queue.append((cr + 1, cc))
                    if cc > 0 and grid[cr][cc - 1] == "1":
                        grid[cr][cc - 1] = "0"
                        queue.append((cr, cc - 1))
                    if cc + 1 < cols and grid[cr][cc + 1] == "1":
                        grid[cr][cc + 1] = "0"
                        queue.append((cr, cc + 1))
        return islands
""",
        buggy_sources={
            "negative_count": """\
from __future__ import annotations
from typing import List


class Solution:
    def numIslands(self, grid: List[List[str]]) -> int:
        return -1
""",
        },
    ),
    "reverse-linked-list": PresetOracle(
        id=206,
        slug="reverse-linked-list",
        method="reverseList",
        prelude=("ListNode",),
        valid_source="""\
from __future__ import annotations
from typing import Optional
from leetbench.structures import ListNode


class Solution:
    def reverseList(self, head: Optional[ListNode]) -> Optional[ListNode]:
        prev: Optional[ListNode] = None
        curr = head
        while curr is not None:
            nxt = curr.next
            curr.next = prev
            prev = curr
            curr = nxt
        return prev
""",
        buggy_sources={
            "returns_cycle": """\
from __future__ import annotations
from typing import Optional
from leetbench.structures import ListNode


class Solution:
    def reverseList(self, head: Optional[ListNode]) -> Optional[ListNode]:
        node = ListNode(0)
        node.next = node
        return node
""",
            "out_of_range_node": """\
from __future__ import annotations
from typing import Optional
from leetbench.structures import ListNode


class Solution:
    def reverseList(self, head: Optional[ListNode]) -> Optional[ListNode]:
        return ListNode(999_999)
""",
        },
    ),
    "course-schedule": PresetOracle(
        id=207,
        slug="course-schedule",
        method="canFinish",
        prelude=(),
        valid_source="""\
from __future__ import annotations
from collections import deque
from typing import List


class Solution:
    def canFinish(self, numCourses: int, prerequisites: List[List[int]]) -> bool:
        adj: List[List[int]] = [[] for _ in range(numCourses)]
        indeg = [0] * numCourses
        for course, prereq in prerequisites:
            adj[prereq].append(course)
            indeg[course] += 1
        queue: deque[int] = deque(i for i, deg in enumerate(indeg) if deg == 0)
        visited = 0
        while queue:
            u = queue.popleft()
            visited += 1
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    queue.append(v)
        return visited == numCourses
""",
        buggy_sources={
            "inverted_result": """\
from __future__ import annotations
from collections import deque
from typing import List


class Solution:
    def canFinish(self, numCourses: int, prerequisites: List[List[int]]) -> bool:
        adj: List[List[int]] = [[] for _ in range(numCourses)]
        indeg = [0] * numCourses
        for course, prereq in prerequisites:
            adj[prereq].append(course)
            indeg[course] += 1
        queue: deque[int] = deque(i for i, deg in enumerate(indeg) if deg == 0)
        visited = 0
        while queue:
            u = queue.popleft()
            visited += 1
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    queue.append(v)
        return visited != numCourses
""",
        },
    ),
    "course-schedule-ii": PresetOracle(
        id=210,
        slug="course-schedule-ii",
        method="findOrder",
        prelude=(),
        valid_source="""\
from __future__ import annotations
from collections import deque
from typing import List


class Solution:
    def findOrder(self, numCourses: int, prerequisites: List[List[int]]) -> List[int]:
        adj: List[List[int]] = [[] for _ in range(numCourses)]
        indeg = [0] * numCourses
        for course, prereq in prerequisites:
            adj[prereq].append(course)
            indeg[course] += 1
        queue: deque[int] = deque(i for i, deg in enumerate(indeg) if deg == 0)
        order: List[int] = []
        while queue:
            u = queue.popleft()
            order.append(u)
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    queue.append(v)
        return order if len(order) == numCourses else []
""",
        buggy_sources={
            "invalid_course_id": """\
from __future__ import annotations
from typing import List


class Solution:
    def findOrder(self, numCourses: int, prerequisites: List[List[int]]) -> List[int]:
        return [-1]
""",
        },
    ),
    "kth-largest-element-in-an-array": PresetOracle(
        id=215,
        slug="kth-largest-element-in-an-array",
        method="findKthLargest",
        prelude=(),
        valid_source="""\
from __future__ import annotations
from typing import List


class Solution:
    def findKthLargest(self, nums: List[int], k: int) -> int:
        return sorted(nums)[-k]
""",
        buggy_sources={
            "off_by_one": """\
from __future__ import annotations
from typing import List


class Solution:
    def findKthLargest(self, nums: List[int], k: int) -> int:
        return sorted(nums)[-k] + 1
""",
        },
    ),
    "contains-duplicate": PresetOracle(
        id=217,
        slug="contains-duplicate",
        method="containsDuplicate",
        prelude=(),
        valid_source="""\
from __future__ import annotations
from typing import List


class Solution:
    def containsDuplicate(self, nums: List[int]) -> bool:
        seen: set[int] = set()
        for num in nums:
            if num in seen:
                return True
            seen.add(num)
        return False
""",
        buggy_sources={
            "inverted_result": """\
from __future__ import annotations
from typing import List


class Solution:
    def containsDuplicate(self, nums: List[int]) -> bool:
        return len(set(nums)) == len(nums)
""",
        },
    ),
    "product-of-array-except-self": PresetOracle(
        id=238,
        slug="product-of-array-except-self",
        method="productExceptSelf",
        prelude=(),
        valid_source="""\
from __future__ import annotations
from typing import List


class Solution:
    def productExceptSelf(self, nums: List[int]) -> List[int]:
        n = len(nums)
        ans = [1] * n
        prefix = 1
        for i in range(n):
            ans[i] = prefix
            prefix *= nums[i]
        suffix = 1
        for i in range(n - 1, -1, -1):
            ans[i] *= suffix
            suffix *= nums[i]
        return ans
""",
        buggy_sources={
            "returns_empty": """\
from __future__ import annotations
from typing import List


class Solution:
    def productExceptSelf(self, nums: List[int]) -> List[int]:
        return []
""",
        },
    ),
    "move-zeroes": PresetOracle(
        id=283,
        slug="move-zeroes",
        method="moveZeroes",
        prelude=(),
        valid_source="""\
from __future__ import annotations
from typing import List


class Solution:
    def moveZeroes(self, nums: List[int]) -> None:
        write = 0
        for read in range(len(nums)):
            if nums[read] != 0:
                if write != read:
                    nums[write], nums[read] = nums[read], nums[write]
                write += 1
""",
        buggy_sources={
            "clears_and_returns_list": """\
from __future__ import annotations
from typing import List


class Solution:
    def moveZeroes(self, nums: List[int]) -> None:
        nums.clear()
        return []  # type: ignore[return-value]
""",
            "corrupts_nonzero": """\
from __future__ import annotations
from typing import List


class Solution:
    def moveZeroes(self, nums: List[int]) -> None:
        if nums:
            nums[0] = 1 if nums[0] != 1 else 2
""",
        },
    ),
    "longest-increasing-subsequence": PresetOracle(
        id=300,
        slug="longest-increasing-subsequence",
        method="lengthOfLIS",
        prelude=(),
        valid_source="""\
from __future__ import annotations
import bisect
from typing import List


class Solution:
    def lengthOfLIS(self, nums: List[int]) -> int:
        tails: List[int] = []
        for x in nums:
            idx = bisect.bisect_left(tails, x)
            if idx == len(tails):
                tails.append(x)
            else:
                tails[idx] = x
        return len(tails)
""",
        buggy_sources={
            "returns_zero": """\
from __future__ import annotations
from typing import List


class Solution:
    def lengthOfLIS(self, nums: List[int]) -> int:
        return 0
""",
        },
    ),
    "binary-search": PresetOracle(
        id=704,
        slug="binary-search",
        method="search",
        prelude=(),
        valid_source="""\
from __future__ import annotations
from typing import List


class Solution:
    def search(self, nums: List[int], target: int) -> int:
        lo, hi = 0, len(nums) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if nums[mid] == target:
                return mid
            if nums[mid] < target:
                lo = mid + 1
            else:
                hi = mid - 1
        return -1
""",
        buggy_sources={
            "invalid_index": """\
from __future__ import annotations
from typing import List


class Solution:
    def search(self, nums: List[int], target: int) -> int:
        return -2
""",
        },
    ),
    "daily-temperatures": PresetOracle(
        id=739,
        slug="daily-temperatures",
        method="dailyTemperatures",
        prelude=(),
        valid_source="""\
from __future__ import annotations
from typing import List


class Solution:
    def dailyTemperatures(self, temperatures: List[int]) -> List[int]:
        n = len(temperatures)
        ans = [0] * n
        stack: list[int] = []
        for i, temp in enumerate(temperatures):
            while stack and temperatures[stack[-1]] < temp:
                prev_idx = stack.pop()
                ans[prev_idx] = i - prev_idx
            stack.append(i)
        return ans
""",
        buggy_sources={
            "returns_empty": """\
from __future__ import annotations
from typing import List


class Solution:
    def dailyTemperatures(self, temperatures: List[int]) -> List[int]:
        return []
""",
        },
    ),
    "letter-case-permutation": PresetOracle(
        id=784,
        slug="letter-case-permutation",
        method="letterCasePermutation",
        prelude=(),
        valid_source="""\
from __future__ import annotations
from typing import List


class Solution:
    def letterCasePermutation(self, s: str) -> List[str]:
        res = [""]
        for ch in s:
            if ch.isalpha():
                lo, hi = ch.lower(), ch.upper()
                res = [prefix + c for prefix in res for c in (lo, hi)]
            else:
                res = [prefix + ch for prefix in res]
        return res
""",
        buggy_sources={
            "returns_empty": """\
from __future__ import annotations
from typing import List


class Solution:
    def letterCasePermutation(self, s: str) -> List[str]:
        return []
""",
            "duplicate_entry": """\
from __future__ import annotations
from typing import List


class Solution:
    def letterCasePermutation(self, s: str) -> List[str]:
        return [s, s]
""",
        },
    ),
}


USER_784_SOLUTION_SOURCE = """\
class Solution:
    def letterCasePermutation(self, s: str) -> list[str]:
        result = []
        astr = ""
        def loop(i,astr):
            if i >= len(s):
                result.append(astr)
                return
            if s[i].isdigit():
                astr += s[i]
                loop(i+1,astr)
            else:
                astr += s[i].lower()
                loop(i+1,astr)
                astr = astr[:-1]
                astr += s[i].upper()
                loop(i+1,astr)
        
        loop(0,astr)
        return result
"""


def get_oracle(slug: str) -> PresetOracle:
    """Return the PresetOracle for a canonical preset slug."""
    if slug not in ORACLES:
        raise KeyError(f"No oracle defined for preset slug {slug!r}")
    return ORACLES[slug]


def check_official_constraints(
    slug: str,
    inputs: tuple[Any, ...],
    n: int,
    stratum: str,
) -> None:
    """Verify every numeric and structural LeetCode constraint for a preset."""
    assert isinstance(inputs, tuple), f"{slug} ({stratum}): inputs must be tuple"

    if slug == "two-sum":
        assert len(inputs) == 2
        nums, target = inputs
        _assert_int_list(nums, min_len=2, max_len=10_000, low=-10**9, high=10**9)
        assert len(nums) == n
        assert _is_strict_int(target) and -10**9 <= target <= 10**9
        seen: dict[int, int] = {}
        found = False
        for i, v in enumerate(nums):
            if target - v in seen:
                found = True
                break
            seen[v] = i
        assert found, f"two-sum ({stratum}): no valid index pair sums to {target}"
        return

    if slug == "3sum":
        assert len(inputs) == 1
        (nums,) = inputs
        _assert_int_list(nums, min_len=3, max_len=3000, low=-100_000, high=100_000)
        assert len(nums) == n
        return

    if slug == "valid-parentheses":
        assert len(inputs) == 1
        (s,) = inputs
        assert isinstance(s, str)
        assert 1 <= len(s) <= 10_000
        assert len(s) == n
        assert all(ch in "()[]{}" for ch in s)
        return

    if slug == "merge-two-sorted-lists":
        assert len(inputs) == 2
        list1, list2 = inputs
        vals1 = linked_list_to_list(list1) if list1 is not None else []
        vals2 = linked_list_to_list(list2) if list2 is not None else []
        # Degenerate stratum intentionally puts all n nodes in one list
        # (the other empty), so the per-list official cap of 50 is
        # exceeded on that single list when n > 50.
        _per_list_cap = 100 if stratum == "degenerate" else 50
        assert len(vals1) <= _per_list_cap and len(vals2) <= _per_list_cap
        assert len(vals1) + len(vals2) == n
        assert 1 <= len(vals1) + len(vals2) <= 100
        for label, vals in (("list1", vals1), ("list2", vals2)):
            for idx, v in enumerate(vals):
                assert _is_strict_int(v) and -100 <= v <= 100, (
                    f"{label}[{idx}]={v!r} out of [-100, 100]"
                )
            assert all(vals[i] <= vals[i + 1] for i in range(len(vals) - 1)), (
                f"{label} is not sorted non-decreasingly"
            )
        return

    if slug == "remove-duplicates-from-sorted-array":
        assert len(inputs) == 1
        (nums,) = inputs
        _assert_int_list(nums, min_len=1, max_len=30_000, low=-100, high=100)
        assert len(nums) == n
        assert all(nums[i] <= nums[i + 1] for i in range(len(nums) - 1)), (
            "nums must be non-decreasing"
        )
        return

    if slug == "search-in-rotated-sorted-array":
        assert len(inputs) == 2
        nums, target = inputs
        _assert_int_list(nums, min_len=1, max_len=5000, low=-10_000, high=10_000)
        assert len(nums) == n
        assert len(set(nums)) == len(nums), "nums elements must be unique"
        drops = sum(
            1 for i in range(len(nums)) if nums[i] > nums[(i + 1) % len(nums)]
        )
        assert drops <= 1, f"nums is not a rotated sorted array (drops={drops})"
        assert _is_strict_int(target) and -10_000 <= target <= 10_000
        return

    if slug == "group-anagrams":
        assert len(inputs) == 1
        (strs,) = inputs
        assert isinstance(strs, list) and 1 <= len(strs) <= 10_000
        assert len(strs) == n
        for idx, s in enumerate(strs):
            assert isinstance(s, str), f"strs[{idx}] must be str"
            assert 0 <= len(s) <= 100, f"len(strs[{idx}])={len(s)} > 100"
            assert all("a" <= ch <= "z" for ch in s), (
                f"strs[{idx}]={s!r} contains non-lowercase-ascii chars"
            )
        return

    if slug == "maximum-subarray":
        assert len(inputs) == 1
        (nums,) = inputs
        _assert_int_list(nums, min_len=1, max_len=100_000, low=-10_000, high=10_000)
        assert len(nums) == n
        return

    if slug == "merge-intervals":
        assert len(inputs) == 1
        (intervals,) = inputs
        assert isinstance(intervals, list) and 1 <= len(intervals) <= 10_000
        assert len(intervals) == n
        for idx, pair in enumerate(intervals):
            assert isinstance(pair, list) and len(pair) == 2, (
                f"intervals[{idx}] must be 2-element list"
            )
            start, end = pair
            assert _is_strict_int(start) and _is_strict_int(end)
            assert 0 <= start <= end <= 10_000, (
                f"intervals[{idx}]={pair!r} violates 0 <= start <= end <= 10000"
            )
        return

    if slug == "validate-binary-search-tree":
        assert len(inputs) == 1
        (root,) = inputs
        vals = _collect_tree_values(root, max_nodes=10_000, low=_I32_MIN, high=_I32_MAX)
        assert 1 <= len(vals) <= 10_000
        assert len(vals) == n
        return

    if slug == "maximum-depth-of-binary-tree":
        assert len(inputs) == 1
        (root,) = inputs
        vals = _collect_tree_values(root, max_nodes=10_000, low=-100, high=100)
        assert 0 <= len(vals) <= 10_000
        assert len(vals) == n
        return

    if slug == "best-time-to-buy-and-sell-stock":
        assert len(inputs) == 1
        (prices,) = inputs
        _assert_int_list(
            prices, min_len=1, max_len=100_000, low=0, high=10_000, label="prices"
        )
        assert len(prices) == n
        return

    if slug == "linked-list-cycle":
        assert len(inputs) == 1
        (head,) = inputs
        vals = _collect_linked_list_values_allowing_cycle(
            head, max_nodes=10_000, low=-100_000, high=100_000
        )
        assert 0 <= len(vals) <= 10_000
        assert len(vals) == n
        return

    if slug == "house-robber":
        assert len(inputs) == 1
        (nums,) = inputs
        _assert_int_list(nums, min_len=1, max_len=100, low=0, high=400)
        assert len(nums) == n
        return

    if slug == "number-of-islands":
        assert len(inputs) == 1
        (grid,) = inputs
        assert isinstance(grid, list) and 1 <= len(grid) <= 300
        cols = len(grid[0])
        assert 1 <= cols <= 300
        assert len(grid) * cols <= 90_000
        for r, row in enumerate(grid):
            assert isinstance(row, list) and len(row) == cols, (
                f"grid[{r}] is not rectangular"
            )
            for c, cell in enumerate(row):
                assert isinstance(cell, str) and cell in ("0", "1"), (
                    f"grid[{r}][{c}]={cell!r} must be '0' or '1'"
                )
        return

    if slug == "reverse-linked-list":
        assert len(inputs) == 1
        (head,) = inputs
        vals = linked_list_to_list(head) if head is not None else []
        assert 0 <= len(vals) <= 5000
        assert len(vals) == n
        for idx, v in enumerate(vals):
            assert _is_strict_int(v) and -5000 <= v <= 5000, (
                f"node[{idx}].val={v!r} out of [-5000, 5000]"
            )
        return

    if slug == "course-schedule":
        assert len(inputs) == 2
        num_courses, prerequisites = inputs
        assert _is_strict_int(num_courses) and 1 <= num_courses <= 2000
        assert num_courses == n
        assert isinstance(prerequisites, list) and len(prerequisites) <= 5000
        seen_edges: set[tuple[int, int]] = set()
        for idx, pair in enumerate(prerequisites):
            assert isinstance(pair, list) and len(pair) == 2, (
                f"prerequisites[{idx}] must be 2-element list"
            )
            a, b = pair
            assert _is_strict_int(a) and _is_strict_int(b)
            assert 0 <= a < num_courses and 0 <= b < num_courses
            assert (a, b) not in seen_edges, f"Duplicate prerequisite {(a, b)}"
            seen_edges.add((a, b))
        return

    if slug == "course-schedule-ii":
        assert len(inputs) == 2
        num_courses, prerequisites = inputs
        assert _is_strict_int(num_courses) and 1 <= num_courses <= 2000
        assert num_courses == n
        max_edges = num_courses * (num_courses - 1)
        assert isinstance(prerequisites, list) and len(prerequisites) <= max_edges
        seen_edges_ii: set[tuple[int, int]] = set()
        for idx, pair in enumerate(prerequisites):
            assert isinstance(pair, list) and len(pair) == 2, (
                f"prerequisites[{idx}] must be 2-element list"
            )
            a, b = pair
            assert _is_strict_int(a) and _is_strict_int(b)
            assert 0 <= a < num_courses and 0 <= b < num_courses
            assert a != b, f"Self-loop prerequisite [{a}, {b}] invalid in LC 210"
            assert (a, b) not in seen_edges_ii, f"Duplicate prerequisite {(a, b)}"
            seen_edges_ii.add((a, b))
        return

    if slug == "kth-largest-element-in-an-array":
        assert len(inputs) == 2
        nums, k = inputs
        _assert_int_list(nums, min_len=1, max_len=100_000, low=-10_000, high=10_000)
        assert len(nums) == n
        assert _is_strict_int(k) and 1 <= k <= len(nums)
        return

    if slug == "contains-duplicate":
        assert len(inputs) == 1
        (nums,) = inputs
        _assert_int_list(nums, min_len=1, max_len=100_000, low=-10**9, high=10**9)
        assert len(nums) == n
        return

    if slug == "product-of-array-except-self":
        assert len(inputs) == 1
        (nums,) = inputs
        _assert_int_list(nums, min_len=2, max_len=100_000, low=-30, high=30)
        assert len(nums) == n
        prefix = 1
        for i, v in enumerate(nums):
            prefix *= v
            assert _I32_MIN <= prefix <= _I32_MAX, (
                f"Prefix product overflow at index {i}: {prefix}"
            )
        suffix = 1
        for i in range(len(nums) - 1, -1, -1):
            suffix *= nums[i]
            assert _I32_MIN <= suffix <= _I32_MAX, (
                f"Suffix product overflow at index {i}: {suffix}"
            )
        return

    if slug == "move-zeroes":
        assert len(inputs) == 1
        (nums,) = inputs
        _assert_int_list(nums, min_len=1, max_len=10_000, low=_I32_MIN, high=_I32_MAX)
        assert len(nums) == n
        return

    if slug == "longest-increasing-subsequence":
        assert len(inputs) == 1
        (nums,) = inputs
        _assert_int_list(nums, min_len=1, max_len=2500, low=-10_000, high=10_000)
        assert len(nums) == n
        return

    if slug == "binary-search":
        assert len(inputs) == 2
        nums, target = inputs
        _assert_int_list(nums, min_len=1, max_len=10_000, low=-9999, high=9999)
        assert len(nums) == n
        assert all(nums[i] < nums[i + 1] for i in range(len(nums) - 1)), (
            "binary-search nums must be strictly increasing"
        )
        assert _is_strict_int(target) and -9999 <= target <= 9999
        return

    if slug == "daily-temperatures":
        assert len(inputs) == 1
        (temperatures,) = inputs
        _assert_int_list(
            temperatures,
            min_len=1,
            max_len=100_000,
            low=30,
            high=100,
            label="temperatures",
        )
        assert len(temperatures) == n
        return

    if slug == "letter-case-permutation":
        assert len(inputs) == 1
        (s,) = inputs
        assert isinstance(s, str), f"s must be str, got {type(s).__name__}"
        assert 1 <= len(s) <= 12, f"len(s)={len(s)} out of bounds [1, 12]"
        assert len(s) == n, f"len(s)={len(s)} != n={n}"
        assert all(
            ("0" <= ch <= "9") or ("a" <= ch <= "z") or ("A" <= ch <= "Z")
            for ch in s
        ), f"letter-case-permutation ({stratum}): invalid char in {s!r}"
        return

    raise AssertionError(f"Unknown preset slug {slug!r}")
