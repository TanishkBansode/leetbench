from __future__ import annotations

from typing import List


class Solution:
    """Binary search over a sorted list."""

    def search(self, nums: List[int], target: int) -> int:
        lo = 0
        hi = len(nums) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            val = nums[mid]
            if val == target:
                return mid
            if val < target:
                lo = mid + 1
            else:
                hi = mid - 1
        return -1
