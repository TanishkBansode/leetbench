from __future__ import annotations

from typing import List


class Solution:
    """Brute-force O(N^2) Two Sum implementation."""

    def twoSum(self, nums: List[int], target: int) -> List[int]:
        n = len(nums)
        for i in range(n):
            needed = target - nums[i]
            for j in range(i + 1, n):
                if nums[j] == needed:
                    return [i, j]
        return []
