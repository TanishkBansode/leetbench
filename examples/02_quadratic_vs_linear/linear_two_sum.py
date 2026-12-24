from __future__ import annotations

from typing import List


class Solution:
    """Hash-map O(N) Two Sum implementation."""

    def twoSum(self, nums: List[int], target: int) -> List[int]:
        seen: dict[int, int] = {}
        for idx, value in enumerate(nums):
            complement = target - value
            if complement in seen:
                return [seen[complement], idx]
            seen[value] = idx
        return []
