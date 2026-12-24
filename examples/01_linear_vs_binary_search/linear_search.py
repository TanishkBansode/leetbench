from __future__ import annotations

from typing import List


class Solution:
    """Linear scan search over a sorted list."""

    def search(self, nums: List[int], target: int) -> int:
        for idx, value in enumerate(nums):
            if value == target:
                return idx
        return -1
