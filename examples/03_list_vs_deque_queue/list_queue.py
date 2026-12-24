from __future__ import annotations

from typing import List


class Solution:
    """FIFO queue simulation using Python list.pop(0) (O(N^2) overall)."""

    def processQueue(self, tasks: List[int]) -> int:
        queue = list(tasks)
        checksum = 0
        step = 1
        while queue:
            item = queue.pop(0)
            checksum = (checksum + item * step) % 1_000_000_007
            step += 1
        return checksum
