from __future__ import annotations

from collections import deque
from typing import List


class Solution:
    """FIFO queue simulation using collections.deque.popleft() (O(N) overall)."""

    def processQueue(self, tasks: List[int]) -> int:
        queue = deque(tasks)
        checksum = 0
        step = 1
        while queue:
            item = queue.popleft()
            checksum = (checksum + item * step) % 1_000_000_007
            step += 1
        return checksum
