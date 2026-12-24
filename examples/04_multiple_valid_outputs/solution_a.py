from __future__ import annotations

from collections import deque
from typing import List


class Solution:
    """Course Schedule II topological sort using Kahn's BFS algorithm."""

    def findOrder(self, numCourses: int, prerequisites: List[List[int]]) -> List[int]:
        adj: list[list[int]] = [[] for _ in range(numCourses)]
        indegree = [0] * numCourses
        for course, prereq in prerequisites:
            adj[prereq].append(course)
            indegree[course] += 1

        queue: deque[int] = deque(
            node for node in range(numCourses) if indegree[node] == 0
        )
        order: list[int] = []
        while queue:
            cur = queue.popleft()
            order.append(cur)
            for nxt in adj[cur]:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    queue.append(nxt)

        return order if len(order) == numCourses else []
