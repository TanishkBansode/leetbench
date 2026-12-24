from __future__ import annotations

from typing import List


class Solution:
    """Course Schedule II topological sort using iterative 3-color DFS post-order."""

    def findOrder(self, numCourses: int, prerequisites: List[List[int]]) -> List[int]:
        adj: list[list[int]] = [[] for _ in range(numCourses)]
        for course, prereq in prerequisites:
            adj[prereq].append(course)

        # 0 = unvisited, 1 = visiting, 2 = visited
        state = [0] * numCourses
        order: list[int] = []

        for start in range(numCourses):
            if state[start] != 0:
                continue
            stack: list[tuple[int, bool]] = [(start, False)]
            while stack:
                node, exiting = stack.pop()
                if exiting:
                    if state[node] == 1:
                        state[node] = 2
                        order.append(node)
                    continue
                if state[node] == 2:
                    continue
                if state[node] == 1:
                    return []
                state[node] = 1
                stack.append((node, True))
                for nxt in adj[node]:
                    if state[nxt] == 1:
                        return []
                    if state[nxt] == 0:
                        stack.append((nxt, False))

        order.reverse()
        return order
