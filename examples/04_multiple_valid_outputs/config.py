from __future__ import annotations

import random

INPUT_TYPE = "dag_course_prerequisites"
SIZES = [100, 300, 900, 2000]
STRATA = ["random", "degenerate"]
MIN_N = 1
OFFICIAL_MAX_N = 2000
OFFICIAL_CONSTRAINTS = {
    "numCourses_min": 1,
    "numCourses_max": 2000,
    "edges_max": 5000,
}


def generate(n: int, rng: random.Random, stratum: str) -> tuple[int, list[list[int]]]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"Course Schedule II requires n >= 1, got {n!r}")

    if stratum == "degenerate":
        # Edgeless graph: any permutation of 0..n-1 is a valid topological order.
        return (n, [])

    # Generate a sparse random DAG by orienting edges u -> v with u < v.
    target_edges = min(n * 2, 5000, (n * (n - 1)) // 2)
    seen: set[tuple[int, int]] = set()
    prerequisites: list[list[int]] = []
    attempts = 0
    max_attempts = max(target_edges * 8, 32)
    while len(prerequisites) < target_edges and attempts < max_attempts:
        attempts += 1
        u = rng.randrange(n)
        v = rng.randrange(n)
        if u == v:
            continue
        prereq, course = (u, v) if u < v else (v, u)
        if (course, prereq) in seen:
            continue
        seen.add((course, prereq))
        prerequisites.append([course, prereq])
    return (n, prerequisites)


def _is_valid_topological_order(
    num_courses: int,
    prerequisites: list[list[int]],
    order: list[int],
) -> bool:
    if not isinstance(order, list) or len(order) != num_courses:
        return False
    pos = [-1] * num_courses
    for idx, node in enumerate(order):
        if (
            isinstance(node, bool)
            or not isinstance(node, int)
            or node < 0
            or node >= num_courses
            or pos[node] != -1
        ):
            return False
        pos[node] = idx
    for course, prereq in prerequisites:
        if pos[prereq] >= pos[course]:
            return False
    return True


def validate(inputs: tuple[int, list[list[int]]], output: list[int]) -> bool:
    num_courses, prerequisites = inputs
    return _is_valid_topological_order(num_courses, prerequisites, output)


def compare_outputs(
    orig_inputs: tuple[int, list[list[int]]],
    out_a: list[int],
    out_b: list[int],
) -> bool:
    num_courses, prerequisites = orig_inputs
    return _is_valid_topological_order(
        num_courses, prerequisites, out_a
    ) and _is_valid_topological_order(num_courses, prerequisites, out_b)
