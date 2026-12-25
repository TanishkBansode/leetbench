from __future__ import annotations

import random

from leetbench.generators import DEFAULT_STRATA, gen_dag_edges, validate_stratum
from leetbench.problems.spec import ProblemSpec
from leetbench.validators import validate_course_schedule

_STANDALONE_IMPORTS: tuple[str, ...] = (
    "from leetbench.generators import gen_dag_edges, validate_stratum",
)


def generate(
    n: int, rng: random.Random, stratum: str = "random"
) -> tuple[int, list[list[int]]]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(
            f"n must be an integer >= 1 for course-schedule, got {n!r}"
        )
    validate_stratum(stratum)

    if n == 1:
        return (1, [])

    if stratum == "adversarial":
        cycle_len = min(n, 5000)
        edges = [[(i + 1) % cycle_len, i] for i in range(cycle_len)]
        return (n, edges)

    if stratum == "random" and rng.random() < 0.5:
        edges = gen_dag_edges(n, rng, "random", edge_factor=2, max_edges=4999)
        seen = {(a, b) for a, b in edges}
        if edges:
            a, b = rng.choice(edges)
            if (b, a) not in seen:
                edges.append([b, a])
                return (n, edges)
        if (0, 1) not in seen and len(edges) < 5000:
            edges.append([0, 1])
            seen.add((0, 1))
        if (1, 0) not in seen and len(edges) < 5000:
            edges.append([1, 0])
        return (n, edges)

    return (n, gen_dag_edges(n, rng, stratum, edge_factor=2, max_edges=5000))


PROBLEM_SPEC = ProblemSpec(
    id=207,
    slug="course-schedule",
    title="Course Schedule",
    difficulty="Medium",
    kind="graph",
    tags=("depth-first-search", "breadth-first-search", "graph", "topological-sort"),
    lists=("blind-75", "neetcode-150", "grind-75", "top-interview-150"),
    aliases=("course_schedule", "canFinish"),
    method="canFinish",
    param_names=("numCourses", "prerequisites"),
    param_types=("int", "List[List[int]]"),
    return_type="bool",
    prelude=(),
    input_type="course_prerequisites",
    n_meaning="numCourses",
    official_constraints={
        "min_n": 1,
        "max_n": 2000,
        "max_edges": 5000,
    },
    min_n=1,
    official_max_n=2000,
    default_sizes=(50, 150, 350, 750),
    strata=DEFAULT_STRATA,
    generate=generate,
    validate=validate_course_schedule,
    compare_outputs=None,
    recursive_prone=True,
    standalone_imports=_STANDALONE_IMPORTS,
)
