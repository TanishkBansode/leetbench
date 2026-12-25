from __future__ import annotations

import random

from leetbench.generators import DEFAULT_STRATA, gen_dag_edges, validate_stratum
from leetbench.problems.spec import ProblemSpec
from leetbench.validators import compare_topological_order, validate_topological_order

_STANDALONE_IMPORTS: tuple[str, ...] = (
    "from leetbench.generators import gen_dag_edges, validate_stratum",
)


def generate(
    n: int, rng: random.Random, stratum: str = "random"
) -> tuple[int, list[list[int]]]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(
            f"n must be an integer >= 1 for course-schedule-ii, got {n!r}"
        )
    validate_stratum(stratum)

    if n == 1:
        return (1, [])

    max_edges = min(5000, n * (n - 1))

    if stratum == "adversarial":
        cycle_len = min(n, max_edges)
        edges = [[(i + 1) % cycle_len, i] for i in range(cycle_len)]
        return (n, edges)

    if stratum == "random" and rng.random() < 0.25:
        edges = gen_dag_edges(n, rng, "random", edge_factor=2, max_edges=max(0, max_edges - 1))
        seen = {(a, b) for a, b in edges}
        if edges:
            a, b = rng.choice(edges)
            if (b, a) not in seen and len(edges) < max_edges:
                edges.append([b, a])
                return (n, edges)
        return (n, [[0, 1], [1, 0]])

    return (n, gen_dag_edges(n, rng, stratum, edge_factor=2, max_edges=max_edges))


PROBLEM_SPEC = ProblemSpec(
    id=210,
    slug="course-schedule-ii",
    title="Course Schedule II",
    difficulty="Medium",
    kind="graph",
    tags=("depth-first-search", "breadth-first-search", "graph", "topological-sort"),
    lists=("neetcode-150", "top-interview-150"),
    aliases=("course_schedule_ii", "findOrder"),
    method="findOrder",
    param_names=("numCourses", "prerequisites"),
    param_types=("int", "List[List[int]]"),
    return_type="List[int]",
    prelude=(),
    input_type="course_prerequisites",
    n_meaning="numCourses",
    official_constraints={
        "min_n": 1,
        "max_n": 2000,
        "max_edges_formula": "n*(n-1)",
    },
    min_n=1,
    official_max_n=2000,
    default_sizes=(50, 150, 350, 750),
    strata=DEFAULT_STRATA,
    generate=generate,
    validate=validate_topological_order,
    compare_outputs=compare_topological_order,
    recursive_prone=True,
    standalone_imports=_STANDALONE_IMPORTS,
)
