# LeetBench

A local, standard-library-first scientific benchmarking CLI and Python API for Python LeetCode solutions on **macOS (Apple Silicon)** (Python `>= 3.11`).

LeetBench lets you drop unmodified LeetCode `Solution` files next to a small `config.py` input generator, verify correctness across stratified inputs, measure isolated execution times and Python allocations, fit empirical scaling models, inspect static AST anti-patterns and `cProfile` hotspots, and compare two implementations head-to-head.

---

## 1. What LeetBench Does & Cannot Reliably Determine

### What LeetBench Does
- **Zero-edit `Solution` discovery**: Loads a `Solution` class and resolves its public method automatically (or via `--method`), providing standard LeetCode convenience imports (`ListNode`, `TreeNode`, `GraphNode`, `List`, `Dict`, `deque`, `heapq`, etc.) without masking your own definitions.
- **Stratified, deterministic input generation**: Supports built-in generators (`gen_list`, `gen_linked_list`, `gen_binary_tree`, `gen_bst`, `gen_graph`, `gen_matrix`) across strata such as `random`, `sorted`, `reverse_sorted`, `repeated`, `degenerate`, and `adversarial`.
- **Clean measurement hygiene**: Separates input generation, deep cloning (`clone_value`), `gc.collect()`, validation, `tracemalloc`, and `cProfile` from the timed execution window. Fresh `Solution()` instances and cloned arguments prevent input mutation or `self.*` state from leaking across samples.
- **Subprocess & hard-timeout isolation**: Runs benchmark phases inside isolated `python3 -m leetbench._worker` subprocesses with `os.killpg(..., SIGKILL)` cleanup on timeout so infinite loops never hang the CLI.
- **Differential testing & interleaved comparisons**: Verifies equivalence (or custom `validate` / `compare_outputs` rules for problems with multiple valid outputs) before interleaving `A/B` and `B/A` timing rounds.

### What LeetBench Cannot Reliably Determine
- **Empirical scaling is NOT a mathematical proof**: Fitting `O(1)`, `O(log N)`, `O(sqrt N)`, `O(N)`, `O(N log N)`, `O(N^2)`, or `O(N^3)` over finite sizes describes *observed* behavior on those sizes and strata only. When sizes are too narrow, noisy, or ambiguous, LeetBench explicitly reports `"inconclusive"` rather than guessing.
- **`tracemalloc` is NOT total process RSS or LeetCode memory**: `tracemalloc` tracks **Python-level heap allocations** (current delta and peak traced bytes inside the call). It excludes the Python interpreter baseline, shared libraries, OS process RSS, and C-extension buffers not routed through Python's allocator, and cannot match LeetCode's online-judge memory numbers.
- **Zero AST warnings does NOT mean optimal code**: Static AST checks (`list.pop(0)` in loops, slicing in loops, linear `in` checks, repeated sorting, copying, recursive slicing, loop allocations) are heuristic warnings only. Clean code can still have suboptimal algorithmic complexity.
- **Sub-microsecond timings on Apple Silicon**: On macOS `arm64`, `time.perf_counter_ns()` advances in ~41.67 ns (24 MHz counter) ticks. Tiny or overlapping-IQR differences (`< 500 ns` absolute difference, `< 5%` relative difference, or overlapping IQRs) are marked `"inconclusive"` rather than overstated as wins.
- **Local hardware != LeetCode judge**: Your Apple Silicon CPU, Python version, thermal state, and background load differ from LeetCode's judge containers.

---

## 2. Installation on macOS (Apple Silicon)

LeetBench requires **Python >= 3.11** and has **zero runtime third-party dependencies** (`pytest >= 8.0` is an optional dev dependency).

```bash
cd /Users/tanishkbansode/projects/cp-bench

# Optional: create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install LeetBench in editable mode
python3 -m pip install --no-build-isolation -e .

# Verify CLI installation
leetbench --help
```

To install with `pytest` for running the test suite:

```bash
python3 -m pip install --no-build-isolation -e ".[dev]"
python3 -m pytest -v
```

---

## 3. CLI Usage

### `leetbench run`
Benchmark a single `Solution` implementation:

```bash
leetbench run <solution.py> --config <config.py> [OPTIONS]
```

Options:
- `--config PATH` *(required)*: Path to the benchmark `config.py`.
- `--method NAME`: Explicit `Solution` method name (required if `Solution` defines multiple public methods).
- `--samples INT`: Timed samples per `(size, stratum)` (default: `15`, must be `>= 1`).
- `--warmup INT`: Untimed warmup iterations per `(size, stratum)` (default: `3`, must be `>= 0`).
- `--seed INT`: Base deterministic RNG seed (default: `42`).
- `--timeout FLOAT`: Hard timeout in seconds per isolated worker (default: `10.0`, must be `> 0`).
- `--strata STRATA`: Comma-separated stratum names (e.g., `random,sorted,degenerate`).
- `--no-profile`: Disable `cProfile` hotspot collection.
- `--json`: Print the structured JSON report to `stdout` instead of the 5-section text report.
- `--json-out PATH`: Write the structured JSON report to `PATH` (still prints the text report to `stdout` unless `--json` is also set).

### `leetbench compare`
Differentially test and benchmark two `Solution` implementations head-to-head:

```bash
leetbench compare <solution_a.py> <solution_b.py> --config <config.py> [OPTIONS]
```

Options include all `run` options plus:
- `--method NAME`: Explicit method name for both Solution A and Solution B (unless overridden).
- `--method-a NAME`: Explicit method name for Solution A.
- `--method-b NAME`: Explicit method name for Solution B.

### Exit Codes
| Code | Meaning |
|---:|---|
| `0` | Completed cleanly (including when scaling or comparison winner is `"inconclusive"`). |
| `1` | Unexpected internal error. |
| `2` | Invalid CLI arguments, missing files, or invalid numeric flags (`--samples < 1`, `--warmup < 0`, `--timeout <= 0`). |
| `3` | `ConfigValidationError` (missing/invalid `SIZES`, bad `generate`, arity mismatch, non-tuple return). |
| `4` | `SolutionDiscoveryError` (missing `Solution`, ambiguous methods without `--method`, missing requested method). |
| `5` | `DifferentialMismatchError` (`solution_a` and `solution_b` disagree, or `validate` failed). |
| `6` | `BenchmarkTimeoutError` (isolated worker killed after `--timeout`). |
| `7` | `BenchmarkRuntimeError` (user solution or config raised an exception at runtime). |

---

## 4. Custom Input Generators & LeetCode Structures

### `config.py` Contract
A benchmark configuration file is a standard Python module exporting:

- `SIZES` *(required)*: Non-empty `list` or `tuple` of unique, strictly positive `int`s (e.g., `[250, 500, 1000, 2000]`). For reliable complexity fitting, include at least 4 sizes spanning a `>= 4x` dynamic range.
- `generate` *(required)*: Callable taking either `(n, rng)` or `(n, rng, stratum)` and returning a **`tuple` of positional arguments** matching your `Solution` method signature (for single-argument methods, return `(arg,)` with a trailing comma!).
- `STRATA` *(optional)*: Non-empty `list`/`tuple` of stratum names. Defaults to `("random", "sorted", "reverse_sorted", "repeated", "degenerate", "adversarial")` when `generate` takes 3 arguments, or `["default"]` when `generate` takes 2 arguments.
- `INPUT_TYPE` *(optional)*: Descriptive string shown in reports and JSON output (e.g., `"sorted_list_and_target"`).
- `validate(inputs, output)` or `validate(orig_inputs, output, final_inputs)` *(optional)*:
  - `inputs`, `orig_inputs`, and `final_inputs` are always argument **tuples** (the same shape returned by `generate`), never unpacked.
  - With the 2-arg form `validate(inputs, output)`: `inputs` is `final_inputs` when `output is None` (in-place mutating algorithms), and `orig_inputs` otherwise.
  - Returning `False` raises `DifferentialMismatchError` (exit code `5`).
- `compare_outputs(orig_inputs, out_a, out_b)` or `compare_outputs(orig_inputs, out_a, final_a, out_b, final_b)` *(optional)*:
  - Custom equivalence rule when multiple valid outputs exist for the same input.

### Built-in Generators (`leetbench.generators`)
All built-in generators are deterministic given `(n, rng, stratum)`:
- `gen_list(n, rng, stratum="random", *, low=0, high=None) -> list[int]`
- `gen_linked_list(n, rng, stratum="random", *, cycle=False) -> ListNode | None`
- `gen_binary_tree(n, rng, stratum="random") -> TreeNode | None`
- `gen_bst(n, rng, stratum="random") -> TreeNode | None`
- `gen_graph(n, rng, stratum="random", *, directed=False, edge_factor=2) -> list[list[int]]`
- `gen_matrix(n, rng, stratum="random", *, low=0, high=100) -> list[list[int]]`

### LeetCode Structures & Helpers (`leetbench.structures`)
- `ListNode(val=0, next=None)` with `list_to_linked_list(values, *, cycle_pos=-1)` and `linked_list_to_list(head)`
- `TreeNode(val=0, left=None, right=None)` with `list_to_tree(values)` and `tree_to_list(root)`
- `GraphNode(val=0, neighbors=None)`
- Iterative, recursion-safe `clone_value(val)` and cycle-isomorphic `values_equal(a, b)`

---

## 5. Python API Usage

Importing `leetbench` has zero side effects and never launches benchmarks at import time:

```python
from leetbench import (
    compare_solutions,
    format_compare_report,
    format_run_report,
    run_benchmark,
    to_json_dict,
)

# Single-solution benchmark
run_res = run_benchmark(
    "examples/02_quadratic_vs_linear/linear_two_sum.py",
    "examples/02_quadratic_vs_linear/config.py",
    samples=15,
    warmup=3,
    seed=42,
    timeout=10.0,
    profile=True,
)
print(format_run_report(run_res))
json_payload = to_json_dict(run_res)

# Head-to-head comparison
cmp_res = compare_solutions(
    "examples/02_quadratic_vs_linear/linear_two_sum.py",
    "examples/02_quadratic_vs_linear/quadratic_two_sum.py",
    "examples/02_quadratic_vs_linear/config.py",
    samples=15,
    warmup=3,
)
print(format_compare_report(cmp_res))
```

You can also use standalone helpers directly:
- `load_solution(path, method=None) -> LoadedSolution`
- `load_config(path, strata=None) -> LoadedConfig`
- `validate_generator_compatibility(solution_info, config, seed=42) -> None`
- `fit_complexity(points, stratum="default", iqrs_ns=None) -> ScalingResult`
- `analyze_ast(file_path) -> list[DiagnosticWarning]`

---

## 6. Interpreting the 5-Section Report & JSON Schema

Both `leetbench run` and `leetbench compare` produce a human-readable report with **5 fixed numbered sections**:

1. **`1. Overview`**: Solution signatures, file paths, sizes, strata, sampling/timeout settings, and validation or differential correctness summary.
2. **`2. Performance measurements`**: Per-`(size, stratum)` timing statistics (`median`, `IQR`, `[q25..q75]`, `min`, `p95`, `max`), `tracemalloc` current/peak allocations (with explicit disclaimer that it is Python traced heap allocations, not process RSS or LeetCode memory), and head-to-head speedup + statistical significance (`faster`, `statistically_meaningful`).
3. **`3. Scaling analysis`**: Empirical classification (`O(1)`..`O(N^3)` or `inconclusive`), `R²`, `NRMSE`, `BIC`, underlying `(N, median)` data points, inconclusive reasons when applicable, and the explicit non-proof disclaimer.
4. **`4. Code diagnostics`**: Static AST warnings (`LOOP_POP_ZERO`, `LOOP_SLICE`, `LOOP_LINEAR_MEMBERSHIP`, `LOOP_REPEATED_SORT`, `LOOP_COPY`, `RECURSIVE_SLICE`, `LOOP_ALLOCATION`), the non-optimality disclaimer, and top `cProfile` hotspots (when profiling is enabled).
5. **`5. Conclusions`**: Plain-language summary paired with technical findings.

### JSON Schema (`to_json_dict` / `--json` / `--json-out`)
Top-level keys:
- `schema_version`: `"1.0"`
- `report_type`: `"run"` or `"compare"`
- For `"run"`: `solution`, `config`, `validation_passed`, `cases_validated`, `measurements`, `scaling`, `diagnostics`, `diagnostics_note`, `profile`, `conclusions`.
- For `"compare"`: `solution_a`, `solution_b`, `config`, `differential`, `comparisons`, `scaling_a`, `scaling_b`, `diagnostics_a`, `diagnostics_b`, `diagnostics_note`, `profile_a`, `profile_b`, `overall_winner`, `overall_speedup`, `conclusions`.

---

## 7. Copy-Pasteable End-to-End Examples

All four examples live under `examples/` and run cleanly out of the box:

### Example 1: Linear Search vs. Binary Search (`O(N)` vs. `O(log N)`)
```bash
leetbench compare \
  examples/01_linear_vs_binary_search/binary_search.py \
  examples/01_linear_vs_binary_search/linear_search.py \
  --config examples/01_linear_vs_binary_search/config.py
```

### Example 2: Quadratic vs. Linear Two Sum (`O(N^2)` vs. `O(N)`)
```bash
leetbench run \
  examples/02_quadratic_vs_linear/linear_two_sum.py \
  --config examples/02_quadratic_vs_linear/config.py

leetbench compare \
  examples/02_quadratic_vs_linear/linear_two_sum.py \
  examples/02_quadratic_vs_linear/quadratic_two_sum.py \
  --config examples/02_quadratic_vs_linear/config.py \
  --json-out /tmp/two_sum_compare.json
```

### Example 3: Python `list.pop(0)` vs. `collections.deque.popleft()`
Demonstrates AST `LOOP_POP_ZERO` detection alongside `O(N^2)` vs. `O(N)` scaling:

```bash
leetbench compare \
  examples/03_list_vs_deque_queue/deque_queue.py \
  examples/03_list_vs_deque_queue/list_queue.py \
  --config examples/03_list_vs_deque_queue/config.py
```

### Example 4: Multiple Valid Outputs (Topological Sort: Kahn's BFS vs. DFS)
Demonstrates `validate` and `compare_outputs` when two correct algorithms return different valid topological orderings:

```bash
leetbench compare \
  examples/04_multiple_valid_outputs/solution_a.py \
  examples/04_multiple_valid_outputs/solution_b.py \
  --config examples/04_multiple_valid_outputs/config.py \
  --json
```
