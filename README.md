# LeetBench

A local, standard-library-first scientific benchmarking CLI and Python API for Python LeetCode solutions on **macOS (Apple Silicon)** and **Linux** (Python `>= 3.10`).

LeetBench lets you drop unmodified LeetCode `Solution` files next to a small `config.py` input generator (or benchmark directly against 26 curated Tier-1 presets, 2,843 Tier-2 open-licensed dataset presets — 2,869 total — via `-p/--problem`, or 17 Tier-3 stratified templates via `--template`), verify correctness across stratified inputs, measure isolated execution times and Python allocations, fit empirical scaling models, inspect static AST anti-patterns and `cProfile` hotspots, and compare two implementations head-to-head.

---

## 1. What LeetBench Does & Cannot Reliably Determine

### What LeetBench Does
- **Zero-edit `Solution` discovery**: Loads a `Solution` class and resolves its public method automatically (or via `--method`), providing standard LeetCode convenience imports (`ListNode`, `TreeNode`, `GraphNode`, `List`, `Dict`, `deque`, `heapq`, etc.) without masking your own definitions.
- **Three-Tier Problem & Template Coverage (zero-network startup, lazy)**:
  - **Tier 1 (Curated)**: 26 curated presets (including Blind 75 / NeetCode 150 / Grind 75 / Top Interview 150 plus `#784 letter-case-permutation`) with zero-network N-parameterized generators, exact LeetCode constraints, and semantic validators/comparators.
  - **Tier 2 (Dataset)**: 2,843 additional Python problems (2,869 total with Tier 1) backed by the open-licensed `newfacade/LeetCodeDataset` (`Apache-2.0`). Bundled metadata works offline (`problems list`, `problems show --offline`), while static test cases and schemas are cached lazily on demand in SQLite (`leetbench problems sync`, `--offline`, `--unordered`, or `LEETBENCH_DATASET_DIR` for air-gapped runs).
  - **Tier 3 (Templates)**: 17 reusable stratified templates (`array`, `array-target`, `string-exp`, `tree`, `graph-dag`, etc.) via `--template <name>` and `leetbench templates list` for any unlisted or newly released problem.
- **Stratified, deterministic input generation**: Supports built-in generators (`gen_list`, `gen_unique_sorted_list`, `gen_rotated_sorted_list`, `gen_string`, `gen_string_list`, `gen_parens_string`, `gen_intervals`, `gen_dag_edges`, `gen_char_grid`, `gen_linked_list`, `gen_binary_tree`, `gen_bst`, `gen_graph`, `gen_matrix`) and `STRATA_GENERATORS` across strata such as `random`, `sorted`, `reverse_sorted`, `repeated`, `degenerate`, and `adversarial`.
- **Clean measurement hygiene**: Separates input generation, deep cloning (`clone_value`), `gc.collect()`, validation, `tracemalloc`, `cProfile`, and opcode tracing from the timed execution window. Calibrated inner-batch repetition (`~1 ms` per sample) pre-builds fresh `Solution()` instances and cloned arguments outside the timed loop with GC disabled only inside the timed window.
- **Bootstrap statistics & A/A noise calibration**: Resamples per-size timing distributions to surface scaling uncertainty, computes a bootstrap 95% confidence interval on the ratio of medians (`A / B`), and calibrates a live A/A noise floor so noisy cells do not trigger false winners.
- **Supplementary Python opcode counting**: Runs a separate, deterministically verified `sys.settrace` (`f_trace_opcodes`) pass over solution-file frames across two agreeing runs to complement wall-clock measurements.
- **Subprocess & hard-timeout isolation**: Runs benchmark phases inside isolated `python3 -m leetbench._worker` subprocesses with `os.killpg(..., SIGKILL)` cleanup on timeout so infinite loops never hang the CLI.
- **Differential testing & interleaved comparisons**: Verifies equivalence (or custom `validate` / `compare_outputs` rules for problems with multiple valid outputs) before interleaving `A/B` and `B/A` timing rounds.

### What LeetBench Cannot Reliably Determine
- **Empirical scaling is NOT a mathematical proof**: Fitting `O(1)`, `O(log N)`, `O(sqrt N)`, `O(N)`, `O(N log N)`, `O(N log^2 N)`, `O(N sqrt N)`, `O(N^2)`, `O(N^3)`, and (for small sizes) `O(2^N)`/`O(N*2^N)` over finite sizes describes *observed* behavior on those sizes and strata only. When sizes are too narrow, noisy, or bootstrap resampling fails to separate competing curves, LeetBench explicitly reports `"inconclusive"` rather than guessing.
- **Python opcodes exclude C built-ins & C extensions**: Separate-pass opcode counting measures Python bytecode instructions executed inside solution-file frames only. Built-in/C operations such as `sum()`, `sorted()`, or `list.sort()` execute in C without emitting Python opcodes in solution frames; opcode counts are strictly supplementary and never override wall-clock scaling.
- **`tracemalloc` is NOT total process RSS or LeetCode memory**: `tracemalloc` tracks **Python-level heap allocations** (current delta and peak traced bytes inside the call). It excludes the Python interpreter baseline, shared libraries, OS process RSS, and C-extension buffers not routed through Python's allocator, and cannot match LeetCode's online-judge memory numbers.
- **Zero AST warnings does NOT mean optimal code**: Static AST checks (`list.pop(0)` in loops, slicing in loops, linear `in` checks, repeated sorting, copying, recursive slicing, loop allocations) are heuristic warnings only. Clean code can still have suboptimal algorithmic complexity.
- **Bootstrap 95% CI, A/A noise floor, and majority verdicts**: On macOS `arm64` (Apple Silicon), `time.perf_counter_ns()` advances in ~41.67 ns (24 MHz counter) ticks; on Linux, it uses `CLOCK_MONOTONIC` (typically higher nominal resolution, still subject to OS scheduling jitter). Even with calibrated inner batching, two implementations only produce a winner at a `(size, stratum)` cell when the bootstrap 95% CI on `A / B` excludes `1.0x` and the relative effect exceeds the measured A/A noise floor. Overall `overall_winner` further requires a strict majority of meaningful cells and an overall geometric-mean speedup exceeding the A/A noise floor; if both sides win meaningful cells reaching the majority threshold it reports `"mixed"`, otherwise it stays `"inconclusive"`.
- **Local hardware != LeetCode judge**: Your local CPU (Apple Silicon, x86_64, ARM64), OS, Python version, thermal state, and background load differ from LeetCode's judge containers.
- **Single-process layout bias**: All samples for one `(size, stratum)` cell run inside one worker process, i.e. one heap layout and one `PYTHONHASHSEED`. Memory-layout and hash-seed effects can shift timings by a few percent between processes; treat close calls accordingly (there is currently no multi-process `--rigorous` mode).

---

## 2. Installation on macOS (Apple Silicon) & Linux

LeetBench requires **Python >= 3.10** and has **zero runtime third-party dependencies** (`pytest >= 8.0` is an optional dev dependency).

```bash
cd leetbench

# Optional: create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install LeetBench in editable mode
python3 -m pip install -e .

# Verify CLI installation
leetbench --help
```

To install with `pytest` for running the test suite:

```bash
python3 -m pip install -e ".[dev]"
python3 -m pytest -v
```

> **Note:** Passing `--no-build-isolation` to `pip install` is optional (useful in offline or air-gapped environments) and requires `setuptools >= 77.0` to already be installed in your Python environment.

---

## 3. CLI Usage

### `leetbench problems` & `leetbench templates`
Browse and inspect Tier-1 curated presets, Tier-2 dataset presets, and Tier-3 reusable templates without downloading datasets at browse time:

```bash
leetbench problems list [--tier {all,curated,dataset}] [--difficulty {easy,medium,hard}] [--search QUERY] [--limit N] [--tag TAG] [--list LIST] [--kind KIND] [--json] [--no-color]
leetbench problems show <ref> [--offline] [--json] [--no-color]
leetbench problems sync [--split {all,train,test}] [--force] [-v|--verbose] [--no-color]
leetbench templates list [--json] [--no-color]
```

- `problems list`: Filter by `--tier` (`all` default, `curated`, `dataset`), `--difficulty`, `--search`, `--limit`, `--tag`, `--list` (`blind-75`, `neetcode-150`, `grind-75`, `top-interview-150`), or `--kind`.
- `problems show <ref>`: Accepts problem ID (`1`, `#1`, `lc1`), slug (`two-sum`), alias (`twoSum`), or LeetCode URL (`https://leetcode.com/problems/two-sum/`). For Tier-2 dataset problems, displays bundled signature metadata and local SQLite cache status without triggering downloads (`--offline` supported).
- `problems sync`: Pre-warm the local SQLite dataset cache (`LEETBENCH_CACHE_DIR` / `XDG_CACHE_HOME`) from HuggingFace or a local `LEETBENCH_DATASET_DIR` directory.
- `templates list`: List all 17 built-in Tier-3 stratified input templates for unlisted problems.

### `leetbench init`
Scaffold a ready-to-edit `config.py` and sample `solution.py` template (from a Tier-1/Tier-2 preset via `-p/--problem`, or a Tier-3 template via `--template`):

```bash
leetbench init [directory] [-p REF | --template NAME] [--standalone] [--offline] [--force] [--solution-name solution.py] [--no-color]
```

Options:
- `directory`: Target directory to scaffold into (defaults to `.`).
- `-p`, `--problem REF`: Problem ID, slug, alias, or LeetCode URL (mutually exclusive with `--template`). Emits a thin wrapper importing `get_problem()` by default, plus a typed `Solution` stub.
- `--template NAME`: Tier-3 reusable template name (mutually exclusive with `-p/--problem`).
- `--standalone`: With `-p/--problem` or `--template`, emit a self-contained `config.py` without importing `leetbench.problems`.
- `--offline`: With `-p/--problem`, require locally cached Tier-2 dataset splits.
- `--solution-name NAME`: Filename for the generated sample solution (default: `solution.py`).
- `--force`: Overwrite existing `config.py` / solution files (otherwise existing files are preserved, and exiting with code `2` if all targets already exist).
- `--no-color`: Disable ANSI color styling.

### `leetbench run`
Benchmark a single `Solution` implementation:

```bash
leetbench run <solution.py> [--config <config.py> | -p <ref> | --template <name>] [OPTIONS]
```

Options:
- `-p`, `--problem REF`: Tier-1 or Tier-2 preset ID, slug, alias, or LeetCode URL (mutually exclusive with `--config` and `--template`).
- `--template NAME`: Tier-3 reusable stratified input template (mutually exclusive with `--config` and `-p/--problem`).
- `--config PATH` *(optional)*: Path to the benchmark `config.py`. Resolution order is `--config` / `-p/--problem` / `--template` -> auto-discovered nearby `config.py` -> exit code `2`.
- `--unordered`: Compare list outputs ignoring element ordering (for "any order" problems).
- `--offline`: Require locally cached Tier-2 dataset splits; fail fast instead of downloading.
- `--method NAME`: Explicit `Solution` method name (defaults to `spec.method` when `-p/--problem` is used and `--method` is omitted; otherwise required if `Solution` defines multiple public methods).
- `--sizes SIZES`: Comma-separated positive unique integers (e.g., `100,500,2000`). Enforces `s >= min_n` (`ConfigValidationError`, exit `3`) and warns on `stderr` if any `s > official_max_n`.
- `--recursion-limit INT`: Opt-in worker `sys.setrecursionlimit` override (`>= 50`). Recursive-prone presets cap `default_sizes` at `<= 750` out of the box; pass `--recursion-limit` when benchmarking larger recursive `--sizes`.
- `--samples INT`: Timed samples per `(size, stratum)` (default: `15`, must be `>= 1`).
- `--warmup INT`: Untimed warmup iterations per `(size, stratum)` (default: `3`, must be `>= 0`).
- `--seed INT`: Base deterministic RNG seed (default: `42`).
- `--timeout FLOAT`: Hard timeout in seconds per isolated worker (default: `10.0`, must be `> 0`).
- `--strata STRATA`: Comma-separated stratum names (e.g., `random,sorted,degenerate`).
- `--no-profile`: Disable `cProfile` hotspot collection.
- `-c`, `--compact`: Show a concise, at-a-glance summary report instead of the full 5-section report.
- `-v`, `--verbose`: Print every individual step-by-step progress line to `stderr`.
- `--no-color`: Disable ANSI color styling in terminal reports and progress lines (also respected automatically when `NO_COLOR` is set or output is not a TTY).
- `--json`: Print the structured JSON report to `stdout` instead of the 5-section text report.
- `--json-out PATH`: Write the structured JSON report to `PATH` (still prints the text report to `stdout` unless `--json` is also set).

> **Progress output:** By default, LeetBench displays a single-line live spinner on interactive TTYs (or deduplicated phase summaries when piped) on `stderr` and collapses to one completion line when finished, keeping `stdout` and `--json` output clean for piping. Pass `-v`/`--verbose` for step-by-step progress lines.

### `leetbench compare`
Differentially test and benchmark two `Solution` implementations head-to-head:

```bash
leetbench compare <solution_a.py> <solution_b.py> [--config <config.py> | -p <ref> | --template <name>] [OPTIONS]
```

Options include all `run` options (`-p/--problem`, `--template`, `--config`, `--sizes`, `--recursion-limit`, `-c/--compact`, `-v/--verbose`, etc.) plus:
- `--method NAME`: Explicit method name for both Solution A and Solution B (defaults to `spec.method` when `-p/--problem` is used, or `tpl_meta.method` when `--template` is used, and omitted).
- `--method-a NAME`: Explicit method name for Solution A (defaults to `--method`, `spec.method`, or `tpl_meta.method`).
- `--method-b NAME`: Explicit method name for Solution B (defaults to `--method`, `spec.method`, or `tpl_meta.method`).

### Exit Codes
| Code | Meaning |
|---:|---|
| `0` | Completed cleanly (including when scaling or comparison winner is `"inconclusive"`). |
| `1` | Unexpected internal error. |
| `2` | Invalid CLI arguments, missing files, unknown `-p/--problem` ref, mutually exclusive `--config` + `-p`, missing auto-discovered `config.py`, `init` refusal without `--force`, or invalid `--sizes`/`--recursion-limit`/`--samples`/`--warmup`/`--timeout`. |
| `3` | `ConfigValidationError` (invalid `SIZES`, bad `generate`, arity mismatch, non-tuple return). |
| `4` | `SolutionDiscoveryError` (missing `Solution`, ambiguous methods without `--method`, missing requested method). |
| `5` | `DifferentialMismatchError` (`solution_a` and `solution_b` disagree, or `validate` failed). |
| `6` | `BenchmarkTimeoutError` (isolated worker killed after `--timeout`). |
| `7` | `BenchmarkRuntimeError` (user solution or config raised an exception at runtime). |

---

## 4. Custom Input Generators & LeetCode Structures

### `config.py` Contract
A benchmark configuration file is a standard Python module exporting:

- `generate` *(required)*: Callable taking either `(n, rng)` or `(n, rng, stratum)` and returning a **`tuple` of positional arguments** matching your `Solution` method signature (for single-argument methods, return `(arg,)` with a trailing comma!).
- `SIZES` *(optional)*: Non-empty `list` or `tuple` of unique, strictly positive `int`s (e.g., `[250, 500, 1000, 2000, 4000]`). When omitted (or `None`), LeetBench uses an adaptive geometric ladder (`[25, 65, 160, 400, 1000, 2500, 6400, 16000]`) with a safe per-size time budget so slower algorithms stop cleanly without timing out. Explicit `SIZES` always overrides the adaptive ladder. For reliable complexity fitting, include at least 4 sizes spanning a `>= 4x` dynamic range.
- `STRATA` *(optional)*: Non-empty `list`/`tuple` of stratum names. Defaults to `("random", "sorted", "reverse_sorted", "repeated", "degenerate", "adversarial")` when `generate` takes 3 arguments, or `["default"]` when `generate` takes 2 arguments.
- `INPUT_TYPE` *(optional)*: Descriptive string shown in reports and JSON output (e.g., `"sorted_list_and_target"`).
- `validate(inputs, output)` or `validate(orig_inputs, output, final_inputs)` *(optional)*:
  - `inputs`, `orig_inputs`, and `final_inputs` are always argument **tuples** (the same shape returned by `generate`), never unpacked.
  - With the 2-arg form `validate(inputs, output)`: `inputs` is `final_inputs` when `output is None` (in-place mutating algorithms), and `orig_inputs` otherwise.
  - Returning `False` raises `DifferentialMismatchError` (exit code `5`).
- `compare_outputs(orig_inputs, out_a, out_b)` or `compare_outputs(orig_inputs, out_a, final_a, out_b, final_b)` *(optional)*:
  - Custom equivalence rule when multiple valid outputs exist for the same input.

### Built-in Generators, Strata, & Validators (`leetbench.generators`, `leetbench.validators`)
All built-in generators are deterministic given `(n, rng, stratum)`:
- `gen_list(n, rng, stratum="random", *, low=0, high=None) -> list[int]`
- `gen_unique_sorted_list(n, rng, stratum="random", *, low=-10_000, high=10_000) -> list[int]`
- `gen_rotated_sorted_list(n, rng, stratum="random", *, low=-10_000, high=10_000) -> list[int]`
- `gen_string(n, rng, stratum="random", *, alphabet="abcdefghijklmnopqrstuvwxyz") -> str`
- `gen_string_list(n, rng, stratum="random", *, word_len=5, alphabet="abc") -> list[str]`
- `gen_parens_string(n, rng, stratum="random") -> str`
- `gen_intervals(n, rng, stratum="random", *, low=0, high=None) -> list[list[int]]`
- `gen_dag_edges(n, rng, stratum="random", *, edge_factor=2, max_edges=None) -> list[list[int]]`
- `gen_char_grid(n, rng, stratum="random", *, chars=("0", "1"), fill_prob=0.45, max_dim=300) -> list[list[str]]`
- `gen_linked_list(n, rng, stratum="random", *, cycle=False, low=0, high=None) -> ListNode | None`
- `gen_binary_tree(n, rng, stratum="random", *, low=0, high=None) -> TreeNode | None`
- `gen_bst(n, rng, stratum="random") -> TreeNode | None`
- `gen_graph(n, rng, stratum="random", *, directed=False, edge_factor=2) -> list[list[int]]`
- `gen_matrix(n, rng, stratum="random", *, low=0, high=100) -> list[list[int]]`
- `STRATA_GENERATORS`: Named generator dictionary (e.g., `"list.random"`, `"list.adversarial"`, `"bst.skewed"`, `"graph.dag"`, `"char_grid.random"`) for declarative custom strata.
- `leetbench.validators`: Reusable 2-arg/3-arg validators and 3-arg/5-arg comparators (e.g., `validate_two_sum`, `validate_three_sum`, `compare_three_sum`, `validate_in_place_unique_prefix`, `compare_in_place_unique_prefix`, `validate_topological_order`, `compare_topological_order`, `compare_unordered_lists_of_lists`).

### Custom Config & Strata Builder API (`BenchmarkConfig`, `Stratum`)
Programmatically build, customize, export, and execute benchmark configs in isolated subprocesses:

```python
from leetbench import BenchmarkConfig, Stratum, run_benchmark
from leetbench.validators import validate_two_sum

# 1. Start from a curated preset and customize sizes/strata
cfg = (
    BenchmarkConfig.from_preset("two-sum")
    .with_sizes([100, 300, 900, 2700])
    .with_strata([
        "random",
        Stratum(name="sparse_sorted", generator="list.sorted"),
    ])
)
cfg.write_config("/tmp/custom_two_sum_config.py", standalone=True)

# 2. Or build from scratch with STRATA_GENERATORS or top-level functions
custom_cfg = BenchmarkConfig.from_strata(
    {"random": "list.random", "sorted": "list.sorted"},
    sizes=[100, 400, 1600, 6400],
    input_type="integer_list",
)
# Export config.py text or run directly in an isolated worker subprocess
config_source = custom_cfg.to_config_py()
res = run_benchmark("solution.py", custom_cfg, samples=10)
```

> **Note:** Custom callables passed to `Stratum`, `.with_validate()`, or `.with_compare_outputs()` must be `STRATA_GENERATORS` keys, `leetbench.*`/stdlib imports, or top-level functions defined in a file-backed module (lambdas and local closures fail fast with `ConfigValidationError`). Exported configs that reference such user-defined functions embed the **absolute local file path** (via `_load_callable_from_file`), so they are machine-local and will not run unchanged on another machine.

### Presets & Templates API (`leetbench.problems`, `leetbench.templates`, `leetbench.datasets`)
- `list_problems(tag=None, list_name=None, kind=None, tier=None, difficulty=None, search=None) -> list[ProblemMeta]`
- `resolve_problem_ref(ref) -> ProblemMeta`
- `parse_leetcode_url(url) -> str | None`
- `get_problem(ref, *, fetch_dataset=True, offline=False, include_cases=True, unordered=False) -> ProblemSpec`
- `sync_dataset_cache(splits=("train", "test"), force=False)` & `is_split_cached(split)`
- `list_templates() -> list[TemplateMeta]` & `get_template(name, *, unordered=False) -> BenchmarkConfig`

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

# Single-solution benchmark (explicit config or preset ref)
run_res = run_benchmark(
    "examples/02_quadratic_vs_linear/linear_two_sum.py",
    "examples/02_quadratic_vs_linear/config.py",  # or "preset:two-sum" / get_problem("two-sum")
    samples=15,
    warmup=3,
    seed=42,
    timeout=10.0,
    sizes=[250, 500, 1000, 2000],
    recursion_limit=None,
    profile=True,
    unordered=False,
    offline=False,
    progress=None,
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
- `load_config(path, *, sizes=None, strata=None) -> LoadedConfig`
- `discover_config(solution_paths, start_dir=None) -> Path`
- `validate_generator_compatibility(solution_info, config, seed=42) -> None`
- `fit_complexity(points, *, stratum="default", iqrs_ns=None, raw_samples_ns=None, bootstrap_iterations=300, bootstrap_seed=42, bootstrap_threshold=0.75) -> ScalingResult`
- `fit_opcode_scaling(points, stratum="default") -> ScalingResult`
- `analyze_ast(file_path) -> list[DiagnosticWarning]`

---

## 6. Interpreting the 5-Section Report & JSON Schema

Both `leetbench run` and `leetbench compare` produce a human-readable report with **5 fixed numbered sections** (styled with ANSI colors when writing to an interactive TTY unless `--no-color` or `NO_COLOR` is set):

1. **`1. Overview`**: Solution signatures, file paths, sizes (explicit or adaptive ladder), strata, sampling/timeout settings, measured A/A noise floor (for comparisons), and validation or differential correctness summary.
2. **`2. Performance measurements`**: Per-`(size, stratum)` timing statistics (`median`, `IQR`, `[q25..q75]`, `min`, `p95`, `max`, `inner_reps`), `tracemalloc` current/peak allocations (with explicit disclaimer that it is Python traced heap allocations, not process RSS or LeetCode memory), supplementary Python opcode counts (when within budget, with the C built-in/extension caveat), and head-to-head ratio `A/B`, 95% bootstrap CI, A/A floor, and plain-English verdict.
3. **`3. Scaling analysis`**: Empirical classification (`O(1)`..`O(N^3)` or `inconclusive`), `R²`, `NRMSE`, `BIC`, bootstrap support (`bootstrap_support` / `bootstrap_distribution`), underlying `(N, median)` data points, inconclusive reasons when applicable, and the explicit non-proof disclaimer.
4. **`4. Code diagnostics`**: Static AST warnings (`LOOP_POP_ZERO`, `LOOP_SLICE`, `LOOP_LINEAR_MEMBERSHIP`, `LOOP_REPEATED_SORT`, `LOOP_COPY`, `RECURSIVE_SLICE`, `LOOP_ALLOCATION`), the non-optimality disclaimer, and top `cProfile` hotspots (when profiling is enabled).
5. **`5. Conclusions`**: Plain-language summary paired with technical findings.

### JSON Schema (`to_json_dict` / `--json` / `--json-out`)
Top-level keys:
- `schema_version`: `"1.0"`
- `report_type`: `"run"` or `"compare"`
- For `"run"`: `solution`, `config`, `validation_passed`, `cases_validated`, `measurements`, `scaling`, `diagnostics`, `diagnostics_note`, `profile`, `conclusions`, `opcode_scaling`, `opcode_note`.
- For `"compare"`: `solution_a`, `solution_b`, `config`, `differential`, `comparisons`, `scaling_a`, `scaling_b`, `diagnostics_a`, `diagnostics_b`, `diagnostics_note`, `profile_a`, `profile_b`, `overall_winner`, `overall_speedup`, `conclusions`, `aa_noise_floor`, `opcode_scaling_a`, `opcode_scaling_b`, `opcode_note`.

---

## 7. Copy-Pasteable End-to-End Examples

All four examples live under `examples/` (examples 01, 02, and 04 align with official LeetCode problem constraints and include `OFFICIAL_CONSTRAINTS`, `MIN_N`, and `OFFICIAL_MAX_N` metadata; example 03 is a standalone Python data-structure microbenchmark):

### Example 1: Linear Search vs. Binary Search (`O(N)` vs. `O(log N)`)
Strictly increasing unique values and targets within `[-9999, 9999]` across `SIZES = [250, 1000, 4000, 10000]`:
```bash
leetbench compare \
  examples/01_linear_vs_binary_search/binary_search.py \
  examples/01_linear_vs_binary_search/linear_search.py \
  --config examples/01_linear_vs_binary_search/config.py
```

### Example 2: Quadratic vs. Linear Two Sum (`O(N^2)` vs. `O(N)`)
Values and target (`400_000_001 + 400_000_003 = 800_000_004`) strictly within `[-10^9, 10^9]` across `SIZES = [250, 500, 1000, 2000, 4000]`:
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
Demonstrates `validate` and `compare_outputs` when two correct algorithms return different valid topological orderings (`SIZES = [100, 300, 900, 2000]` within `numCourses <= 2000` and `edges <= 5000`):

```bash
leetbench compare \
  examples/04_multiple_valid_outputs/solution_a.py \
  examples/04_multiple_valid_outputs/solution_b.py \
  --config examples/04_multiple_valid_outputs/config.py \
  --json
```
