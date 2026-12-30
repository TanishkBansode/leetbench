import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type {
  BrowserRuntimeTelemetry,
  CompareBenchmarkReport,
  RunBenchmarkReport,
} from "../../types/bench";
import { ResultsPanel } from "../ResultsPanel";

const runtimeTelemetry: BrowserRuntimeTelemetry = {
  tickNs: 100_000,
  targetBatchNs: 5_000_000,
  crossOriginIsolated: false,
  wasmHeapBytes: 42_500_000,
};

const runFixture: RunBenchmarkReport = {
  schema_version: "1.0",
  report_type: "run",
  solution: {
    file_path: "solution.py",
    class_name: "Solution",
    method_name: "twoSum",
    param_names: ["nums", "target"],
    min_args: 2,
    max_args: 2,
    has_varargs: false,
    annotations: { return: "List[int]" },
  },
  config: {
    file_path: "<preset:two-sum>",
    sizes: [250, 500, 1000, 2000],
    strata: ["random"],
    samples: 15,
    warmup: 3,
    seed: 42,
    timeout_s: 10,
    has_validate: true,
    has_compare_outputs: false,
    input_type: "integer_list_and_target",
    sizes_explicit: true,
    config_ref: null,
    problem_id: 1,
    problem_slug: "two-sum",
    official_constraints: { min_n: 2, max_n: 10000 },
    tier: "curated",
    source: null,
  },
  validation_passed: true,
  cases_validated: 12,
  measurements: [
    {
      size: 250,
      stratum: "random",
      timing: {
        samples: 15,
        median_ns: 24_000,
        iqr_ns: 1_200,
        q25_ns: 23_400,
        q75_ns: 24_600,
        min_ns: 22_000,
        max_ns: 27_000,
        p95_ns: 26_100,
        raw_ns: [24_000],
        inner_reps: 200,
      },
      memory: {
        measured: true,
        current_bytes: 128,
        peak_bytes: 14_400,
        note: "Measured via Python tracemalloc (traced Python heap allocations only).",
      },
      opcodes: {
        measured: true,
        opcodes: 2_310,
        run1_opcodes: 2_310,
        run2_opcodes: 2_310,
        agreed: true,
        note: "Python opcode counts measure bytecode instructions executed inside solution-file frames only.",
      },
    },
    {
      size: 2000,
      stratum: "random",
      timing: {
        samples: 15,
        median_ns: 192_000,
        iqr_ns: 8_000,
        q25_ns: 188_000,
        q75_ns: 196_000,
        min_ns: 180_000,
        max_ns: 208_000,
        p95_ns: 204_000,
        raw_ns: [192_000],
        inner_reps: 30,
      },
      memory: {
        measured: true,
        current_bytes: 256,
        peak_bytes: 112_000,
        note: "Measured via Python tracemalloc (traced Python heap allocations only).",
      },
      opcodes: {
        measured: true,
        opcodes: 18_400,
        run1_opcodes: 18_400,
        run2_opcodes: 18_400,
        agreed: true,
        note: "Python opcode counts measure bytecode instructions executed inside solution-file frames only.",
      },
    },
  ],
  scaling: [
    {
      stratum: "random",
      classification: "O(N)",
      is_inconclusive: false,
      reason: "",
      sizes_used: [250, 2000],
      medians_ns: [24_000, 192_000],
      best_fit: {
        complexity: "O(N)",
        r2: 0.9985,
        nrmse: 0.012,
        bic: 10.2,
        a_coeff: 96,
        b_coeff: 0,
        valid: true,
      },
      runner_up: null,
      candidates: [],
      disclaimer: "Empirical scaling reflects observed runtimes; it is not a formal mathematical proof.",
      bootstrap_support: 0.98,
      bootstrap_distribution: { "O(N)": 0.98 },
    },
  ],
  diagnostics: [
    {
      code: "LB001",
      severity: "warning",
      line: 4,
      col: 8,
      symbol: "x in seen_list",
      message: "Linear membership check on list inside loop",
      explanation: "Use a set/dict for O(1) average lookup.",
    },
  ],
  diagnostics_note: "Static diagnostics detect common Python performance pitfalls heuristically.",
  profile: {
    enabled: true,
    size: 2000,
    stratum: "random",
    total_time_s: 0.00021,
    hotspots: [
      {
        function: "twoSum",
        filename: "solution.py",
        line: 3,
        ncalls: "1",
        tottime_s: 0.00019,
        cumtime_s: 0.00021,
      },
    ],
    error: null,
  },
  conclusions: ["Empirical scaling (random): O(N)."],
  opcode_scaling: [],
  opcode_note: "Opcode counts exclude C built-ins.",
};

const compareFixture: CompareBenchmarkReport = {
  schema_version: "1.0",
  report_type: "compare",
  solution_a: runFixture.solution,
  solution_b: { ...runFixture.solution, file_path: "solution_b.py" },
  config: runFixture.config,
  differential: {
    passed: true,
    cases_checked: 12,
    used_custom_comparator: false,
    used_validator: true,
    mismatch: null,
  },
  comparisons: [
    {
      size: 250,
      stratum: "random",
      stats_a: runFixture.measurements[0].timing,
      stats_b: {
        ...runFixture.measurements[0].timing,
        median_ns: 240_000,
      },
      memory_a: runFixture.measurements[0].memory,
      memory_b: runFixture.measurements[0].memory,
      speedup_a_over_b: 10.0,
      faster: "A",
      statistically_meaningful: true,
      note: "A is 10x faster",
      ratio_a_over_b: 0.1,
      ci_low_a_over_b: 0.09,
      ci_high_a_over_b: 0.11,
      noise_floor: 0.064,
      opcodes_a: runFixture.measurements[0].opcodes,
      opcodes_b: runFixture.measurements[0].opcodes,
    },
  ],
  scaling_a: runFixture.scaling,
  scaling_b: [
    {
      ...runFixture.scaling[0],
      classification: "O(N^2)",
    },
  ],
  diagnostics_a: [],
  diagnostics_b: runFixture.diagnostics,
  diagnostics_note: runFixture.diagnostics_note,
  profile_a: runFixture.profile,
  profile_b: runFixture.profile,
  overall_winner: "A",
  overall_speedup: 10.0,
  conclusions: ["Solution A outperformed Solution B (10.00x faster)."],
  aa_noise_floor: 0.064,
  opcode_scaling_a: [],
  opcode_scaling_b: [],
  opcode_note: runFixture.opcode_note,
};

describe("ResultsPanel rendering", () => {
  it("renders single-solution 5-section report, SVG scaling chart, diagnostics, and text report toggle", () => {
    render(
      <ResultsPanel
        report={runFixture}
        textReport={"1. Overview\n  Validation: PASSED\n"}
        browserRuntime={runtimeTelemetry}
      />,
    );

    expect(screen.getByTestId("correctness-badge")).toHaveTextContent("PASS (12 cases)");
    expect(screen.getByTestId("primary-scaling-verdict")).toHaveTextContent("O(N)");
    expect(screen.getByTestId("browser-runtime-badge")).toHaveTextContent("tick=100.00 µs");
    expect(screen.getByTestId("scaling-chart")).toBeInTheDocument();
    expect(screen.getByTestId("measurements-table")).toBeInTheDocument();
    expect(screen.getByText(/LB001/)).toBeInTheDocument();
    expect(screen.getByText(/tracemalloc/i)).toBeInTheDocument();
    expect(screen.getByText(/Opcode counts exclude C built-ins/i)).toBeInTheDocument();

    fireEvent.click(screen.getByTestId("toggle-text-report-btn"));
    expect(screen.getByTestId("text-report-view")).toHaveTextContent("Validation: PASSED");
  });

  it("renders compare report with A/A noise floor and forest CI chart", () => {
    render(
      <ResultsPanel
        report={compareFixture}
        textReport={"1. Overview\n"}
        browserRuntime={runtimeTelemetry}
      />,
    );

    expect(screen.getByTestId("overall-winner-badge")).toHaveTextContent("Winner: A (10.00x faster)");
    expect(screen.getByTestId("aa-noise-floor")).toHaveTextContent("6.4%");
    expect(screen.getByTestId("comparison-forest-chart")).toBeInTheDocument();
  });
});
