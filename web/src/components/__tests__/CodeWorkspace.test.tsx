import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { BenchmarkWorkerError } from "../../worker/workerManager";
import { CodeWorkspace } from "../CodeWorkspace";

vi.mock("@uiw/react-codemirror", () => ({
  default: ({
    id,
    value,
    onChange,
  }: {
    id?: string;
    value: string;
    onChange: (val: string) => void;
  }) => (
    <textarea
      id={id}
      aria-label={id}
      value={value}
      onChange={(e) => onChange(e.target.value)}
    />
  ),
}));

const baseProps = {
  mode: "run" as const,
  isCustomSource: false,
  solutionACode: "class Solution:\n    def trap(self, height): return 0\n",
  onChangeSolutionA: vi.fn(),
  solutionBCode: "",
  onChangeSolutionB: vi.fn(),
  configCode: "",
  onChangeConfigCode: vi.fn(),
  sizesText: "",
  onChangeSizesText: vi.fn(),
  selectedStrata: [],
  onChangeStrata: vi.fn(),
  options: {
    samples: 15,
    warmup: 3,
    seed: 42,
    timeoutS: 10,
    profile: true,
    unordered: false,
  },
  onChangeOptions: vi.fn(),
  isRunning: false,
  workerStatus: {
    state: "idle" as const,
    pyodideVersion: null,
    completedRunsSinceBoot: 0,
    lastWasmHeapBytes: 0,
    recycleCount: 0,
  },
  progress: null,
  onRun: vi.fn(),
  onCancel: vi.fn(),
};

describe("CodeWorkspace mismatch display", () => {
  it("renders Expected and Actual for single-solution dataset mismatches without blank Output A/B lines", () => {
    const err = new BenchmarkWorkerError(
      "DifferentialMismatchError",
      "Validation failed on static dataset case 0",
      {
        mismatch: {
          size: 0,
          stratum: "dataset",
          case_index: 0,
          reason: "Return value did not match expected static dataset output",
          inputs_repr: "([0, 1, 0, 2],)",
          expected_repr: "1",
          actual_repr: "0",
          output_a_repr: "",
          output_b_repr: "",
        },
      },
    );

    render(<CodeWorkspace {...baseProps} error={err} />);

    const details = screen.getByTestId("mismatch-details");
    expect(details).toHaveTextContent("Inputs: ([0, 1, 0, 2],)");
    expect(details).toHaveTextContent("Expected: 1");
    expect(details).toHaveTextContent("Actual: 0");
    expect(details).not.toHaveTextContent("Output A:");
    expect(details).not.toHaveTextContent("Output B:");
  });

  it("renders Output A and Output B for compare differential mismatches", () => {
    const err = new BenchmarkWorkerError(
      "DifferentialMismatchError",
      "Solutions disagreed",
      {
        mismatch: {
          size: 25,
          stratum: "random",
          case_index: 2,
          reason: "Outputs differ",
          inputs_repr: "([1, 2, 3], 5)",
          output_a_repr: "[1, 2]",
          output_b_repr: "[0, 2]",
        },
      },
    );

    render(<CodeWorkspace {...baseProps} mode="compare" error={err} />);

    const details = screen.getByTestId("mismatch-details");
    expect(details).toHaveTextContent("Inputs: ([1, 2, 3], 5)");
    expect(details).toHaveTextContent("Output A: [1, 2]");
    expect(details).toHaveTextContent("Output B: [0, 2]");
    expect(details).not.toHaveTextContent("Expected:");
    expect(details).not.toHaveTextContent("Actual:");
  });
});
