import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import { dataClient } from "../data/dataClient";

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

describe("App integration", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    dataClient.clearChunkCache();
  });

  it("loads initial catalog without tier2, lazily loads tier2 when tab clicked, and supports Customize in config.py", async () => {
    const fetchInitialSpy = vi
      .spyOn(dataClient, "fetchInitialCatalog")
      .mockResolvedValue({
        manifest: {
          schema_version: "1.0",
          generated_at: "2026-12-29T00:00:00Z",
          counts: {
            total: 2869,
            tier1: 1,
            tier2: 2843,
            tier2_with_cases: 2641,
            tier3_templates: 1,
            examples: 1,
          },
          tier2_splits: { train: 2641, test: 228 },
        },
        tier1Problems: [
          {
            id: 1,
            slug: "two-sum",
            title: "Two Sum",
            difficulty: "Easy",
            kind: "hash-table",
            tags: ["array", "hash-table"],
            lists: ["blind-75"],
            method: "twoSum",
            param_names: ["nums", "target"],
            param_types: ["List[int]", "int"],
            return_type: "List[int]",
            prelude: [],
            tier: "curated",
            split: null,
            case_count: null,
            has_cases: true,
            supported: true,
            chunk: "tier1/problems/two-sum.json",
          },
        ],
        templates: [
          {
            name: "array",
            description: "Single integer array",
            method: "solve",
            param_names: ["nums"],
            param_types: ["List[int]"],
            return_type: "int",
            prelude: [],
            default_sizes: [25, 65],
            strata: ["random"],
            input_type: "integer_list",
            starter_code: "class Solution:\n    def solve(self, nums):\n        pass\n",
            standalone_config_py: "SIZES = [25, 65]\n",
          },
        ],
        examples: [
          {
            id: "02_quadratic_vs_linear",
            title: "Quadratic vs Linear Two Sum",
            description: "O(N^2) vs O(N)",
            method: "twoSum",
            solution_a_name: "a.py",
            solution_a_code: "class Solution:\n    def twoSum(self, nums, target): pass\n",
            solution_b_name: "b.py",
            solution_b_code: "class Solution:\n    def twoSum(self, nums, target): pass\n",
            config_code: "SIZES = [25, 65]\n",
          },
        ],
      });

    vi.spyOn(dataClient, "fetchProblemChunk").mockResolvedValue({
      schema_version: "1.0",
      tier: "curated",
      id: 1,
      slug: "two-sum",
      title: "Two Sum",
      difficulty: "Easy",
      kind: "hash-table",
      tags: ["array"],
      lists: ["blind-75"],
      method: "twoSum",
      param_names: ["nums", "target"],
      param_types: ["List[int]", "int"],
      return_type: "List[int]",
      prelude: [],
      input_type: "integer_list_and_target",
      n_meaning: "length of nums",
      official_constraints: { min_n: 2, max_n: 10000 },
      min_n: 2,
      official_max_n: 10000,
      default_sizes: [250, 500],
      strata: ["random"],
      recursive_prone: false,
      has_validate: true,
      has_compare_outputs: false,
      starter_code: "class Solution:\n    def twoSum(self, nums, target):\n        pass\n",
      standalone_config_py: "SIZES = [250, 500]\nSTRATA = ['random']\n",
    });

    const fetchTier2Spy = vi
      .spyOn(dataClient, "fetchTier2Index")
      .mockResolvedValue([
        {
          id: 42,
          slug: "trapping-rain-water",
          title: "Trapping Rain Water",
          difficulty: "Hard",
          kind: null,
          tags: ["array"],
          lists: [],
          method: "trap",
          param_names: ["height"],
          param_types: ["List[int]"],
          return_type: "int",
          prelude: [],
          tier: "dataset",
          split: "train",
          case_count: 322,
          has_cases: true,
          supported: true,
          chunk: "tier2/problems/00/trapping-rain-water.json",
        },
      ]);

    render(<App />);

    await waitFor(() => {
      expect(screen.getByTestId("selected-problem-title")).toHaveTextContent("#1 Two Sum");
    });

    expect(fetchInitialSpy).toHaveBeenCalledTimes(1);
    expect(fetchTier2Spy).not.toHaveBeenCalled();

    // Open dropdown -> still does NOT fetch full problem list
    fireEvent.click(screen.getByTestId("problem-picker-trigger"));
    expect(fetchTier2Spy).not.toHaveBeenCalled();

    // Click "Show all 2,869 problems" -> triggers lazy index fetch
    fireEvent.click(screen.getByTestId("load-all-problems-btn"));
    await waitFor(() => {
      expect(fetchTier2Spy).toHaveBeenCalledTimes(1);
      expect(screen.getByTestId("problem-item-trapping-rain-water")).toBeInTheDocument();
    });

    // Switch to compare mode -> Solution B editor appears
    fireEvent.click(screen.getByTestId("mode-compare"));
    expect(screen.getByTestId("editor-solution-b")).toBeInTheDocument();

    // Customize inputs -> config editor appears
    fireEvent.click(screen.getByTestId("customize-config-btn"));
    expect(screen.getByTestId("editor-config-py")).toBeInTheDocument();
  });
});
