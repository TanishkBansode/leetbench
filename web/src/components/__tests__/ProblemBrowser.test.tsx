import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { ProblemIndexEntry } from "../../types/bench";
import { ProblemBrowser } from "../ProblemBrowser";

const makeEntry = (i: number): ProblemIndexEntry => ({
  id: i,
  slug: `problem-${i}`,
  title: `Problem ${i}`,
  difficulty: i % 3 === 0 ? "Hard" : i % 2 === 0 ? "Medium" : "Easy",
  kind: null,
  tags: i % 2 === 0 ? ["array", "dp"] : ["hash-table"],
  lists: [],
  method: "solve",
  param_names: ["nums"],
  param_types: ["List[int]"],
  return_type: "int",
  prelude: [],
  tier: "dataset",
  split: "train",
  case_count: 10,
  has_cases: true,
  supported: true,
  chunk: `tier2/problems/00/problem-${i}.json`,
});

describe("ProblemBrowser", () => {
  it("renders a unified dropdown with no tier jargon, supports search/filter/pagination (50/page), and Customize inputs", () => {
    const items = Array.from({ length: 120 }, (_, i) => makeEntry(i + 1));
    const onSelectProblem = vi.fn();
    const onCustomize = vi.fn();
    const onRequestAll = vi.fn();

    render(
      <ProblemBrowser
        manifest={null}
        curatedProblems={[]}
        allProblems={items}
        allProblemsLoading={false}
        allProblemsError={null}
        templates={[]}
        examples={[]}
        selectedKey="tier1:two-sum"
        selectedLabel="#1 Two Sum"
        selectedMeta={{
          signature: "Solution.twoSum(nums, target) -> List[int]",
          difficulty: "Easy",
        }}
        loadingProblemKey={null}
        canCustomizeInConfig={true}
        onRequestAllProblems={onRequestAll}
        onSelectProblem={onSelectProblem}
        onSelectTemplate={vi.fn()}
        onSelectExample={vi.fn()}
        onSelectBlankCustom={vi.fn()}
        onCustomizeInConfig={onCustomize}
      />,
    );

    // Dropdown starts closed; no tier jargon shown
    expect(screen.queryByTestId("problem-picker-menu")).not.toBeInTheDocument();
    expect(screen.queryByText(/tier\s*[123]/i)).not.toBeInTheDocument();

    // Open dropdown
    fireEvent.click(screen.getByTestId("problem-picker-trigger"));
    expect(screen.getByTestId("problem-picker-menu")).toBeInTheDocument();
    expect(screen.getByText("Page 1 of 3 · 120 matches")).toBeInTheDocument();

    // Filter by difficulty (40 <= 50, single page)
    fireEvent.change(screen.getByTestId("problem-difficulty"), {
      target: { value: "Hard" },
    });
    expect(screen.getByText("40 problems")).toBeInTheDocument();

    // Filter by tag
    fireEvent.change(screen.getByTestId("problem-difficulty"), {
      target: { value: "ALL" },
    });
    fireEvent.change(screen.getByTestId("problem-tag"), {
      target: { value: "dp" },
    });
    expect(screen.getByText(/60 matches/)).toBeInTheDocument();

    // Search and select closes dropdown
    fireEvent.change(screen.getByTestId("problem-search"), {
      target: { value: "problem-42" },
    });
    expect(screen.getByTestId("problem-item-problem-42")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("problem-item-problem-42"));
    expect(onSelectProblem).toHaveBeenCalledTimes(1);
    expect(screen.queryByTestId("problem-picker-menu")).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId("customize-config-btn"));
    expect(onCustomize).toHaveBeenCalledTimes(1);
  });

  it("lazily requests all problems only when user clicks Show all or starts searching", () => {
    const onRequestAll = vi.fn();

    render(
      <ProblemBrowser
        manifest={{
          schema_version: "1.0",
          generated_at: "2026-12-30T00:00:00Z",
          counts: {
            total: 2869,
            tier1: 1,
            tier2: 2843,
            tier2_with_cases: 2839,
            tier3_templates: 0,
            examples: 0,
          },
          tier2_splits: { train: 2615, test: 228 },
        }}
        curatedProblems={[{ ...makeEntry(1), tier: "curated", slug: "two-sum", title: "Two Sum" }]}
        allProblems={null}
        allProblemsLoading={false}
        allProblemsError={null}
        templates={[]}
        examples={[]}
        selectedKey="tier1:two-sum"
        selectedLabel="#1 Two Sum"
        selectedMeta={{ signature: "Solution.solve(nums) -> int" }}
        loadingProblemKey={null}
        canCustomizeInConfig={false}
        onRequestAllProblems={onRequestAll}
        onSelectProblem={vi.fn()}
        onSelectTemplate={vi.fn()}
        onSelectExample={vi.fn()}
        onSelectBlankCustom={vi.fn()}
        onCustomizeInConfig={vi.fn()}
      />,
    );

    // Opening dropdown alone does NOT fetch all problems
    fireEvent.click(screen.getByTestId("problem-picker-trigger"));
    expect(onRequestAll).not.toHaveBeenCalled();

    // Typing a query triggers lazy load
    fireEvent.change(screen.getByTestId("problem-search"), {
      target: { value: "trap" },
    });
    expect(onRequestAll).toHaveBeenCalledTimes(1);
  });
});
