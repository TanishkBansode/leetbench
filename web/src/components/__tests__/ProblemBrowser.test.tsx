import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { ProblemIndexEntry } from "../../types/bench";
import { ProblemBrowser } from "../ProblemBrowser";

const makeTier2Entry = (i: number): ProblemIndexEntry => ({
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
  it("supports Tier-2 search, difficulty/tag filtering, pagination (50/page), and Customize in config.py", () => {
    const tier2Items = Array.from({ length: 120 }, (_, i) => makeTier2Entry(i + 1));
    const onTabChange = vi.fn();
    const onSelectTier2 = vi.fn();
    const onCustomize = vi.fn();

    render(
      <ProblemBrowser
        activeTab="tier2"
        onTabChange={onTabChange}
        manifest={null}
        tier1Problems={[]}
        tier2Problems={tier2Items}
        tier2Loading={false}
        tier2Error={null}
        templates={[]}
        examples={[]}
        selectedKey="tier1:two-sum"
        loadingProblemKey={null}
        canCustomizeInConfig={true}
        onSelectTier1={vi.fn()}
        onSelectTier2={onSelectTier2}
        onSelectTemplate={vi.fn()}
        onSelectExample={vi.fn()}
        onSelectBlankCustom={vi.fn()}
        onCustomizeInConfig={onCustomize}
      />,
    );

    expect(screen.getByText("Page 1 of 3 · 120 matches")).toBeInTheDocument();

    fireEvent.change(screen.getByTestId("tier2-difficulty"), {
      target: { value: "Hard" },
    });
    expect(screen.getByText(/40 matches/)).toBeInTheDocument();

    fireEvent.change(screen.getByTestId("tier2-difficulty"), {
      target: { value: "ALL" },
    });
    fireEvent.change(screen.getByTestId("tier2-tag"), {
      target: { value: "dp" },
    });
    expect(screen.getByText(/60 matches/)).toBeInTheDocument();

    fireEvent.change(screen.getByTestId("tier2-search"), {
      target: { value: "problem-42" },
    });
    expect(screen.getByTestId("problem-item-problem-42")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("problem-item-problem-42"));
    expect(onSelectTier2).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByTestId("customize-config-btn"));
    expect(onCustomize).toHaveBeenCalledTimes(1);
  });
});
