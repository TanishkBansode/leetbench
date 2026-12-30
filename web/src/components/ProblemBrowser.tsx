import React, { useMemo, useState } from "react";
import type {
  DataManifest,
  ExampleEntry,
  ProblemIndexEntry,
  TemplateEntry,
} from "../types/bench";

export type BrowserTab = "tier1" | "tier2" | "tier3" | "custom";

export const TIER2_PAGE_SIZE = 50;

interface ProblemBrowserProps {
  activeTab: BrowserTab;
  onTabChange: (tab: BrowserTab) => void;
  manifest: DataManifest | null;
  tier1Problems: ProblemIndexEntry[];
  tier2Problems: ProblemIndexEntry[] | null;
  tier2Loading: boolean;
  tier2Error: string | null;
  templates: TemplateEntry[];
  examples: ExampleEntry[];
  selectedKey: string;
  loadingProblemKey: string | null;
  canCustomizeInConfig: boolean;
  onSelectTier1: (entry: ProblemIndexEntry) => void;
  onSelectTier2: (entry: ProblemIndexEntry) => void;
  onSelectTemplate: (tpl: TemplateEntry) => void;
  onSelectExample: (ex: ExampleEntry) => void;
  onSelectBlankCustom: () => void;
  onCustomizeInConfig: () => void;
}

export const ProblemBrowser: React.FC<ProblemBrowserProps> = ({
  activeTab,
  onTabChange,
  manifest,
  tier1Problems,
  tier2Problems,
  tier2Loading,
  tier2Error,
  templates,
  examples,
  selectedKey,
  loadingProblemKey,
  canCustomizeInConfig,
  onSelectTier1,
  onSelectTier2,
  onSelectTemplate,
  onSelectExample,
  onSelectBlankCustom,
  onCustomizeInConfig,
}) => {
  const [tier1Query, setTier1Query] = useState("");
  const [tier2Query, setTier2Query] = useState("");
  const [tier2Difficulty, setTier2Difficulty] = useState("ALL");
  const [tier2Tag, setTier2Tag] = useState("ALL");
  const [tier2Page, setTier2Page] = useState(1);

  const tier1Count = manifest?.counts.tier1 ?? (tier1Problems.length || 26);
  const tier2Count = manifest?.counts.tier2 ?? (tier2Problems?.length || 2843);
  const tier3Count = manifest?.counts.tier3_templates ?? (templates.length || 17);

  const filteredTier1 = useMemo(() => {
    const q = tier1Query.trim().toLowerCase();
    if (!q) return tier1Problems;
    return tier1Problems.filter(
      (p) =>
        String(p.id).includes(q) ||
        p.slug.toLowerCase().includes(q) ||
        p.title.toLowerCase().includes(q) ||
        p.tags.some((t) => t.toLowerCase().includes(q)),
    );
  }, [tier1Problems, tier1Query]);

  const tier2Tags = useMemo(() => {
    if (!tier2Problems) return [];
    const set = new Set<string>();
    for (const p of tier2Problems) {
      for (const t of p.tags) set.add(t);
    }
    return Array.from(set).sort();
  }, [tier2Problems]);

  const filteredTier2 = useMemo(() => {
    if (!tier2Problems) return [];
    const q = tier2Query.trim().toLowerCase();
    return tier2Problems.filter((p) => {
      if (tier2Difficulty !== "ALL" && p.difficulty !== tier2Difficulty) {
        return false;
      }
      if (tier2Tag !== "ALL" && !p.tags.includes(tier2Tag)) {
        return false;
      }
      if (!q) return true;
      return (
        String(p.id) === q ||
        String(p.id).includes(q) ||
        p.slug.toLowerCase().includes(q) ||
        p.title.toLowerCase().includes(q)
      );
    });
  }, [tier2Problems, tier2Query, tier2Difficulty, tier2Tag]);

  const totalTier2Pages = Math.max(
    1,
    Math.ceil(filteredTier2.length / TIER2_PAGE_SIZE),
  );
  const safeTier2Page = Math.min(tier2Page, totalTier2Pages);
  const pagedTier2 = useMemo(() => {
    const start = (safeTier2Page - 1) * TIER2_PAGE_SIZE;
    return filteredTier2.slice(start, start + TIER2_PAGE_SIZE);
  }, [filteredTier2, safeTier2Page]);

  const handleTabKeyDown = (
    e: React.KeyboardEvent<HTMLButtonElement>,
    idx: number,
  ) => {
    const order: BrowserTab[] = ["tier1", "tier2", "tier3", "custom"];
    if (e.key === "ArrowRight") {
      e.preventDefault();
      onTabChange(order[(idx + 1) % order.length]);
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      onTabChange(order[(idx - 1 + order.length) % order.length]);
    }
  };

  return (
    <section className="panel browser-panel" aria-label="Problem browser">
      <div className="panel-header-row">
        <div
          role="tablist"
          aria-label="Problem tiers"
          className="tier-tablist"
        >
          <button
            type="button"
            role="tab"
            id="tab-tier1"
            data-testid="tab-tier1"
            aria-selected={activeTab === "tier1"}
            className="tier-tab"
            onClick={() => onTabChange("tier1")}
            onKeyDown={(e) => handleTabKeyDown(e, 0)}
          >
            {`Tier 1 (Curated · ${tier1Count})`}
          </button>
          <button
            type="button"
            role="tab"
            id="tab-tier2"
            data-testid="tab-tier2"
            aria-selected={activeTab === "tier2"}
            className="tier-tab"
            onClick={() => onTabChange("tier2")}
            onKeyDown={(e) => handleTabKeyDown(e, 1)}
          >
            {`Tier 2 (Dataset · ${tier2Count.toLocaleString()})`}
          </button>
          <button
            type="button"
            role="tab"
            id="tab-tier3"
            data-testid="tab-tier3"
            aria-selected={activeTab === "tier3"}
            className="tier-tab"
            onClick={() => onTabChange("tier3")}
            onKeyDown={(e) => handleTabKeyDown(e, 2)}
          >
            {`Tier 3 (Templates · ${tier3Count})`}
          </button>
          <button
            type="button"
            role="tab"
            id="tab-custom"
            data-testid="tab-custom"
            aria-selected={activeTab === "custom"}
            className="tier-tab"
            onClick={() => onTabChange("custom")}
            onKeyDown={(e) => handleTabKeyDown(e, 3)}
          >
            Custom / Examples
          </button>
        </div>

        {canCustomizeInConfig && (
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            data-testid="customize-config-btn"
            onClick={onCustomizeInConfig}
          >
            Customize in config.py
          </button>
        )}
      </div>

      {/* Tier 1 Panel */}
      {activeTab === "tier1" && (
        <div
          role="tabpanel"
          aria-labelledby="tab-tier1"
          className="browser-tabpanel"
        >
          <div className="filter-bar">
            <input
              type="search"
              value={tier1Query}
              onChange={(e) => setTier1Query(e.target.value)}
              placeholder="Filter curated problems by ID, slug, title, or tag..."
              aria-label="Filter Tier 1 problems"
              data-testid="tier1-search"
              className="text-input search-input"
            />
            <span className="filter-count">
              {filteredTier1.length} of {tier1Problems.length}
            </span>
          </div>
          <div className="problem-list" role="listbox" aria-label="Tier 1 problems">
            {filteredTier1.map((p) => {
              const key = `tier1:${p.slug}`;
              const active = selectedKey === key;
              const loading = loadingProblemKey === key;
              return (
                <button
                  key={p.slug}
                  type="button"
                  role="option"
                  aria-selected={active}
                  data-testid={`problem-item-${p.slug}`}
                  className={`problem-row ${active ? "is-selected" : ""}`}
                  onClick={() => onSelectTier1(p)}
                >
                  <div className="problem-row-main">
                    <span className="problem-id">#{p.id}</span>
                    <span className="problem-title">{p.title}</span>
                    <span className="problem-slug">{p.slug}</span>
                  </div>
                  <div className="problem-row-meta">
                    <span className={`diff-badge diff-${p.difficulty.toLowerCase()}`}>
                      {p.difficulty}
                    </span>
                    <span className="meta-chip">{p.method}()</span>
                    {loading && <span className="meta-chip">Loading...</span>}
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* Tier 2 Panel (Lazy loaded) */}
      {activeTab === "tier2" && (
        <div
          role="tabpanel"
          aria-labelledby="tab-tier2"
          className="browser-tabpanel"
        >
          {tier2Loading && (
            <div className="status-box" data-testid="tier2-loading">
              Loading Tier-2 dataset index (2,843 problems)...
            </div>
          )}
          {tier2Error && (
            <div className="inline-error" role="alert">
              {tier2Error}
            </div>
          )}
          {tier2Problems && (
            <>
              <div className="filter-bar">
                <input
                  type="search"
                  value={tier2Query}
                  onChange={(e) => {
                    setTier2Query(e.target.value);
                    setTier2Page(1);
                  }}
                  placeholder="Search Tier 2 by ID, slug, or title..."
                  aria-label="Search Tier 2 problems"
                  data-testid="tier2-search"
                  className="text-input search-input"
                />
                <select
                  aria-label="Filter by difficulty"
                  data-testid="tier2-difficulty"
                  value={tier2Difficulty}
                  onChange={(e) => {
                    setTier2Difficulty(e.target.value);
                    setTier2Page(1);
                  }}
                  className="compact-select"
                >
                  <option value="ALL">All difficulties</option>
                  <option value="Easy">Easy</option>
                  <option value="Medium">Medium</option>
                  <option value="Hard">Hard</option>
                </select>
                <select
                  aria-label="Filter by tag"
                  data-testid="tier2-tag"
                  value={tier2Tag}
                  onChange={(e) => {
                    setTier2Tag(e.target.value);
                    setTier2Page(1);
                  }}
                  className="compact-select"
                >
                  <option value="ALL">All tags</option>
                  {tier2Tags.map((tag) => (
                    <option key={tag} value={tag}>
                      {tag}
                    </option>
                  ))}
                </select>
              </div>

              <div className="problem-list" role="listbox" aria-label="Tier 2 problems">
                {pagedTier2.map((p) => {
                  const key = `tier2:${p.slug}`;
                  const active = selectedKey === key;
                  const loading = loadingProblemKey === key;
                  return (
                    <button
                      key={p.slug}
                      type="button"
                      role="option"
                      aria-selected={active}
                      data-testid={`problem-item-${p.slug}`}
                      className={`problem-row ${active ? "is-selected" : ""} ${
                        !p.supported ? "is-unsupported" : ""
                      }`}
                      onClick={() => onSelectTier2(p)}
                    >
                      <div className="problem-row-main">
                        <span className="problem-id">#{p.id}</span>
                        <span className="problem-title">{p.title}</span>
                        <span className="problem-slug">{p.slug}</span>
                      </div>
                      <div className="problem-row-meta">
                        <span className={`diff-badge diff-${p.difficulty.toLowerCase()}`}>
                          {p.difficulty}
                        </span>
                        {p.has_cases && p.case_count ? (
                          <span className="meta-chip">{p.case_count} cases</span>
                        ) : (
                          <span className="meta-chip">Schema only</span>
                        )}
                        {!p.supported && (
                          <span className="meta-chip chip-warn">Unsupported</span>
                        )}
                        {loading && <span className="meta-chip">Loading...</span>}
                      </div>
                    </button>
                  );
                })}
                {pagedTier2.length === 0 && (
                  <div className="empty-state-row">
                    No Tier-2 problems match the current search and filters.
                  </div>
                )}
              </div>

              <div className="pagination-bar">
                <span className="pagination-summary">
                  {`Page ${safeTier2Page} of ${totalTier2Pages} · ${filteredTier2.length.toLocaleString()} matches`}
                </span>
                <div className="pagination-actions">
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    disabled={safeTier2Page <= 1}
                    onClick={() => setTier2Page((p) => Math.max(1, p - 1))}
                  >
                    Previous
                  </button>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    disabled={safeTier2Page >= totalTier2Pages}
                    onClick={() =>
                      setTier2Page((p) => Math.min(totalTier2Pages, p + 1))
                    }
                  >
                    Next
                  </button>
                </div>
              </div>
            </>
          )}
        </div>
      )}

      {/* Tier 3 Templates Panel */}
      {activeTab === "tier3" && (
        <div
          role="tabpanel"
          aria-labelledby="tab-tier3"
          className="browser-tabpanel"
        >
          <div className="problem-list" role="listbox" aria-label="Tier 3 templates">
            {templates.map((tpl) => {
              const key = `template:${tpl.name}`;
              const active = selectedKey === key;
              return (
                <button
                  key={tpl.name}
                  type="button"
                  role="option"
                  aria-selected={active}
                  data-testid={`template-item-${tpl.name}`}
                  className={`problem-row ${active ? "is-selected" : ""}`}
                  onClick={() => onSelectTemplate(tpl)}
                >
                  <div className="problem-row-main">
                    <span className="problem-id">{tpl.name}</span>
                    <span className="problem-title">{tpl.description}</span>
                  </div>
                  <div className="problem-row-meta">
                    <span className="meta-chip">{tpl.method}()</span>
                    <span className="meta-chip">
                      {tpl.param_types.join(", ") || "custom"}
                    </span>
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* Custom / Examples Panel */}
      {activeTab === "custom" && (
        <div
          role="tabpanel"
          aria-labelledby="tab-custom"
          className="browser-tabpanel"
        >
          <div className="custom-actions-bar">
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              data-testid="blank-custom-btn"
              onClick={onSelectBlankCustom}
            >
              New Blank Custom Problem
            </button>
            <span className="custom-hint">
              Or pick a built-in example below to inspect Solution A, Solution B, and config.py:
            </span>
          </div>
          <div className="problem-list" role="listbox" aria-label="Built-in examples">
            {examples.map((ex) => {
              const key = `example:${ex.id}`;
              const active = selectedKey === key;
              return (
                <button
                  key={ex.id}
                  type="button"
                  role="option"
                  aria-selected={active}
                  data-testid={`example-item-${ex.id}`}
                  className={`problem-row ${active ? "is-selected" : ""}`}
                  onClick={() => onSelectExample(ex)}
                >
                  <div className="problem-row-main">
                    <span className="problem-id">{ex.id}</span>
                    <span className="problem-title">{ex.title}</span>
                  </div>
                  <div className="problem-row-meta">
                    <span className="meta-chip">{ex.method}()</span>
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      )}
    </section>
  );
};
