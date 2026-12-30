import React, { useEffect, useMemo, useRef, useState } from "react";
import type {
  DataManifest,
  ExampleEntry,
  ProblemIndexEntry,
  TemplateEntry,
} from "../types/bench";

export const PROBLEM_PAGE_SIZE = 50;

type DropdownView = "problems" | "templates" | "examples";

interface ProblemMetaSummary {
  signature: string;
  difficulty?: string;
  description?: string;
  constraints?: string;
  unsupportedReason?: string | null;
  caseInfo?: string;
}

interface ProblemBrowserProps {
  manifest: DataManifest | null;
  curatedProblems: ProblemIndexEntry[];
  allProblems: ProblemIndexEntry[] | null;
  allProblemsLoading: boolean;
  allProblemsError: string | null;
  templates: TemplateEntry[];
  examples: ExampleEntry[];
  selectedKey: string;
  selectedLabel: string;
  selectedMeta: ProblemMetaSummary | null;
  loadingProblemKey: string | null;
  canCustomizeInConfig: boolean;
  onRequestAllProblems: () => void;
  onSelectProblem: (entry: ProblemIndexEntry) => void;
  onSelectTemplate: (tpl: TemplateEntry) => void;
  onSelectExample: (ex: ExampleEntry) => void;
  onSelectBlankCustom: () => void;
  onCustomizeInConfig: () => void;
}

export const ProblemBrowser: React.FC<ProblemBrowserProps> = ({
  manifest,
  curatedProblems,
  allProblems,
  allProblemsLoading,
  allProblemsError,
  templates,
  examples,
  selectedKey,
  selectedLabel,
  selectedMeta,
  loadingProblemKey,
  canCustomizeInConfig,
  onRequestAllProblems,
  onSelectProblem,
  onSelectTemplate,
  onSelectExample,
  onSelectBlankCustom,
  onCustomizeInConfig,
}) => {
  const [open, setOpen] = useState(false);
  const [view, setView] = useState<DropdownView>("problems");
  const [query, setQuery] = useState("");
  const [difficulty, setDifficulty] = useState("ALL");
  const [tag, setTag] = useState("ALL");
  const [page, setPage] = useState(1);

  const containerRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const searchInputRef = useRef<HTMLInputElement>(null);

  const totalCount =
    manifest?.counts.total ??
    (allProblems
      ? allProblems.length +
        curatedProblems.filter(
          (c) => !allProblems.some((a) => a.slug === c.slug),
        ).length
      : curatedProblems.length);

  // Merge curated + full problem index seamlessly, keeping curated priority per slug.
  const mergedProblems = useMemo(() => {
    const bySlug = new Map<string, ProblemIndexEntry>();
    for (const p of curatedProblems) {
      bySlug.set(p.slug, p);
    }
    if (allProblems) {
      for (const p of allProblems) {
        if (!bySlug.has(p.slug)) {
          bySlug.set(p.slug, p);
        }
      }
    }
    const list = Array.from(bySlug.values());
    list.sort((a, b) => a.id - b.id || a.slug.localeCompare(b.slug));
    return list;
  }, [curatedProblems, allProblems]);

  const availableTags = useMemo(() => {
    const set = new Set<string>();
    for (const p of mergedProblems) {
      for (const t of p.tags) set.add(t);
    }
    return Array.from(set).sort();
  }, [mergedProblems]);

  const filteredProblems = useMemo(() => {
    const q = query.trim().toLowerCase();
    return mergedProblems.filter((p) => {
      if (difficulty !== "ALL" && p.difficulty !== difficulty) {
        return false;
      }
      if (tag !== "ALL" && !p.tags.includes(tag)) {
        return false;
      }
      if (!q) return true;
      return (
        String(p.id) === q ||
        String(p.id).includes(q) ||
        p.slug.toLowerCase().includes(q) ||
        p.title.toLowerCase().includes(q) ||
        p.tags.some((t) => t.toLowerCase().includes(q))
      );
    });
  }, [mergedProblems, query, difficulty, tag]);

  const totalPages = Math.max(
    1,
    Math.ceil(filteredProblems.length / PROBLEM_PAGE_SIZE),
  );
  const safePage = Math.min(page, totalPages);
  const pagedProblems = useMemo(() => {
    const start = (safePage - 1) * PROBLEM_PAGE_SIZE;
    return filteredProblems.slice(start, start + PROBLEM_PAGE_SIZE);
  }, [filteredProblems, safePage]);

  // Close on outside click
  useEffect(() => {
    if (!open) return;
    const onPointerDown = (ev: MouseEvent) => {
      if (
        containerRef.current &&
        !containerRef.current.contains(ev.target as Node)
      ) {
        setOpen(false);
      }
    };
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") {
        setOpen(false);
        triggerRef.current?.focus();
      }
    };
    document.addEventListener("mousedown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [open]);

  // Focus search box when dropdown opens to problems view
  useEffect(() => {
    if (open && view === "problems") {
      searchInputRef.current?.focus();
    }
  }, [open, view]);

  const handleToggleOpen = () => {
    setOpen((prev) => {
      const next = !prev;
      if (next) {
        setView("problems");
      }
      return next;
    });
  };

  const handleSearchChange = (value: string) => {
    setQuery(value);
    setPage(1);
    if (value.trim().length > 0 && allProblems === null && !allProblemsLoading) {
      onRequestAllProblems();
    }
  };

  const handleDifficultyChange = (value: string) => {
    setDifficulty(value);
    setPage(1);
    if (value !== "ALL" && allProblems === null && !allProblemsLoading) {
      onRequestAllProblems();
    }
  };

  const handleTagChange = (value: string) => {
    setTag(value);
    setPage(1);
    if (value !== "ALL" && allProblems === null && !allProblemsLoading) {
      onRequestAllProblems();
    }
  };

  const handlePickProblem = (entry: ProblemIndexEntry) => {
    onSelectProblem(entry);
    setOpen(false);
    triggerRef.current?.focus();
  };

  const handlePickTemplate = (tpl: TemplateEntry) => {
    onSelectTemplate(tpl);
    setOpen(false);
    triggerRef.current?.focus();
  };

  const handlePickExample = (ex: ExampleEntry) => {
    onSelectExample(ex);
    setOpen(false);
    triggerRef.current?.focus();
  };

  const handlePickBlankCustom = () => {
    onSelectBlankCustom();
    setOpen(false);
  };

  const isLoadingSelected = loadingProblemKey !== null;

  return (
    <section
      className="problem-picker-bar"
      aria-label="Problem selector"
      ref={containerRef}
    >
      <div className="picker-row">
        <div className="picker-trigger-wrap">
          <label htmlFor="problem-picker-trigger" className="sr-only">
            Select problem
          </label>
          <button
            ref={triggerRef}
            id="problem-picker-trigger"
            type="button"
            data-testid="problem-picker-trigger"
            aria-haspopup="listbox"
            aria-expanded={open}
            aria-controls="problem-picker-menu"
            className={`picker-trigger ${open ? "is-open" : ""}`}
            onClick={handleToggleOpen}
          >
            <div className="picker-trigger-main">
              <strong
                className="context-title"
                data-testid="selected-problem-title"
              >
                {selectedLabel}
              </strong>
              {selectedMeta?.difficulty && (
                <span
                  className={`diff-badge diff-${selectedMeta.difficulty.toLowerCase()}`}
                >
                  {selectedMeta.difficulty}
                </span>
              )}
              <code className="context-signature">
                {selectedMeta?.signature ?? "Solution.solve(...)"}
              </code>
            </div>
            <span className="picker-chevron" aria-hidden="true">
              {isLoadingSelected ? "Loading…" : open ? "▴" : "▾"}
            </span>
          </button>

          {open && (
            <div
              id="problem-picker-menu"
              data-testid="problem-picker-menu"
              className="picker-dropdown"
              role="dialog"
              aria-label="Choose a problem"
            >
              {view === "problems" && (
                <>
                  <div className="picker-filter-bar">
                    <input
                      ref={searchInputRef}
                      type="search"
                      value={query}
                      onChange={(e) => handleSearchChange(e.target.value)}
                      placeholder="Search by #, name, or tag (e.g. 42, trapping rain water)..."
                      aria-label="Search problems"
                      data-testid="problem-search"
                      className="text-input search-input"
                    />
                    <select
                      aria-label="Filter by difficulty"
                      data-testid="problem-difficulty"
                      value={difficulty}
                      onChange={(e) => handleDifficultyChange(e.target.value)}
                      className="compact-select"
                    >
                      <option value="ALL">All levels</option>
                      <option value="Easy">Easy</option>
                      <option value="Medium">Medium</option>
                      <option value="Hard">Hard</option>
                    </select>
                    <select
                      aria-label="Filter by tag"
                      data-testid="problem-tag"
                      value={tag}
                      onChange={(e) => handleTagChange(e.target.value)}
                      className="compact-select"
                    >
                      <option value="ALL">All tags</option>
                      {availableTags.map((t) => (
                        <option key={t} value={t}>
                          {t}
                        </option>
                      ))}
                    </select>
                  </div>

                  {allProblemsLoading && (
                    <div
                      className="picker-status-strip"
                      data-testid="problems-loading"
                    >
                      {`Loading all ${totalCount.toLocaleString()} problems...`}
                    </div>
                  )}
                  {allProblemsError && (
                    <div className="inline-error" role="alert">
                      {allProblemsError}
                    </div>
                  )}

                  <div
                    className="problem-list picker-listbox"
                    role="listbox"
                    aria-label="Problems"
                  >
                    {pagedProblems.map((p) => {
                      const key = `problem:${p.slug}`;
                      const active =
                        selectedKey === key ||
                        selectedKey === `tier1:${p.slug}` ||
                        selectedKey === `tier2:${p.slug}`;
                      const loading =
                        loadingProblemKey === `tier1:${p.slug}` ||
                        loadingProblemKey === `tier2:${p.slug}`;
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
                          onClick={() => handlePickProblem(p)}
                        >
                          <div className="problem-row-main">
                            <span className="problem-id">#{p.id}</span>
                            <span className="problem-title">{p.title}</span>
                          </div>
                          <div className="problem-row-meta">
                            <span
                              className={`diff-badge diff-${p.difficulty.toLowerCase()}`}
                            >
                              {p.difficulty}
                            </span>
                            {p.has_cases && p.case_count ? (
                              <span className="meta-chip">
                                {p.case_count} tests
                              </span>
                            ) : (
                              <span className="meta-chip">{p.method}()</span>
                            )}
                            {!p.supported && (
                              <span className="meta-chip chip-warn">
                                Unsupported
                              </span>
                            )}
                            {loading && (
                              <span className="meta-chip">Loading…</span>
                            )}
                          </div>
                        </button>
                      );
                    })}
                    {pagedProblems.length === 0 && !allProblemsLoading && (
                      <div className="empty-state-row">
                        No problems match your search.
                      </div>
                    )}
                  </div>

                  <div className="picker-footer">
                    <div className="picker-footer-left">
                      {allProblems === null && !allProblemsLoading ? (
                        <button
                          type="button"
                          className="link-btn"
                          data-testid="load-all-problems-btn"
                          onClick={onRequestAllProblems}
                        >
                          {`Show all ${totalCount.toLocaleString()} problems`}
                        </button>
                      ) : (
                        <span className="pagination-summary">
                          {totalPages > 1
                            ? `Page ${safePage} of ${totalPages} · ${filteredProblems.length.toLocaleString()} matches`
                            : `${filteredProblems.length.toLocaleString()} problems`}
                        </span>
                      )}

                      {totalPages > 1 && (
                        <div className="pagination-actions">
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            disabled={safePage <= 1}
                            onClick={() => setPage((p) => Math.max(1, p - 1))}
                          >
                            Prev
                          </button>
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            disabled={safePage >= totalPages}
                            onClick={() =>
                              setPage((p) => Math.min(totalPages, p + 1))
                            }
                          >
                            Next
                          </button>
                        </div>
                      )}
                    </div>

                    <div className="picker-footer-right">
                      <button
                        type="button"
                        className="link-btn"
                        data-testid="open-templates-view-btn"
                        onClick={() => setView("templates")}
                      >
                        Input templates
                      </button>
                      <button
                        type="button"
                        className="link-btn"
                        data-testid="open-examples-view-btn"
                        onClick={() => setView("examples")}
                      >
                        Examples
                      </button>
                      <button
                        type="button"
                        className="link-btn"
                        data-testid="menu-custom-btn"
                        onClick={handlePickBlankCustom}
                      >
                        Custom problem
                      </button>
                    </div>
                  </div>
                </>
              )}

              {view === "templates" && (
                <>
                  <div className="picker-subview-header">
                    <button
                      type="button"
                      className="link-btn"
                      onClick={() => setView("problems")}
                    >
                      ← Back to problems
                    </button>
                    <span className="picker-subview-title">
                      Generic input templates (for unlisted problems)
                    </span>
                  </div>
                  <div
                    className="problem-list picker-listbox"
                    role="listbox"
                    aria-label="Generic input templates"
                  >
                    {templates.map((tpl) => {
                      const active = selectedKey === `template:${tpl.name}`;
                      return (
                        <button
                          key={tpl.name}
                          type="button"
                          role="option"
                          aria-selected={active}
                          data-testid={`template-item-${tpl.name}`}
                          className={`problem-row ${active ? "is-selected" : ""}`}
                          onClick={() => handlePickTemplate(tpl)}
                        >
                          <div className="problem-row-main">
                            <span className="problem-title">{tpl.name}</span>
                            <span className="problem-slug">
                              {tpl.description}
                            </span>
                          </div>
                          <div className="problem-row-meta">
                            <span className="meta-chip">{tpl.method}()</span>
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </>
              )}

              {view === "examples" && (
                <>
                  <div className="picker-subview-header">
                    <button
                      type="button"
                      className="link-btn"
                      onClick={() => setView("problems")}
                    >
                      ← Back to problems
                    </button>
                    <span className="picker-subview-title">
                      Ready-to-run comparison examples
                    </span>
                  </div>
                  <div
                    className="problem-list picker-listbox"
                    role="listbox"
                    aria-label="Built-in examples"
                  >
                    {examples.map((ex) => {
                      const active = selectedKey === `example:${ex.id}`;
                      return (
                        <button
                          key={ex.id}
                          type="button"
                          role="option"
                          aria-selected={active}
                          data-testid={`example-item-${ex.id}`}
                          className={`problem-row ${active ? "is-selected" : ""}`}
                          onClick={() => handlePickExample(ex)}
                        >
                          <div className="problem-row-main">
                            <span className="problem-title">{ex.title}</span>
                            <span className="problem-slug">
                              {ex.description}
                            </span>
                          </div>
                          <div className="problem-row-meta">
                            <span className="meta-chip">{ex.method}()</span>
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </>
              )}
            </div>
          )}
        </div>

        <div className="picker-side-actions">
          {canCustomizeInConfig && (
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              data-testid="customize-config-btn"
              onClick={onCustomizeInConfig}
            >
              Customize inputs
            </button>
          )}
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            data-testid="blank-custom-btn"
            onClick={handlePickBlankCustom}
          >
            Custom problem
          </button>
        </div>
      </div>

      {selectedMeta && (
        <div className="context-sub picker-meta-line">
          {selectedMeta.description && <span>{selectedMeta.description}</span>}
          {selectedMeta.constraints && (
            <span className="mono-num">{selectedMeta.constraints}</span>
          )}
          {selectedMeta.caseInfo && <span>{selectedMeta.caseInfo}</span>}
          {selectedMeta.unsupportedReason && (
            <span className="warn-copy">{selectedMeta.unsupportedReason}</span>
          )}
        </div>
      )}
    </section>
  );
};
