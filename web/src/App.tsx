import React, { useCallback, useEffect, useState } from "react";
import { CodeWorkspace } from "./components/CodeWorkspace";
import { BrowserTab, ProblemBrowser } from "./components/ProblemBrowser";
import { ResultsPanel } from "./components/ResultsPanel";
import { dataClient } from "./data/dataClient";
import type {
  BenchmarkJsonReport,
  BenchmarkOptions,
  BrowserRuntimeTelemetry,
  DataManifest,
  ExampleEntry,
  ProblemIndexEntry,
  ProblemSourcePayload,
  ProgressEvent,
  ResultEvent,
  TemplateEntry,
  Tier1ProblemChunk,
  Tier2ProblemChunk,
} from "./types/bench";
import { formatBytesCompact } from "./utils/format";
import {
  BenchmarkWorkerError,
  MAX_RUNS_PER_WORKER,
  workerManager,
  WorkerStatusSnapshot,
} from "./worker/workerManager";

const DEFAULT_CUSTOM_CONFIG = `SIZES = [25, 65, 160, 400]
STRATA = ["random", "sorted", "reverse_sorted"]

def generate(n, stratum, rng):
    arr = [rng.randint(-10_000, 10_000) for _ in range(n)]
    if stratum == "sorted":
        arr.sort()
    elif stratum == "reverse_sorted":
        arr.sort(reverse=True)
    return (arr,)

def validate(args, result):
    (arr,) = args
    return result == sum(arr)
`;

const DEFAULT_CUSTOM_SOLUTION_A = `from typing import List


class Solution:
    def solve(self, nums: List[int]) -> int:
        total = 0
        for x in nums:
            total += x
        return total
`;

const DEFAULT_CUSTOM_SOLUTION_B = `from typing import List


class Solution:
    def solve(self, nums: List[int]) -> int:
        return sum(nums)
`;

const DEFAULT_OPTIONS: BenchmarkOptions = {
  method: null,
  methodA: null,
  methodB: null,
  sizes: null,
  strata: null,
  samples: 15,
  warmup: 3,
  seed: 42,
  timeoutS: 10,
  recursionLimit: null,
  profile: true,
  unordered: false,
};

interface CompactRunSummary {
  id: string;
  label: string;
  reportType: "run" | "compare";
  verdict: string;
  timestamp: string;
}

const MAX_HISTORY_SUMMARIES = 5;

function summarizeResult(ev: ResultEvent, label: string): CompactRunSummary {
  const rep = ev.report;
  let verdict = "completed";
  if (rep.report_type === "run") {
    verdict = rep.scaling[0]?.is_inconclusive
      ? "inconclusive"
      : (rep.scaling[0]?.classification ?? "completed");
  } else {
    verdict =
      rep.overall_winner === "A" && rep.overall_speedup
        ? `A ${rep.overall_speedup.toFixed(2)}x`
        : rep.overall_winner === "B" && rep.overall_speedup
          ? `B ${(1 / Math.max(rep.overall_speedup, 1e-12)).toFixed(2)}x`
          : rep.overall_winner;
  }
  return {
    id: ev.id,
    label,
    reportType: rep.report_type,
    verdict,
    timestamp: new Date().toLocaleTimeString(),
  };
}

function parseSizesText(raw: string): number[] | null {
  const trimmed = raw.trim();
  if (!trimmed) return null;
  const parts = trimmed.split(",").map((s) => s.trim()).filter(Boolean);
  if (parts.length === 0) return null;
  const nums: number[] = [];
  for (const part of parts) {
    const n = Number(part);
    if (!Number.isInteger(n) || n <= 0) {
      throw new Error(
        `Invalid size "${part}": sizes must be comma-separated positive integers.`,
      );
    }
    nums.push(n);
  }
  return nums;
}

export const App: React.FC = () => {
  const [mode, setMode] = useState<"run" | "compare">("run");
  const [activeTab, setActiveTab] = useState<BrowserTab>("tier1");

  const [manifest, setManifest] = useState<DataManifest | null>(null);
  const [tier1Problems, setTier1Problems] = useState<ProblemIndexEntry[]>([]);
  const [tier2Problems, setTier2Problems] = useState<ProblemIndexEntry[] | null>(
    null,
  );
  const [tier2Loading, setTier2Loading] = useState(false);
  const [tier2Error, setTier2Error] = useState<string | null>(null);
  const [templates, setTemplates] = useState<TemplateEntry[]>([]);
  const [examples, setExamples] = useState<ExampleEntry[]>([]);
  const [catalogError, setCatalogError] = useState<string | null>(null);

  const [selectedKey, setSelectedKey] = useState<string>("custom:blank");
  const [loadingProblemKey, setLoadingProblemKey] = useState<string | null>(
    null,
  );

  const [activeTier1, setActiveTier1] = useState<Tier1ProblemChunk | null>(null);
  const [activeTier2, setActiveTier2] = useState<Tier2ProblemChunk | null>(null);
  const [activeTemplate, setActiveTemplate] = useState<TemplateEntry | null>(
    null,
  );
  const [isCustomSource, setIsCustomSource] = useState<boolean>(false);
  const [activeProblemLabel, setActiveProblemLabel] =
    useState<string>("Custom Problem");
  const [activeProblemMeta, setActiveProblemMeta] = useState<{
    signature: string;
    difficulty?: string;
    description?: string;
    constraints?: string;
    unsupportedReason?: string | null;
    caseInfo?: string;
  } | null>(null);

  const [solutionACode, setSolutionACode] = useState<string>(
    DEFAULT_CUSTOM_SOLUTION_A,
  );
  const [solutionBCode, setSolutionBCode] = useState<string>(
    DEFAULT_CUSTOM_SOLUTION_B,
  );
  const [configCode, setConfigCode] = useState<string>(DEFAULT_CUSTOM_CONFIG);
  const [sizesText, setSizesText] = useState<string>("");
  const [selectedStrata, setSelectedStrata] = useState<string[]>([]);
  const [options, setOptions] = useState<BenchmarkOptions>(DEFAULT_OPTIONS);

  const [isRunning, setIsRunning] = useState(false);
  const [workerStatus, setWorkerStatus] = useState<WorkerStatusSnapshot>(() =>
    workerManager.getStatus(),
  );
  const [progress, setProgress] = useState<ProgressEvent | null>(null);
  const [runError, setRunError] = useState<BenchmarkWorkerError | Error | null>(
    null,
  );

  const [activeResult, setActiveResult] = useState<{
    report: BenchmarkJsonReport;
    textReport: string;
    browserRuntime: BrowserRuntimeTelemetry;
  } | null>(null);
  const [recentRuns, setRecentRuns] = useState<CompactRunSummary[]>([]);

  const syncWorkerStatus = useCallback(() => {
    setWorkerStatus(workerManager.getStatus());
  }, []);

  const handleSelectTier1 = useCallback(async (entry: ProblemIndexEntry) => {
    const key = `tier1:${entry.slug}`;
    setLoadingProblemKey(key);
    setRunError(null);
    try {
      const chunk = await dataClient.fetchProblemChunk<Tier1ProblemChunk>(
        entry.chunk,
      );
      setActiveTier1(chunk);
      setActiveTier2(null);
      setActiveTemplate(null);
      setIsCustomSource(false);
      setSelectedKey(key);
      setActiveProblemLabel(`#${chunk.id} ${chunk.title}`);
      setActiveProblemMeta({
        signature: `Solution.${chunk.method}(${chunk.param_names.join(", ")}) -> ${chunk.return_type}`,
        difficulty: chunk.difficulty,
        description: `Tier 1 Curated · ${chunk.input_type} · N = ${chunk.n_meaning}`,
        constraints: chunk.official_max_n
          ? `min_n=${chunk.min_n}, official_max_n=${chunk.official_max_n}`
          : `min_n=${chunk.min_n}`,
        caseInfo: chunk.has_validate ? "config.validate() enabled" : undefined,
      });
      setSolutionACode(chunk.starter_code);
      setSolutionBCode(chunk.starter_code);
      setSizesText("");
      setSelectedStrata([]);
    } catch (err) {
      setRunError(
        err instanceof Error ? err : new Error("Failed to load Tier-1 problem"),
      );
    } finally {
      setLoadingProblemKey(null);
    }
  }, []);

  const handleSelectTier2 = useCallback(async (entry: ProblemIndexEntry) => {
    const key = `tier2:${entry.slug}`;
    setLoadingProblemKey(key);
    setRunError(null);
    try {
      const chunk = await dataClient.fetchProblemChunk<Tier2ProblemChunk>(
        entry.chunk,
      );
      setActiveTier1(null);
      setActiveTier2(chunk);
      setActiveTemplate(null);
      setIsCustomSource(false);
      setSelectedKey(key);
      setActiveProblemLabel(`#${chunk.id} ${chunk.title}`);
      setActiveProblemMeta({
        signature: `Solution.${chunk.method}(${chunk.param_names.join(", ")}) -> ${chunk.return_type}`,
        difficulty: chunk.difficulty,
        description: `Tier 2 Dataset (${chunk.split ?? "dataset"}) · ${chunk.tags.slice(0, 4).join(", ")}`,
        unsupportedReason: chunk.supported ? null : chunk.unsupported_reason,
        caseInfo: chunk.has_cases
          ? `${chunk.cases.length} static case(s) loaded${
              chunk.total_case_count ? ` (of ${chunk.total_case_count})` : ""
            }`
          : "Signature-derived generator schema (no static cases)",
      });
      setSolutionACode(chunk.starter_code);
      setSolutionBCode(chunk.starter_code);
      setSizesText("");
      setSelectedStrata([]);
    } catch (err) {
      setRunError(
        err instanceof Error ? err : new Error("Failed to load Tier-2 problem"),
      );
    } finally {
      setLoadingProblemKey(null);
    }
  }, []);

  const handleSelectTemplate = useCallback((tpl: TemplateEntry) => {
    const key = `template:${tpl.name}`;
    setActiveTier1(null);
    setActiveTier2(null);
    setActiveTemplate(tpl);
    setIsCustomSource(false);
    setSelectedKey(key);
    setRunError(null);
    setActiveProblemLabel(`Template: ${tpl.name}`);
    setActiveProblemMeta({
      signature: `Solution.${tpl.method}(${tpl.param_names.join(", ")}) -> ${tpl.return_type}`,
      description: tpl.description,
      caseInfo: `Default sizes: ${tpl.default_sizes.join(", ")}`,
    });
    setSolutionACode(tpl.starter_code);
    setSolutionBCode(tpl.starter_code);
    setSizesText("");
    setSelectedStrata([]);
  }, []);

  const handleSelectExample = useCallback((ex: ExampleEntry) => {
    const key = `example:${ex.id}`;
    setActiveTier1(null);
    setActiveTier2(null);
    setActiveTemplate(null);
    setIsCustomSource(true);
    setSelectedKey(key);
    setRunError(null);
    setActiveProblemLabel(ex.title);
    setActiveProblemMeta({
      signature: `Solution.${ex.method}(...)`,
      description: ex.description,
    });
    setSolutionACode(ex.solution_a_code);
    setSolutionBCode(ex.solution_b_code);
    setConfigCode(ex.config_code);
    setSizesText("");
    setSelectedStrata([]);
  }, []);

  const handleSelectBlankCustom = useCallback(() => {
    setActiveTier1(null);
    setActiveTier2(null);
    setActiveTemplate(null);
    setIsCustomSource(true);
    setSelectedKey("custom:blank");
    setRunError(null);
    setActiveProblemLabel("Custom Problem");
    setActiveProblemMeta({
      signature: "Solution.solve(nums)",
      description: "Editable Solution + custom config.py",
    });
    setSolutionACode(DEFAULT_CUSTOM_SOLUTION_A);
    setSolutionBCode(DEFAULT_CUSTOM_SOLUTION_B);
    setConfigCode(DEFAULT_CUSTOM_CONFIG);
    setSizesText("");
    setSelectedStrata([]);
  }, []);

  const handleCustomizeInConfig = useCallback(() => {
    let standalone: string | null = null;
    if (activeTier1) standalone = activeTier1.standalone_config_py;
    else if (activeTier2) standalone = activeTier2.standalone_config_py;
    else if (activeTemplate) standalone = activeTemplate.standalone_config_py;

    if (!standalone) return;
    setConfigCode(standalone);
    setIsCustomSource(true);
    setActiveTab("custom");
    setSelectedKey("custom:exported");
    setActiveProblemLabel((prev) => `${prev} (custom config.py)`);
    setActiveTier1(null);
    setActiveTier2(null);
    setActiveTemplate(null);
  }, [activeTier1, activeTier2, activeTemplate]);

  useEffect(() => {
    let cancelled = false;
    dataClient
      .fetchInitialCatalog()
      .then((cat) => {
        if (cancelled) return;
        setManifest(cat.manifest);
        setTier1Problems(cat.tier1Problems);
        setTemplates(cat.templates);
        setExamples(cat.examples);
        if (cat.tier1Problems.length > 0) {
          const initial =
            cat.tier1Problems.find((p) => p.slug === "two-sum") ??
            cat.tier1Problems[0];
          void handleSelectTier1(initial);
        }
      })
      .catch((err) => {
        if (cancelled) return;
        setCatalogError(
          err instanceof Error
            ? err.message
            : "Failed to load static problem catalog.",
        );
      });
    return () => {
      cancelled = true;
    };
  }, [handleSelectTier1]);

  const handleTabChange = useCallback(
    (tab: BrowserTab) => {
      setActiveTab(tab);
      if (tab === "tier2" && tier2Problems === null && !tier2Loading) {
        setTier2Loading(true);
        setTier2Error(null);
        dataClient
          .fetchTier2Index()
          .then((list) => {
            setTier2Problems(list);
          })
          .catch((err) => {
            setTier2Error(
              err instanceof Error
                ? err.message
                : "Failed to load Tier-2 index.",
            );
          })
          .finally(() => {
            setTier2Loading(false);
          });
      }
    },
    [tier2Problems, tier2Loading],
  );

  const buildSourcePayload = (): ProblemSourcePayload => {
    if (isCustomSource) {
      return { kind: "custom", configCode };
    }
    if (activeTier1) {
      return { kind: "tier1", slug: activeTier1.slug };
    }
    if (activeTier2) {
      return { kind: "tier2", chunk: activeTier2 };
    }
    if (activeTemplate) {
      return { kind: "template", name: activeTemplate.name };
    }
    return { kind: "custom", configCode };
  };

  const handleRun = async () => {
    if (isRunning) return;
    setRunError(null);

    let parsedSizes: number[] | null = null;
    try {
      parsedSizes = parseSizesText(sizesText);
    } catch (err) {
      setRunError(err instanceof Error ? err : new Error(String(err)));
      return;
    }

    const effectiveOptions: BenchmarkOptions = {
      ...options,
      sizes: parsedSizes,
      strata: selectedStrata.length > 0 ? selectedStrata : null,
    };

    const source = buildSourcePayload();
    setIsRunning(true);
    setProgress({
      id: "",
      kind: "progress",
      stage: "boot",
      message: "Preparing Pyodide execution worker...",
      percent: 1,
    });
    syncWorkerStatus();

    const statusPoll = setInterval(syncWorkerStatus, 250);

    try {
      const payload = {
        source,
        solutionACode,
        ...(mode === "compare" ? { solutionBCode } : {}),
        options: effectiveOptions,
      };
      const resultEvent =
        mode === "compare"
          ? await workerManager.compare(payload, (ev) => {
              setProgress(ev);
              syncWorkerStatus();
            })
          : await workerManager.run(payload, (ev) => {
              setProgress(ev);
              syncWorkerStatus();
            });

      setActiveResult({
        report: resultEvent.report,
        textReport: resultEvent.textReport,
        browserRuntime: resultEvent.browserRuntime,
      });
      setRecentRuns((prev) =>
        [summarizeResult(resultEvent, activeProblemLabel), ...prev].slice(
          0,
          MAX_HISTORY_SUMMARIES,
        ),
      );
    } catch (err) {
      setRunError(
        err instanceof Error ? err : new Error("Benchmark execution failed"),
      );
    } finally {
      clearInterval(statusPoll);
      setIsRunning(false);
      setProgress(null);
      syncWorkerStatus();
    }
  };

  const handleCancel = () => {
    workerManager.cancel();
    setIsRunning(false);
    setProgress(null);
    syncWorkerStatus();
  };

  const canCustomizeInConfig = Boolean(
    !isCustomSource &&
      ((activeTier1 && activeTier1.standalone_config_py) ||
        (activeTier2 && activeTier2.standalone_config_py) ||
        (activeTemplate && activeTemplate.standalone_config_py)),
  );

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-block">
          <div className="brand-title-row">
            <h1 className="brand-title">cp-bench</h1>
            <span className="brand-tag">Client-Side Pyodide Lab</span>
          </div>
          <p className="brand-subtitle">
            Low-noise algorithm benchmarking with calibrated batching, A/A noise-floor calibration, and empirical scaling
          </p>
        </div>

        <div className="topbar-controls">
          <div
            className="mode-switcher"
            role="group"
            aria-label="Benchmark mode"
          >
            <button
              type="button"
              data-testid="mode-run"
              className={`mode-btn ${mode === "run" ? "is-active" : ""}`}
              aria-pressed={mode === "run"}
              onClick={() => setMode("run")}
            >
              Single Solution
            </button>
            <button
              type="button"
              data-testid="mode-compare"
              className={`mode-btn ${mode === "compare" ? "is-active" : ""}`}
              aria-pressed={mode === "compare"}
              onClick={() => setMode("compare")}
            >
              Head-to-Head Compare
            </button>
          </div>

          <div
            className="worker-pill"
            data-testid="worker-status-pill"
            title={`Completed runs in current worker: ${workerStatus.completedRunsSinceBoot}/${MAX_RUNS_PER_WORKER}, Worker recycles: ${workerStatus.recycleCount}`}
          >
            <span className={`status-dot dot-${workerStatus.state}`} />
            <span className="mono-num">
              {workerStatus.state === "idle"
                ? "Worker: Idle"
                : workerStatus.state === "booting"
                  ? "Worker: Booting"
                  : workerStatus.state === "running"
                    ? "Worker: Running"
                    : `Ready${
                        workerStatus.pyodideVersion
                          ? ` · Pyodide ${workerStatus.pyodideVersion}`
                          : ""
                      }`}
            </span>
            {workerStatus.lastWasmHeapBytes > 0 && (
              <span className="mono-num worker-heap-label">
                {formatBytesCompact(workerStatus.lastWasmHeapBytes)}
              </span>
            )}
          </div>
        </div>
      </header>

      <main className="main-content">
        {catalogError && (
          <div className="error-banner" role="alert">
            <strong>Catalog load notice:</strong>
            <span>{catalogError}</span>
          </div>
        )}

        <ProblemBrowser
          activeTab={activeTab}
          onTabChange={handleTabChange}
          manifest={manifest}
          tier1Problems={tier1Problems}
          tier2Problems={tier2Problems}
          tier2Loading={tier2Loading}
          tier2Error={tier2Error}
          templates={templates}
          examples={examples}
          selectedKey={selectedKey}
          loadingProblemKey={loadingProblemKey}
          canCustomizeInConfig={canCustomizeInConfig}
          onSelectTier1={handleSelectTier1}
          onSelectTier2={handleSelectTier2}
          onSelectTemplate={handleSelectTemplate}
          onSelectExample={handleSelectExample}
          onSelectBlankCustom={handleSelectBlankCustom}
          onCustomizeInConfig={handleCustomizeInConfig}
        />

        {/* Selected Problem Metadata Strip */}
        <section className="problem-context-strip" aria-label="Selected problem details">
          <div className="context-main">
            <strong className="context-title" data-testid="selected-problem-title">
              {activeProblemLabel}
            </strong>
            {activeProblemMeta?.difficulty && (
              <span
                className={`diff-badge diff-${activeProblemMeta.difficulty.toLowerCase()}`}
              >
                {activeProblemMeta.difficulty}
              </span>
            )}
            <code className="context-signature">
              {activeProblemMeta?.signature ?? "Solution.solve(...)"}
            </code>
          </div>
          <div className="context-sub">
            {activeProblemMeta?.description && (
              <span>{activeProblemMeta.description}</span>
            )}
            {activeProblemMeta?.constraints && (
              <span className="mono-num">{activeProblemMeta.constraints}</span>
            )}
            {activeProblemMeta?.caseInfo && (
              <span>{activeProblemMeta.caseInfo}</span>
            )}
            {activeProblemMeta?.unsupportedReason && (
              <span className="warn-copy">
                {activeProblemMeta.unsupportedReason}
              </span>
            )}
          </div>
        </section>

        <CodeWorkspace
          mode={mode}
          isCustomSource={isCustomSource}
          solutionACode={solutionACode}
          onChangeSolutionA={setSolutionACode}
          solutionBCode={solutionBCode}
          onChangeSolutionB={setSolutionBCode}
          configCode={configCode}
          onChangeConfigCode={setConfigCode}
          sizesText={sizesText}
          onChangeSizesText={setSizesText}
          selectedStrata={selectedStrata}
          onChangeStrata={setSelectedStrata}
          options={options}
          onChangeOptions={setOptions}
          isRunning={isRunning}
          workerStatus={workerStatus}
          progress={progress}
          error={runError}
          onRun={handleRun}
          onCancel={handleCancel}
        />

        {recentRuns.length > 0 && (
          <section className="recent-runs-strip" aria-label="Recent run summaries">
            <span className="recent-label">Recent runs (bounded):</span>
            {recentRuns.map((item) => (
              <span key={item.id} className="recent-chip mono-num">
                {`${item.label} · ${item.verdict} · ${item.timestamp}`}
              </span>
            ))}
          </section>
        )}

        {activeResult && (
          <ResultsPanel
            report={activeResult.report}
            textReport={activeResult.textReport}
            browserRuntime={activeResult.browserRuntime}
          />
        )}
      </main>
    </div>
  );
};

export default App;
