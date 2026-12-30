import React, { useState } from "react";
import type {
  BenchmarkOptions,
  ProgressEvent,
} from "../types/bench";
import type {
  BenchmarkWorkerError,
  WorkerStatusSnapshot,
} from "../worker/workerManager";
import { CodeEditor } from "./CodeEditor";

export const ALL_STRATA = [
  "random",
  "sorted",
  "reverse_sorted",
  "repeated",
  "degenerate",
  "adversarial",
] as const;

interface CodeWorkspaceProps {
  mode: "run" | "compare";
  isCustomSource: boolean;
  solutionACode: string;
  onChangeSolutionA: (val: string) => void;
  solutionBCode: string;
  onChangeSolutionB: (val: string) => void;
  configCode: string;
  onChangeConfigCode: (val: string) => void;
  sizesText: string;
  onChangeSizesText: (val: string) => void;
  selectedStrata: string[];
  onChangeStrata: (strata: string[]) => void;
  options: BenchmarkOptions;
  onChangeOptions: (next: BenchmarkOptions) => void;
  isRunning: boolean;
  workerStatus: WorkerStatusSnapshot;
  progress: ProgressEvent | null;
  error: BenchmarkWorkerError | Error | null;
  onRun: () => void;
  onCancel: () => void;
}

export const CodeWorkspace: React.FC<CodeWorkspaceProps> = ({
  mode,
  isCustomSource,
  solutionACode,
  onChangeSolutionA,
  solutionBCode,
  onChangeSolutionB,
  configCode,
  onChangeConfigCode,
  sizesText,
  onChangeSizesText,
  selectedStrata,
  onChangeStrata,
  options,
  onChangeOptions,
  isRunning,
  workerStatus,
  progress,
  error,
  onRun,
  onCancel,
}) => {
  const [optionsOpen, setOptionsOpen] = useState(false);

  const toggleStratum = (stratum: string) => {
    if (selectedStrata.includes(stratum)) {
      onChangeStrata(selectedStrata.filter((s) => s !== stratum));
    } else {
      onChangeStrata([...selectedStrata, stratum]);
    }
  };

  const workerError =
    error && "errorType" in error ? (error as BenchmarkWorkerError) : null;

  return (
    <section className="panel workspace-panel" aria-label="Code and benchmark controls">
      <div className={`editors-grid ${mode === "compare" ? "is-compare" : ""}`}>
        <CodeEditor
          id="editor-solution-a"
          label={mode === "compare" ? "Solution A" : "Solution"}
          value={solutionACode}
          onChange={onChangeSolutionA}
          minHeight="250px"
          testId="editor-solution-a"
        />

        {mode === "compare" && (
          <CodeEditor
            id="editor-solution-b"
            label="Solution B"
            value={solutionBCode}
            onChange={onChangeSolutionB}
            minHeight="250px"
            testId="editor-solution-b"
          />
        )}
      </div>

      {isCustomSource && (
        <div className="custom-config-wrap">
          <CodeEditor
            id="editor-config-py"
            label="config.py (Problem generator, sizes, strata, validate)"
            value={configCode}
            onChange={onChangeConfigCode}
            minHeight="220px"
            testId="editor-config-py"
          />
        </div>
      )}

      {/* Collapsible Benchmark Options */}
      <div className="options-accordion">
        <button
          type="button"
          className="options-toggle"
          aria-expanded={optionsOpen}
          data-testid="toggle-options-btn"
          onClick={() => setOptionsOpen((v) => !v)}
        >
          <span>Benchmark Options</span>
          <span className="options-summary">
            {`samples=${options.samples} · warmup=${options.warmup} · seed=${options.seed} · timeout=${options.timeoutS}s${
              options.unordered ? " · unordered" : ""
            }${options.profile ? " · cProfile" : ""}`}
          </span>
        </button>

        {optionsOpen && (
          <div className="options-grid" data-testid="options-panel">
            <div className="field-group">
              <label htmlFor="opt-sizes" className="field-label">
                Sizes (comma-separated, blank = auto)
              </label>
              <input
                id="opt-sizes"
                data-testid="opt-sizes"
                type="text"
                className="text-input"
                value={sizesText}
                onChange={(e) => onChangeSizesText(e.target.value)}
                placeholder="e.g. 25, 65, 160, 400"
              />
            </div>

            <div className="field-group">
              <label htmlFor="opt-samples" className="field-label">
                Samples
              </label>
              <input
                id="opt-samples"
                data-testid="opt-samples"
                type="number"
                min={1}
                max={200}
                className="text-input"
                value={options.samples}
                onChange={(e) =>
                  onChangeOptions({
                    ...options,
                    samples: Math.max(1, Number(e.target.value) || 1),
                  })
                }
              />
            </div>

            <div className="field-group">
              <label htmlFor="opt-warmup" className="field-label">
                Warmup
              </label>
              <input
                id="opt-warmup"
                data-testid="opt-warmup"
                type="number"
                min={0}
                max={50}
                className="text-input"
                value={options.warmup}
                onChange={(e) =>
                  onChangeOptions({
                    ...options,
                    warmup: Math.max(0, Number(e.target.value) || 0),
                  })
                }
              />
            </div>

            <div className="field-group">
              <label htmlFor="opt-seed" className="field-label">
                Seed
              </label>
              <input
                id="opt-seed"
                data-testid="opt-seed"
                type="number"
                className="text-input"
                value={options.seed}
                onChange={(e) =>
                  onChangeOptions({
                    ...options,
                    seed: Number.isFinite(Number(e.target.value))
                      ? Number(e.target.value)
                      : 42,
                  })
                }
              />
            </div>

            <div className="field-group">
              <label htmlFor="opt-timeout" className="field-label">
                Timeout (seconds / phase)
              </label>
              <input
                id="opt-timeout"
                data-testid="opt-timeout"
                type="number"
                min={0.2}
                step={0.5}
                className="text-input"
                value={options.timeoutS}
                onChange={(e) =>
                  onChangeOptions({
                    ...options,
                    timeoutS: Math.max(0.2, Number(e.target.value) || 10),
                  })
                }
              />
            </div>

            <div className="field-group">
              <label htmlFor="opt-recursion" className="field-label">
                Recursion Limit (optional)
              </label>
              <input
                id="opt-recursion"
                data-testid="opt-recursion"
                type="number"
                min={50}
                className="text-input"
                placeholder="Default"
                value={options.recursionLimit ?? ""}
                onChange={(e) => {
                  const val = e.target.value.trim();
                  onChangeOptions({
                    ...options,
                    recursionLimit: val === "" ? null : Number(val),
                  });
                }}
              />
            </div>

            {mode === "run" ? (
              <div className="field-group">
                <label htmlFor="opt-method" className="field-label">
                  Method Override
                </label>
                <input
                  id="opt-method"
                  data-testid="opt-method"
                  type="text"
                  className="text-input"
                  placeholder="Auto-detect"
                  value={options.method ?? ""}
                  onChange={(e) =>
                    onChangeOptions({
                      ...options,
                      method: e.target.value.trim() || null,
                    })
                  }
                />
              </div>
            ) : (
              <>
                <div className="field-group">
                  <label htmlFor="opt-method-a" className="field-label">
                    Method A Override
                  </label>
                  <input
                    id="opt-method-a"
                    data-testid="opt-method-a"
                    type="text"
                    className="text-input"
                    placeholder="Auto-detect"
                    value={options.methodA ?? ""}
                    onChange={(e) =>
                      onChangeOptions({
                        ...options,
                        methodA: e.target.value.trim() || null,
                      })
                    }
                  />
                </div>
                <div className="field-group">
                  <label htmlFor="opt-method-b" className="field-label">
                    Method B Override
                  </label>
                  <input
                    id="opt-method-b"
                    data-testid="opt-method-b"
                    type="text"
                    className="text-input"
                    placeholder="Auto-detect"
                    value={options.methodB ?? ""}
                    onChange={(e) =>
                      onChangeOptions({
                        ...options,
                        methodB: e.target.value.trim() || null,
                      })
                    }
                  />
                </div>
              </>
            )}

            <div className="field-group field-span-full">
              <span className="field-label">
                Strata (leave empty for problem/config defaults)
              </span>
              <div className="strata-checks">
                {ALL_STRATA.map((st) => (
                  <label key={st} className="checkbox-chip">
                    <input
                      type="checkbox"
                      checked={selectedStrata.includes(st)}
                      onChange={() => toggleStratum(st)}
                    />
                    <span>{st}</span>
                  </label>
                ))}
              </div>
            </div>

            <div className="field-group field-span-full checkboxes-row">
              <label className="checkbox-chip">
                <input
                  type="checkbox"
                  data-testid="opt-unordered"
                  checked={options.unordered}
                  onChange={(e) =>
                    onChangeOptions({ ...options, unordered: e.target.checked })
                  }
                />
                <span>Unordered output comparison</span>
              </label>

              <label className="checkbox-chip">
                <input
                  type="checkbox"
                  data-testid="opt-profile"
                  checked={options.profile}
                  onChange={(e) =>
                    onChangeOptions({ ...options, profile: e.target.checked })
                  }
                />
                <span>Enable cProfile hotspots</span>
              </label>
            </div>
          </div>
        )}
      </div>

      {/* Run / Cancel Action Row */}
      <div className="action-bar">
        <div className="action-buttons">
          <button
            type="button"
            className="btn btn-primary"
            data-testid="run-benchmark-btn"
            disabled={isRunning}
            onClick={onRun}
          >
            {isRunning
              ? workerStatus.state === "booting"
                ? "Loading Pyodide Runtime..."
                : "Running Benchmark..."
              : mode === "compare"
                ? "Compare Solutions"
                : "Run Benchmark"}
          </button>
          <button
            type="button"
            className="btn btn-danger-outline"
            data-testid="cancel-benchmark-btn"
            disabled={!isRunning}
            onClick={onCancel}
          >
            Cancel
          </button>
        </div>

        {(isRunning || progress) && (
          <div className="progress-area" data-testid="progress-bar-area">
            <div className="progress-meta">
              <span className="progress-stage">
                {progress
                  ? `${progress.stage}${
                      progress.size !== undefined ? ` · N=${progress.size}` : ""
                    }${progress.stratum ? ` · ${progress.stratum}` : ""}`
                  : workerStatus.state === "booting"
                    ? "Booting Pyodide WASM..."
                    : "Starting..."}
              </span>
              <span className="progress-msg">{progress?.message ?? ""}</span>
            </div>
            <div
              className="progress-track"
              role="progressbar"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={Math.round(progress?.percent ?? 0)}
            >
              <div
                className="progress-fill"
                style={{
                  width: `${Math.max(4, Math.min(100, progress?.percent ?? 10))}%`,
                }}
              />
            </div>
          </div>
        )}
      </div>

      {/* Error / Mismatch Banner */}
      {error && (
        <div className="error-banner" role="alert" data-testid="error-banner">
          <div className="error-banner-head">
            <strong>
              {workerError ? workerError.errorType : "Benchmark Error"}
            </strong>
            <span>{error.message}</span>
          </div>

          {workerError?.mismatch && (() => {
            const mm = workerError.mismatch;
            const mismatchLines: string[] = [];
            if (typeof mm.inputs_repr === "string" && mm.inputs_repr.length > 0) {
              mismatchLines.push(`Inputs: ${mm.inputs_repr}`);
            }
            if (typeof mm.expected_repr === "string" && mm.expected_repr.length > 0) {
              mismatchLines.push(`Expected: ${mm.expected_repr}`);
            }
            if (typeof mm.actual_repr === "string" && mm.actual_repr.length > 0) {
              mismatchLines.push(`Actual: ${mm.actual_repr}`);
            }
            if (typeof mm.output_a_repr === "string" && mm.output_a_repr.length > 0) {
              mismatchLines.push(`Output A: ${mm.output_a_repr}`);
            }
            if (typeof mm.output_b_repr === "string" && mm.output_b_repr.length > 0) {
              mismatchLines.push(`Output B: ${mm.output_b_repr}`);
            }
            return (
              <div className="mismatch-details" data-testid="mismatch-details">
                <div className="mismatch-meta mono-num">
                  {`size=${String(mm.size ?? "?")} · stratum=${String(
                    mm.stratum ?? "?",
                  )} · case=${String(mm.case_index ?? "?")}`}
                </div>
                {typeof mm.reason === "string" && <p>{mm.reason}</p>}
                {mismatchLines.length > 0 && (
                  <pre className="mismatch-pre">{mismatchLines.join("\n")}</pre>
                )}
              </div>
            );
          })()}

          {workerError?.tracebackText && (
            <details className="traceback-details">
              <summary>Python / Worker Traceback</summary>
              <pre className="traceback-pre">{workerError.tracebackText}</pre>
            </details>
          )}
        </div>
      )}
    </section>
  );
};
