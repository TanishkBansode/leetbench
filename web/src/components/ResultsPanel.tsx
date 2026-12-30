import React, { useState } from "react";
import type {
  BenchmarkJsonReport,
  BrowserRuntimeTelemetry,
  CompareBenchmarkReport,
  DiagnosticWarning,
  OpcodeStats,
  ProfileResult,
  RunBenchmarkReport,
  ScalingResult,
} from "../types/bench";
import {
  formatBytesCompact,
  formatNs,
  formatSignature,
} from "../utils/format";
import { ComparisonForestChart } from "./ComparisonForestChart";
import { ScalingChart } from "./ScalingChart";

interface ResultsPanelProps {
  report: BenchmarkJsonReport;
  textReport: string;
  browserRuntime: BrowserRuntimeTelemetry;
}

const DEFAULT_MEMORY_NOTE =
  "Measured via Python tracemalloc (traced Python heap allocations only; not total process RSS or LeetCode judge memory).";
const DEFAULT_OPCODE_NOTE =
  "Python opcode counts measure bytecode instructions executed inside solution-file frames only (excluding C built-ins and C extensions such as sum(), sorted(), or list.sort()). Opcode counts are supplementary and never override wall-clock scaling.";

function formatOpcodes(op: OpcodeStats | null): string {
  if (!op) return "—";
  if (!op.measured) return "skipped";
  if (op.agreed && op.opcodes !== null) return op.opcodes.toLocaleString();
  return "disagreed";
}

function renderScalingCards(
  items: ScalingResult[],
  prefixLabel?: string,
): React.ReactNode {
  if (items.length === 0) {
    return <p className="muted-copy">No scaling data available.</p>;
  }
  return (
    <div className="scaling-cards-grid">
      {items.map((sr) => {
        const badgeClass = sr.is_inconclusive
          ? "status-badge badge-warn"
          : "status-badge badge-pass";
        const heading = prefixLabel
          ? `${prefixLabel} · ${sr.stratum}`
          : sr.stratum;
        return (
          <div key={`${prefixLabel ?? "s"}-${sr.stratum}`} className="scaling-card">
            <div className="scaling-card-top">
              <span className="scaling-stratum">{heading}</span>
              <span className={badgeClass}>
                {sr.is_inconclusive ? "inconclusive" : sr.classification}
              </span>
            </div>
            {sr.reason && <p className="scaling-reason">{sr.reason}</p>}
            <dl className="metrics-kv">
              {sr.bootstrap_support !== null && (
                <>
                  <dt>Bootstrap support</dt>
                  <dd className="mono-num">
                    {`${(sr.bootstrap_support * 100).toFixed(0)}%`}
                  </dd>
                </>
              )}
              {sr.best_fit && (
                <>
                  <dt>Best fit</dt>
                  <dd className="mono-num">
                    {`${sr.best_fit.complexity} · R²=${
                      sr.best_fit.r2 === null ? "N/A" : sr.best_fit.r2.toFixed(4)
                    } · NRMSE=${sr.best_fit.nrmse.toFixed(4)} · BIC=${sr.best_fit.bic.toFixed(2)}`}
                  </dd>
                </>
              )}
              {sr.runner_up && (
                <>
                  <dt>Runner-up</dt>
                  <dd className="mono-num">
                    {`${sr.runner_up.complexity} · R²=${
                      sr.runner_up.r2 === null ? "N/A" : sr.runner_up.r2.toFixed(4)
                    } · NRMSE=${sr.runner_up.nrmse.toFixed(4)}`}
                  </dd>
                </>
              )}
            </dl>
            <p className="disclaimer-text">{sr.disclaimer}</p>
          </div>
        );
      })}
    </div>
  );
}

function renderDiagnosticsBlock(
  warnings: DiagnosticWarning[],
  title: string,
): React.ReactNode {
  return (
    <div className="diag-column">
      <h4 className="subsection-title">{title}</h4>
      {warnings.length === 0 ? (
        <p className="pass-copy">No heuristic AST warnings detected.</p>
      ) : (
        <ul className="diag-list">
          {warnings.map((w, idx) => (
            <li key={`${w.code}-${w.line}-${idx}`} className="diag-item">
              <div className="diag-item-head">
                <span
                  className={`status-badge ${
                    w.severity.toLowerCase() === "warning"
                      ? "badge-warn"
                      : "badge-info"
                  }`}
                >
                  {w.severity.toUpperCase()}
                </span>
                <span className="mono-num">{w.code}</span>
                <span className="muted-copy">
                  {`line ${w.line}, col ${w.col}${w.symbol ? ` (${w.symbol})` : ""}`}
                </span>
              </div>
              <p className="diag-msg">{w.message}</p>
              {w.explanation && (
                <p className="diag-expl">{w.explanation}</p>
              )}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function renderProfileBlock(profile: ProfileResult, title: string): React.ReactNode {
  return (
    <div className="profile-column">
      <h4 className="subsection-title">{title}</h4>
      {!profile.enabled ? (
        <p className="muted-copy">cProfile disabled.</p>
      ) : profile.error ? (
        <p className="warn-copy">
          {`cProfile (size=${profile.size}, stratum=${profile.stratum}): ${profile.error}`}
        </p>
      ) : (
        <>
          <p className="muted-copy mono-num">
            {`size=${profile.size} · stratum=${profile.stratum} · total=${profile.total_time_s.toFixed(6)} s`}
          </p>
          {profile.hotspots.length === 0 ? (
            <p className="muted-copy">No hotspots recorded.</p>
          ) : (
            <div
              tabIndex={0}
              role="region"
              aria-label={`${title} profiler hotspots`}
              className="table-wrapper compact-table-wrap"
            >
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Function</th>
                    <th>Location</th>
                    <th className="num-col">Calls</th>
                    <th className="num-col">TotTime</th>
                    <th className="num-col">CumTime</th>
                  </tr>
                </thead>
                <tbody>
                  {profile.hotspots.map((hs, idx) => (
                    <tr key={`${hs.function}-${idx}`}>
                      <td className="mono-num">{hs.function}</td>
                      <td className="mono-num">{`${hs.filename}:${hs.line}`}</td>
                      <td className="num-col mono-num">{hs.ncalls}</td>
                      <td className="num-col mono-num">
                        {`${hs.tottime_s.toFixed(6)} s`}
                      </td>
                      <td className="num-col mono-num">
                        {`${hs.cumtime_s.toFixed(6)} s`}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </>
      )}
    </div>
  );
}

export const ResultsPanel: React.FC<ResultsPanelProps> = ({
  report,
  textReport,
  browserRuntime,
}) => {
  const [showTextReport, setShowTextReport] = useState(false);
  const [copiedJson, setCopiedJson] = useState(false);

  const isCompare = report.report_type === "compare";
  const runReport = !isCompare ? (report as RunBenchmarkReport) : null;
  const cmpReport = isCompare ? (report as CompareBenchmarkReport) : null;

  const memoryNotes: string[] = [];
  if (runReport) {
    for (const m of runReport.measurements) {
      if (m.memory.note && !memoryNotes.includes(m.memory.note)) {
        memoryNotes.push(m.memory.note);
      }
    }
  } else if (cmpReport) {
    for (const c of cmpReport.comparisons) {
      for (const mem of [c.memory_a, c.memory_b]) {
        if (mem.note && !memoryNotes.includes(mem.note)) {
          memoryNotes.push(mem.note);
        }
      }
    }
  }

  const handleCopyJson = async () => {
    try {
      await navigator.clipboard.writeText(JSON.stringify(report, null, 2));
      setCopiedJson(true);
      setTimeout(() => setCopiedJson(false), 2000);
    } catch {
      setCopiedJson(false);
    }
  };

  const handleDownloadJson = () => {
    const blob = new Blob([JSON.stringify(report, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    const slug = report.config.problem_slug || "custom";
    a.download = `cp-bench-${report.report_type}-${slug}.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  return (
    <section
      className="results-container"
      aria-label="Benchmark scientific results"
      data-testid="results-panel"
    >
      {/* 1. Verdict & Overview Banner */}
      <div className="panel result-section" data-testid="verdict-banner">
        <div className="section-header-row">
          <h2 className="section-title">1. Verdict & Overview</h2>
          <div className="runtime-telemetry-badge" data-testid="browser-runtime-badge">
            <span className="mono-num">
              {`tick=${formatNs(browserRuntime.tickNs)}`}
            </span>
            <span className="mono-num">
              {`batch=${formatNs(browserRuntime.targetBatchNs)}`}
            </span>
            <span className="mono-num">
              {`heap=${formatBytesCompact(browserRuntime.wasmHeapBytes)}`}
            </span>
            <span>
              {browserRuntime.crossOriginIsolated ? "COI" : "Standard Clock"}
            </span>
          </div>
        </div>

        <div className="verdict-cards">
          {runReport && (
            <>
              <div className="verdict-kpi">
                <span className="kpi-label">Correctness</span>
                <span
                  data-testid="correctness-badge"
                  className={`status-badge ${
                    runReport.validation_passed === true
                      ? "badge-pass"
                      : runReport.validation_passed === false
                        ? "badge-fail"
                        : "badge-warn"
                  }`}
                >
                  {runReport.validation_passed === true
                    ? `PASS (${runReport.cases_validated} cases)`
                    : runReport.validation_passed === false
                      ? `FAIL (${runReport.cases_validated} cases)`
                      : "Skipped"}
                </span>
              </div>
              <div className="verdict-kpi">
                <span className="kpi-label">Empirical Scaling</span>
                <span
                  data-testid="primary-scaling-verdict"
                  className={`status-badge ${
                    runReport.scaling[0]?.is_inconclusive
                      ? "badge-warn"
                      : "badge-pass"
                  }`}
                >
                  {runReport.scaling[0]
                    ? runReport.scaling[0].is_inconclusive
                      ? `Inconclusive (${runReport.scaling[0].stratum})`
                      : `${runReport.scaling[0].classification} (${runReport.scaling[0].stratum})`
                    : "N/A"}
                </span>
              </div>
              <div className="verdict-kpi">
                <span className="kpi-label">Signature</span>
                <span className="mono-num kpi-value">
                  {formatSignature(runReport.solution)}
                </span>
              </div>
            </>
          )}

          {cmpReport && (
            <>
              <div className="verdict-kpi">
                <span className="kpi-label">Differential Correctness</span>
                <span
                  data-testid="correctness-badge"
                  className={`status-badge ${
                    cmpReport.differential.passed ? "badge-pass" : "badge-fail"
                  }`}
                >
                  {cmpReport.differential.passed
                    ? `PASS (${cmpReport.differential.cases_checked} cases)`
                    : `FAIL (${cmpReport.differential.cases_checked} cases)`}
                </span>
              </div>
              <div className="verdict-kpi">
                <span className="kpi-label">Overall Winner</span>
                <span
                  data-testid="overall-winner-badge"
                  className={`status-badge ${
                    cmpReport.overall_winner === "A" ||
                    cmpReport.overall_winner === "B"
                      ? "badge-pass"
                      : "badge-warn"
                  }`}
                >
                  {cmpReport.overall_winner === "A" && cmpReport.overall_speedup
                    ? `Winner: A (${cmpReport.overall_speedup.toFixed(2)}x faster)`
                    : cmpReport.overall_winner === "B" &&
                        cmpReport.overall_speedup
                      ? `Winner: B (${(1 / Math.max(cmpReport.overall_speedup, 1e-12)).toFixed(2)}x faster)`
                      : cmpReport.overall_winner === "mixed"
                        ? "Mixed (no consistent winner)"
                        : "Inconclusive"}
                </span>
              </div>
              <div className="verdict-kpi">
                <span className="kpi-label">A/A Noise Floor</span>
                <span className="mono-num kpi-value" data-testid="aa-noise-floor">
                  {cmpReport.aa_noise_floor !== null
                    ? `${(cmpReport.aa_noise_floor * 100).toFixed(1)}%`
                    : "N/A"}
                </span>
              </div>
              <div className="verdict-kpi">
                <span className="kpi-label">Signatures</span>
                <span className="mono-num kpi-value">
                  {`A: ${formatSignature(cmpReport.solution_a)} | B: ${formatSignature(cmpReport.solution_b)}`}
                </span>
              </div>
            </>
          )}
        </div>
      </div>

      {/* 2. Scaling Plot & Metrics */}
      <div className="panel result-section">
        <h2 className="section-title">2. Scaling Analysis</h2>
        <ScalingChart
          scalingA={runReport ? runReport.scaling : cmpReport!.scaling_a}
          scalingB={cmpReport?.scaling_b}
          labelA={runReport ? "Solution" : "Solution A"}
          labelB="Solution B"
        />
        {runReport && renderScalingCards(runReport.scaling)}
        {cmpReport && (
          <div className="dual-scaling-wrap">
            {renderScalingCards(cmpReport.scaling_a, "Solution A")}
            {renderScalingCards(cmpReport.scaling_b, "Solution B")}
          </div>
        )}
        {((runReport && runReport.opcode_scaling.length > 0) ||
          (cmpReport &&
            (cmpReport.opcode_scaling_a.length > 0 ||
              cmpReport.opcode_scaling_b.length > 0))) && (
          <div className="opcode-scaling-block">
            <h3 className="subsection-title">
              Supplementary Python Opcode Scaling
            </h3>
            {runReport && renderScalingCards(runReport.opcode_scaling, "Opcodes")}
            {cmpReport && (
              <div className="dual-scaling-wrap">
                {renderScalingCards(
                  cmpReport.opcode_scaling_a,
                  "Solution A Opcodes",
                )}
                {renderScalingCards(
                  cmpReport.opcode_scaling_b,
                  "Solution B Opcodes",
                )}
              </div>
            )}
          </div>
        )}
      </div>

      {/* 3. Comparison CI Forest Plot (Compare mode) */}
      {cmpReport && (
        <div className="panel result-section">
          <h2 className="section-title">
            3. Head-to-Head Ratio & 95% Bootstrap CI Forest Plot
          </h2>
          <ComparisonForestChart
            comparisons={cmpReport.comparisons}
            aaNoiseFloor={cmpReport.aa_noise_floor}
          />
        </div>
      )}

      {/* 4. Measurements Table */}
      <div className="panel result-section">
        <h2 className="section-title">
          {isCompare ? "4. Measurements Table" : "3. Measurements Table"}
        </h2>
        <div
          tabIndex={0}
          role="region"
          aria-label="Benchmark measurements table"
          className="table-wrapper"
        >
          {runReport && (
            <table className="data-table" data-testid="measurements-table">
              <thead>
                <tr>
                  <th className="num-col">Size</th>
                  <th>Stratum</th>
                  <th className="num-col">Median</th>
                  <th className="num-col">IQR</th>
                  <th className="num-col">p95</th>
                  <th className="num-col">Min..Max</th>
                  <th className="num-col">Peak Mem</th>
                  <th className="num-col">Inner Reps</th>
                  <th className="num-col">Opcodes</th>
                </tr>
              </thead>
              <tbody>
                {runReport.measurements.map((m) => (
                  <tr key={`${m.size}-${m.stratum}`}>
                    <th className="num-col mono-num">{m.size}</th>
                    <td>{m.stratum}</td>
                    <td className="num-col mono-num">
                      {formatNs(m.timing.median_ns)}
                    </td>
                    <td className="num-col mono-num">
                      {formatNs(m.timing.iqr_ns)}
                    </td>
                    <td className="num-col mono-num">
                      {formatNs(m.timing.p95_ns)}
                    </td>
                    <td className="num-col mono-num">
                      {`${formatNs(m.timing.min_ns)}..${formatNs(m.timing.max_ns)}`}
                    </td>
                    <td className="num-col mono-num">
                      {m.memory.measured
                        ? formatBytesCompact(m.memory.peak_bytes)
                        : "not measured"}
                    </td>
                    <td className="num-col mono-num">{`${m.timing.inner_reps}x`}</td>
                    <td className="num-col mono-num">
                      {formatOpcodes(m.opcodes)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}

          {cmpReport && (
            <table className="data-table" data-testid="measurements-table">
              <thead>
                <tr>
                  <th className="num-col">Size</th>
                  <th>Stratum</th>
                  <th className="num-col">A Median (IQR)</th>
                  <th className="num-col">B Median (IQR)</th>
                  <th className="num-col">A/B Ratio</th>
                  <th className="num-col">95% CI</th>
                  <th className="num-col">Peak Mem (A / B)</th>
                  <th className="num-col">Reps (A / B)</th>
                  <th className="num-col">Opcodes (A / B)</th>
                  <th>Verdict</th>
                </tr>
              </thead>
              <tbody>
                {cmpReport.comparisons.map((c) => {
                  const ratio =
                    c.ratio_a_over_b ??
                    c.stats_a.median_ns / Math.max(c.stats_b.median_ns, 1e-12);
                  const ciStr =
                    c.ci_low_a_over_b !== null && c.ci_high_a_over_b !== null
                      ? `[${c.ci_low_a_over_b.toFixed(3)}x..${c.ci_high_a_over_b.toFixed(3)}x]`
                      : "n/a";
                  const memA = c.memory_a.measured
                    ? formatBytesCompact(c.memory_a.peak_bytes)
                    : "n/a";
                  const memB = c.memory_b.measured
                    ? formatBytesCompact(c.memory_b.peak_bytes)
                    : "n/a";
                  const verdictBadge =
                    c.faster === "A"
                      ? `A faster (${c.speedup_a_over_b.toFixed(2)}x)`
                      : c.faster === "B"
                        ? `B faster (${(1 / Math.max(c.speedup_a_over_b, 1e-12)).toFixed(2)}x)`
                        : "inconclusive";
                  return (
                    <tr key={`${c.size}-${c.stratum}`}>
                      <th className="num-col mono-num">{c.size}</th>
                      <td>{c.stratum}</td>
                      <td className="num-col mono-num">
                        {`${formatNs(c.stats_a.median_ns)} (${formatNs(c.stats_a.iqr_ns)})`}
                      </td>
                      <td className="num-col mono-num">
                        {`${formatNs(c.stats_b.median_ns)} (${formatNs(c.stats_b.iqr_ns)})`}
                      </td>
                      <td className="num-col mono-num">{`${ratio.toFixed(3)}x`}</td>
                      <td className="num-col mono-num">{ciStr}</td>
                      <td className="num-col mono-num">{`${memA} / ${memB}`}</td>
                      <td className="num-col mono-num">
                        {`${c.stats_a.inner_reps}x / ${c.stats_b.inner_reps}x`}
                      </td>
                      <td className="num-col mono-num">
                        {`${formatOpcodes(c.opcodes_a)} / ${formatOpcodes(c.opcodes_b)}`}
                      </td>
                      <td>
                        <span
                          className={`status-badge ${
                            c.faster === "A" || c.faster === "B"
                              ? "badge-pass"
                              : "badge-warn"
                          }`}
                        >
                          {verdictBadge}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )}
        </div>
        <div className="table-disclaimers">
          <p className="disclaimer-text">
            <strong>Memory note:</strong>{" "}
            {memoryNotes[0] || DEFAULT_MEMORY_NOTE}
          </p>
          <p className="disclaimer-text">
            <strong>Opcode note:</strong>{" "}
            {report.opcode_note || DEFAULT_OPCODE_NOTE}
          </p>
        </div>
      </div>

      {/* 5. Diagnostics, Profiler, Conclusions & Export */}
      <div className="panel result-section">
        <h2 className="section-title">
          {isCompare
            ? "5. Diagnostics, Profiler, Conclusions & Export"
            : "4 & 5. Diagnostics, Profiler, Conclusions & Export"}
        </h2>

        <div className="diag-grid">
          {runReport &&
            renderDiagnosticsBlock(runReport.diagnostics, "Static AST Diagnostics")}
          {cmpReport && (
            <>
              {renderDiagnosticsBlock(
                cmpReport.diagnostics_a,
                "Solution A AST Diagnostics",
              )}
              {renderDiagnosticsBlock(
                cmpReport.diagnostics_b,
                "Solution B AST Diagnostics",
              )}
            </>
          )}
        </div>
        <p className="disclaimer-text">{report.diagnostics_note}</p>

        <div className="profile-grid">
          {runReport &&
            renderProfileBlock(runReport.profile, "cProfile Hotspots")}
          {cmpReport && (
            <>
              {renderProfileBlock(
                cmpReport.profile_a,
                "Solution A cProfile Hotspots",
              )}
              {renderProfileBlock(
                cmpReport.profile_b,
                "Solution B cProfile Hotspots",
              )}
            </>
          )}
        </div>

        <div className="conclusions-block">
          <h3 className="subsection-title">Conclusions</h3>
          <ul className="conclusions-list">
            {report.conclusions.map((c, idx) => (
              <li key={idx}>{c}</li>
            ))}
          </ul>
        </div>

        <div className="export-bar">
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            data-testid="copy-json-btn"
            onClick={handleCopyJson}
          >
            {copiedJson ? "Copied JSON" : "Copy JSON (v1.0)"}
          </button>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            data-testid="download-json-btn"
            onClick={handleDownloadJson}
          >
            Download JSON
          </button>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            data-testid="toggle-text-report-btn"
            aria-expanded={showTextReport}
            onClick={() => setShowTextReport((v) => !v)}
          >
            {showTextReport ? "Hide Text Report" : "View Text Report"}
          </button>
        </div>

        {showTextReport && (
          <pre className="text-report-pre" data-testid="text-report-view">
            {textReport}
          </pre>
        )}
      </div>
    </section>
  );
};
