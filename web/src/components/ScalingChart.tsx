import React, { useMemo, useState } from "react";
import type { ScalingResult } from "../types/bench";
import { formatNs, predictModelValue } from "../utils/format";

interface ScalingChartProps {
  scalingA: ScalingResult[];
  scalingB?: ScalingResult[];
  labelA?: string;
  labelB?: string;
}

const PAD_LEFT = 72;
const PAD_RIGHT = 24;
const PAD_TOP = 24;
const PAD_BOTTOM = 44;
const WIDTH = 640;
const HEIGHT = 290;

export const ScalingChart: React.FC<ScalingChartProps> = ({
  scalingA,
  scalingB,
  labelA = "Solution A",
  labelB = "Solution B",
}) => {
  const strata = useMemo(() => {
    const names = new Set<string>();
    for (const s of scalingA) names.add(s.stratum);
    for (const s of scalingB ?? []) names.add(s.stratum);
    return Array.from(names);
  }, [scalingA, scalingB]);

  const [selectedStratum, setSelectedStratum] = useState<string>(
    strata[0] ?? "random",
  );
  const [logScale, setLogScale] = useState<boolean>(true);

  const activeStratum = strata.includes(selectedStratum)
    ? selectedStratum
    : (strata[0] ?? "random");

  const srA = scalingA.find((s) => s.stratum === activeStratum) ?? scalingA[0];
  const srB = scalingB?.find((s) => s.stratum === activeStratum);

  const pointsA = useMemo(() => {
    if (!srA) return [];
    return srA.sizes_used.map((n, i) => ({
      n,
      y: srA.medians_ns[i] ?? 0,
    }));
  }, [srA]);

  const pointsB = useMemo(() => {
    if (!srB) return [];
    return srB.sizes_used.map((n, i) => ({
      n,
      y: srB.medians_ns[i] ?? 0,
    }));
  }, [srB]);

  const fitCurveA = useMemo(() => {
    if (!srA?.best_fit?.valid || pointsA.length < 2) return [];
    const minN = Math.min(...pointsA.map((p) => p.n));
    const maxN = Math.max(...pointsA.map((p) => p.n));
    const steps = 28;
    const pts: Array<{ n: number; y: number }> = [];
    for (let i = 0; i <= steps; i++) {
      const n =
        logScale && minN > 0
          ? minN * Math.pow(maxN / minN, i / steps)
          : minN + ((maxN - minN) * i) / steps;
      const y = predictModelValue(srA.best_fit, n);
      if (Number.isFinite(y) && y > 0) {
        pts.push({ n, y });
      }
    }
    return pts;
  }, [srA, pointsA, logScale]);

  const fitCurveB = useMemo(() => {
    if (!srB?.best_fit?.valid || pointsB.length < 2) return [];
    const minN = Math.min(...pointsB.map((p) => p.n));
    const maxN = Math.max(...pointsB.map((p) => p.n));
    const steps = 28;
    const pts: Array<{ n: number; y: number }> = [];
    for (let i = 0; i <= steps; i++) {
      const n =
        logScale && minN > 0
          ? minN * Math.pow(maxN / minN, i / steps)
          : minN + ((maxN - minN) * i) / steps;
      const y = predictModelValue(srB.best_fit, n);
      if (Number.isFinite(y) && y > 0) {
        pts.push({ n, y });
      }
    }
    return pts;
  }, [srB, pointsB, logScale]);

  const allPoints = [...pointsA, ...pointsB, ...fitCurveA, ...fitCurveB].filter(
    (p) => p.n > 0 && p.y > 0 && Number.isFinite(p.y),
  );

  if (allPoints.length === 0 || !srA) {
    return (
      <div className="empty-chart-box" data-testid="scaling-chart-empty">
        No scaling points available for chart rendering.
      </div>
    );
  }

  const rawMinX = Math.min(...allPoints.map((p) => p.n));
  const rawMaxX = Math.max(...allPoints.map((p) => p.n));
  const rawMinY = Math.min(...allPoints.map((p) => p.y));
  const rawMaxY = Math.max(...allPoints.map((p) => p.y));

  const plotW = WIDTH - PAD_LEFT - PAD_RIGHT;
  const plotH = HEIGHT - PAD_TOP - PAD_BOTTOM;

  const mapX = (n: number): number => {
    if (rawMaxX === rawMinX) return PAD_LEFT + plotW / 2;
    if (logScale) {
      const lo = Math.log10(Math.max(1, rawMinX));
      const hi = Math.log10(Math.max(1, rawMaxX));
      if (hi === lo) return PAD_LEFT + plotW / 2;
      return PAD_LEFT + ((Math.log10(Math.max(1, n)) - lo) / (hi - lo)) * plotW;
    }
    return PAD_LEFT + ((n - rawMinX) / (rawMaxX - rawMinX)) * plotW;
  };

  const mapY = (y: number): number => {
    const safeMinY = Math.max(1, rawMinY * 0.85);
    const safeMaxY = Math.max(safeMinY * 1.2, rawMaxY * 1.15);
    if (logScale) {
      const lo = Math.log10(safeMinY);
      const hi = Math.log10(safeMaxY);
      const norm = (Math.log10(Math.max(safeMinY, y)) - lo) / Math.max(hi - lo, 1e-6);
      return PAD_TOP + plotH - norm * plotH;
    }
    const norm = (y - 0) / Math.max(safeMaxY, 1e-6);
    return PAD_TOP + plotH - norm * plotH;
  };

  const toPolyline = (pts: Array<{ n: number; y: number }>): string =>
    pts.map((p) => `${mapX(p.n).toFixed(1)},${mapY(p.y).toFixed(1)}`).join(" ");

  const xTicks = Array.from(
    new Set([...pointsA.map((p) => p.n), ...pointsB.map((p) => p.n)]),
  ).sort((a, b) => a - b);

  const yTickValues = (() => {
    const lo = Math.max(1, rawMinY * 0.85);
    const hi = Math.max(lo * 1.2, rawMaxY * 1.15);
    const count = 4;
    const ticks: number[] = [];
    for (let i = 0; i <= count; i++) {
      if (logScale) {
        ticks.push(lo * Math.pow(hi / lo, i / count));
      } else {
        ticks.push((hi * i) / count);
      }
    }
    return ticks;
  })();

  return (
    <div className="chart-card" data-testid="scaling-chart">
      <div className="chart-toolbar">
        <div className="chart-toolbar-group">
          <label htmlFor="scaling-stratum-select" className="field-label-inline">
            Stratum
          </label>
          <select
            id="scaling-stratum-select"
            value={activeStratum}
            onChange={(e) => setSelectedStratum(e.target.value)}
            className="compact-select"
          >
            {strata.map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </select>
        </div>
        <div className="chart-toolbar-group">
          <button
            type="button"
            className={`seg-btn ${logScale ? "is-active" : ""}`}
            onClick={() => setLogScale(true)}
            aria-pressed={logScale}
          >
            Log-Log
          </button>
          <button
            type="button"
            className={`seg-btn ${!logScale ? "is-active" : ""}`}
            onClick={() => setLogScale(false)}
            aria-pressed={!logScale}
          >
            Linear
          </button>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        className="svg-plot"
        role="img"
        aria-label={`Empirical runtime scaling plot for stratum ${activeStratum}`}
      >
        {/* Horizontal grid lines */}
        {yTickValues.map((val, idx) => {
          const py = mapY(val);
          return (
            <g key={`y-${idx}`}>
              <line
                x1={PAD_LEFT}
                y1={py}
                x2={WIDTH - PAD_RIGHT}
                y2={py}
                stroke="#e5e7eb"
                strokeDasharray="3 3"
              />
              <text
                x={PAD_LEFT - 8}
                y={py + 4}
                textAnchor="end"
                className="svg-axis-label"
              >
                {formatNs(val)}
              </text>
            </g>
          );
        })}

        {/* Vertical grid lines / X ticks */}
        {xTicks.map((n) => {
          const px = mapX(n);
          return (
            <g key={`x-${n}`}>
              <line
                x1={px}
                y1={PAD_TOP}
                x2={px}
                y2={HEIGHT - PAD_BOTTOM}
                stroke="#f0f1ee"
              />
              <text
                x={px}
                y={HEIGHT - PAD_BOTTOM + 16}
                textAnchor="middle"
                className="svg-axis-label"
              >
                {n}
              </text>
            </g>
          );
        })}

        {/* Axes */}
        <line
          x1={PAD_LEFT}
          y1={PAD_TOP}
          x2={PAD_LEFT}
          y2={HEIGHT - PAD_BOTTOM}
          stroke="#9ca3af"
        />
        <line
          x1={PAD_LEFT}
          y1={HEIGHT - PAD_BOTTOM}
          x2={WIDTH - PAD_RIGHT}
          y2={HEIGHT - PAD_BOTTOM}
          stroke="#9ca3af"
        />

        <text
          x={PAD_LEFT + plotW / 2}
          y={HEIGHT - 8}
          textAnchor="middle"
          className="svg-axis-title"
        >
          Input Size (N)
        </text>

        {/* Fitted curves (dashed) */}
        {fitCurveA.length >= 2 && (
          <polyline
            fill="none"
            stroke="#0f52ba"
            strokeOpacity="0.45"
            strokeWidth="2"
            strokeDasharray="5 4"
            points={toPolyline(fitCurveA)}
          />
        )}
        {fitCurveB.length >= 2 && (
          <polyline
            fill="none"
            stroke="#0d7a7f"
            strokeOpacity="0.45"
            strokeWidth="2"
            strokeDasharray="5 4"
            points={toPolyline(fitCurveB)}
          />
        )}

        {/* Observed series A */}
        {pointsA.length >= 2 && (
          <polyline
            fill="none"
            stroke="#0f52ba"
            strokeWidth="2.4"
            points={toPolyline(pointsA)}
          />
        )}
        {pointsA.map((p) => (
          <circle
            key={`a-${p.n}`}
            cx={mapX(p.n)}
            cy={mapY(p.y)}
            r="4.2"
            fill="#0f52ba"
            stroke="#ffffff"
            strokeWidth="1.5"
          >
            <title>{`${labelA} · N=${p.n}: ${formatNs(p.y)}`}</title>
          </circle>
        ))}

        {/* Observed series B */}
        {pointsB.length >= 2 && (
          <polyline
            fill="none"
            stroke="#0d7a7f"
            strokeWidth="2.4"
            points={toPolyline(pointsB)}
          />
        )}
        {pointsB.map((p) => (
          <rect
            key={`b-${p.n}`}
            x={mapX(p.n) - 3.8}
            y={mapY(p.y) - 3.8}
            width="7.6"
            height="7.6"
            rx="1.5"
            fill="#0d7a7f"
            stroke="#ffffff"
            strokeWidth="1.3"
          >
            <title>{`${labelB} · N=${p.n}: ${formatNs(p.y)}`}</title>
          </rect>
        ))}
      </svg>

      <div className="chart-legend">
        <span className="legend-item">
          <span className="legend-swatch swatch-a" />
          {labelA}:{" "}
          <strong>
            {srA.is_inconclusive ? "inconclusive" : srA.classification}
          </strong>
          {srA.best_fit?.r2 !== null && srA.best_fit?.r2 !== undefined
            ? ` (R²=${srA.best_fit.r2.toFixed(3)}, NRMSE=${srA.best_fit.nrmse.toFixed(3)})`
            : ""}
        </span>
        {srB && (
          <span className="legend-item">
            <span className="legend-swatch swatch-b" />
            {labelB}:{" "}
            <strong>
              {srB.is_inconclusive ? "inconclusive" : srB.classification}
            </strong>
            {srB.best_fit?.r2 !== null && srB.best_fit?.r2 !== undefined
              ? ` (R²=${srB.best_fit.r2.toFixed(3)}, NRMSE=${srB.best_fit.nrmse.toFixed(3)})`
              : ""}
          </span>
        )}
      </div>
    </div>
  );
};
