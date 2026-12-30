import React from "react";
import type { ComparisonEntry } from "../types/bench";

interface ComparisonForestChartProps {
  comparisons: ComparisonEntry[];
  aaNoiseFloor: number | null;
}

const WIDTH = 680;
const ROW_H = 30;
const PAD_LEFT = 152;
const PAD_RIGHT = 132;
const PAD_TOP = 26;
const PAD_BOTTOM = 38;

export const ComparisonForestChart: React.FC<ComparisonForestChartProps> = ({
  comparisons,
  aaNoiseFloor,
}) => {
  if (comparisons.length === 0) {
    return (
      <div className="empty-chart-box">
        No head-to-head comparison intervals recorded.
      </div>
    );
  }

  const floor = aaNoiseFloor ?? 0.05;
  const bandLo = Math.max(0.05, 1.0 - floor);
  const bandHi = 1.0 + floor;

  const ratios: number[] = [bandLo, bandHi, 1.0];
  for (const c of comparisons) {
    const r =
      c.ratio_a_over_b ??
      c.stats_a.median_ns / Math.max(c.stats_b.median_ns, 1e-12);
    if (Number.isFinite(r) && r > 0) ratios.push(r);
    if (c.ci_low_a_over_b && c.ci_low_a_over_b > 0) {
      ratios.push(c.ci_low_a_over_b);
    }
    if (c.ci_high_a_over_b && c.ci_high_a_over_b > 0) {
      ratios.push(c.ci_high_a_over_b);
    }
  }

  const minRatio = Math.min(...ratios) * 0.85;
  const maxRatio = Math.max(...ratios) * 1.15;
  const logMin = Math.log2(Math.max(0.01, minRatio));
  const logMax = Math.log2(Math.max(minRatio * 1.2, maxRatio));

  const plotW = WIDTH - PAD_LEFT - PAD_RIGHT;
  const height = PAD_TOP + comparisons.length * ROW_H + PAD_BOTTOM;

  const mapX = (ratio: number): number => {
    const safe = Math.max(0.01, ratio);
    const norm =
      (Math.log2(safe) - logMin) / Math.max(logMax - logMin, 1e-6);
    return PAD_LEFT + Math.max(0, Math.min(1, norm)) * plotW;
  };

  const xOne = mapX(1.0);
  const xBandLo = mapX(bandLo);
  const xBandHi = mapX(bandHi);

  const candidateTicks = [0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32];
  const visibleTicks = candidateTicks.filter(
    (t) => t >= minRatio * 0.9 && t <= maxRatio * 1.1,
  );
  if (!visibleTicks.includes(1)) visibleTicks.push(1);
  visibleTicks.sort((a, b) => a - b);

  return (
    <div className="chart-card" data-testid="comparison-forest-chart">
      <div className="chart-toolbar">
        <span className="chart-subtitle">
          A/B Runtime Ratio with 95% Bootstrap CI (values &lt; 1.0x favor A; &gt; 1.0x favor B)
        </span>
        <span className="noise-pill">
          A/A Noise Floor: ±{(floor * 100).toFixed(1)}%
        </span>
      </div>

      <svg
        viewBox={`0 0 ${WIDTH} ${height}`}
        className="svg-plot"
        role="img"
        aria-label="Head-to-head A/B ratio forest plot with 95% bootstrap confidence intervals and A/A noise floor band"
      >
        {/* Shaded A/A Noise Floor Band */}
        <rect
          x={xBandLo}
          y={PAD_TOP - 6}
          width={Math.max(2, xBandHi - xBandLo)}
          height={comparisons.length * ROW_H + 10}
          fill="#d97706"
          fillOpacity="0.14"
        />

        {/* Reference ticks */}
        {visibleTicks.map((tick) => {
          const px = mapX(tick);
          return (
            <g key={`tick-${tick}`}>
              <line
                x1={px}
                y1={PAD_TOP - 6}
                x2={px}
                y2={height - PAD_BOTTOM}
                stroke={tick === 1 ? "#6b7280" : "#e5e7eb"}
                strokeWidth={tick === 1 ? 1.5 : 1}
                strokeDasharray={tick === 1 ? undefined : "3 3"}
              />
              <text
                x={px}
                y={height - PAD_BOTTOM + 16}
                textAnchor="middle"
                className="svg-axis-label"
              >
                {tick}x
              </text>
            </g>
          );
        })}

        {/* Parity label */}
        <text
          x={xOne}
          y={14}
          textAnchor="middle"
          className="svg-axis-title"
        >
          1.0x Parity
        </text>

        {/* Rows */}
        {comparisons.map((c, idx) => {
          const cy = PAD_TOP + idx * ROW_H + ROW_H / 2;
          const ratio =
            c.ratio_a_over_b ??
            c.stats_a.median_ns / Math.max(c.stats_b.median_ns, 1e-12);
          const cx = mapX(ratio);
          const ciLo = c.ci_low_a_over_b;
          const ciHi = c.ci_high_a_over_b;
          const color =
            c.faster === "A"
              ? "#0f7b4f"
              : c.faster === "B"
                ? "#0d7a7f"
                : "#a15c07";

          const verdictText =
            c.faster === "A"
              ? `A ${c.speedup_a_over_b.toFixed(2)}x`
              : c.faster === "B"
                ? `B ${(1 / Math.max(c.speedup_a_over_b, 1e-12)).toFixed(2)}x`
                : "inconclusive";

          return (
            <g key={`${c.size}-${c.stratum}`}>
              {idx % 2 === 1 && (
                <rect
                  x={0}
                  y={cy - ROW_H / 2}
                  width={WIDTH}
                  height={ROW_H}
                  fill="#fafaf7"
                />
              )}
              <text
                x={8}
                y={cy + 4}
                className="svg-row-label"
              >
                {`N=${c.size} · ${c.stratum}`}
              </text>

              {ciLo !== null && ciHi !== null && (
                <g>
                  <line
                    x1={mapX(ciLo)}
                    y1={cy}
                    x2={mapX(ciHi)}
                    y2={cy}
                    stroke={color}
                    strokeWidth="2"
                  />
                  <line
                    x1={mapX(ciLo)}
                    y1={cy - 4}
                    x2={mapX(ciLo)}
                    y2={cy + 4}
                    stroke={color}
                    strokeWidth="2"
                  />
                  <line
                    x1={mapX(ciHi)}
                    y1={cy - 4}
                    x2={mapX(ciHi)}
                    y2={cy + 4}
                    stroke={color}
                    strokeWidth="2"
                  />
                </g>
              )}

              <circle cx={cx} cy={cy} r="4.5" fill={color}>
                <title>
                  {`N=${c.size} (${c.stratum}): A/B=${ratio.toFixed(3)}x${
                    ciLo !== null && ciHi !== null
                      ? ` [${ciLo.toFixed(3)}x..${ciHi.toFixed(3)}x]`
                      : ""
                  } — ${verdictText}`}
                </title>
              </circle>

              <text
                x={WIDTH - PAD_RIGHT + 10}
                y={cy + 4}
                className="svg-row-verdict"
                fill={color}
              >
                {`${ratio.toFixed(2)}x (${verdictText})`}
              </text>
            </g>
          );
        })}

        <text
          x={PAD_LEFT + plotW / 2}
          y={height - 6}
          textAnchor="middle"
          className="svg-axis-title"
        >
          Ratio A / B (log2 scale)
        </text>
      </svg>
    </div>
  );
};
