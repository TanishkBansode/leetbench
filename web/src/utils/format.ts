import type { ModelFit, SolutionInfo } from "../types/bench";

export function formatNs(ns: number): string {
  if (!Number.isFinite(ns)) return String(ns);
  const abs = Math.abs(ns);
  if (abs < 1_000) return `${ns.toFixed(1)} ns`;
  if (abs < 1_000_000) return `${(ns / 1_000).toFixed(2)} µs`;
  if (abs < 1_000_000_000) return `${(ns / 1_000_000).toFixed(2)} ms`;
  return `${(ns / 1_000_000_000).toFixed(3)} s`;
}

export function formatBytesCompact(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return "0 B";
  if (bytes < 1024) return `${Math.round(bytes)} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(2)} KiB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
}

export function formatSignature(sol: SolutionInfo): string {
  const params = sol.param_names.join(", ");
  const ret = sol.annotations?.return ? ` -> ${sol.annotations.return}` : "";
  return `${sol.class_name}.${sol.method_name}(${params})${ret}`;
}

export function evalComplexityBasis(complexity: string, n: number): number {
  const x = Math.max(1, n);
  switch (complexity) {
    case "O(1)":
      return 1;
    case "O(log N)":
      return Math.log2(x);
    case "O(sqrt N)":
      return Math.sqrt(x);
    case "O(N)":
      return x;
    case "O(N log N)":
      return x * Math.log2(x);
    case "O(N log^2 N)": {
      const l = Math.log2(x);
      return x * l * l;
    }
    case "O(N sqrt N)":
      return x * Math.sqrt(x);
    case "O(N^2)":
      return x * x;
    case "O(N^3)":
      return x * x * x;
    case "O(2^N)":
      return Math.pow(2, Math.min(x, 60));
    case "O(N*2^N)":
      return x * Math.pow(2, Math.min(x, 60));
    default:
      return x;
  }
}

export function predictModelValue(fit: ModelFit, n: number): number {
  if (!fit.valid) return NaN;
  if (fit.complexity === "O(1)") {
    return Math.max(0, fit.b_coeff);
  }
  return Math.max(0, fit.a_coeff * evalComplexityBasis(fit.complexity, n) + fit.b_coeff);
}
