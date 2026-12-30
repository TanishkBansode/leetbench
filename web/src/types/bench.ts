export interface ManifestCounts {
  total: number;
  tier1: number;
  tier2: number;
  tier2_with_cases: number;
  tier3_templates: number;
  examples: number;
}

export interface DataManifest {
  schema_version: string;
  generated_at: string;
  counts: ManifestCounts;
  tier2_splits: Record<string, number>;
}

export interface ProblemIndexEntry {
  id: number;
  slug: string;
  title: string;
  difficulty: "Easy" | "Medium" | "Hard" | string;
  kind: string | null;
  tags: string[];
  lists: string[];
  method: string;
  param_names: string[];
  param_types: string[];
  return_type: string;
  prelude: string[];
  tier: "curated" | "dataset" | string;
  split: string | null;
  case_count: number | null;
  has_cases: boolean;
  supported: boolean;
  chunk: string;
}

export interface ProblemIndexFile {
  schema_version: string;
  problems: ProblemIndexEntry[];
}

export interface Tier1ProblemChunk {
  schema_version: string;
  tier: "curated";
  id: number;
  slug: string;
  title: string;
  difficulty: string;
  kind: string | null;
  tags: string[];
  lists: string[];
  method: string;
  param_names: string[];
  param_types: string[];
  return_type: string;
  prelude: string[];
  input_type: string;
  n_meaning: string;
  official_constraints: Record<string, unknown> | null;
  min_n: number;
  official_max_n: number | null;
  default_sizes: number[];
  strata: string[];
  recursive_prone: boolean;
  has_validate: boolean;
  has_compare_outputs: boolean;
  starter_code: string;
  standalone_config_py: string;
}

export interface Tier2Case {
  args: unknown[];
  expected: unknown;
  compare_kind: string;
}

export interface Tier2ParamSpec {
  name: string;
  type: string;
  min_elem?: number;
  max_elem?: number;
  min_len?: number;
  all_sorted?: boolean;
  [key: string]: unknown;
}

export interface Tier2Schema {
  param_specs: Tier2ParamSpec[];
  min_n: number;
  default_sizes: number[];
  [key: string]: unknown;
}

export interface Tier2ProblemChunk {
  schema_version: string;
  tier: "dataset";
  id: number;
  slug: string;
  title: string;
  difficulty: string;
  tags: string[];
  method: string;
  param_names: string[];
  param_types: string[];
  return_type: string;
  prelude: string[];
  split: string | null;
  supported: boolean;
  unsupported_reason: string | null;
  starter_code: string;
  entry_point: string;
  has_cases: boolean;
  total_case_count: number | null;
  cases: Tier2Case[];
  schema: Tier2Schema | null;
  strata: string[];
  standalone_config_py: string | null;
}

export interface TemplateEntry {
  name: string;
  description: string;
  method: string;
  param_names: string[];
  param_types: string[];
  return_type: string;
  prelude: string[];
  default_sizes: number[];
  strata: string[];
  input_type: string;
  starter_code: string;
  standalone_config_py: string;
}

export interface TemplatesIndexFile {
  schema_version: string;
  templates: TemplateEntry[];
}

export interface ExampleEntry {
  id: string;
  title: string;
  description: string;
  method: string;
  solution_a_name: string;
  solution_a_code: string;
  solution_b_name: string;
  solution_b_code: string;
  config_code: string;
}

export interface ExamplesIndexFile {
  schema_version: string;
  examples: ExampleEntry[];
}

export type ProblemChunk = Tier1ProblemChunk | Tier2ProblemChunk;

export type ProblemSourcePayload =
  | { kind: "tier1"; slug: string }
  | { kind: "tier2"; chunk: Tier2ProblemChunk }
  | { kind: "template"; name: string }
  | { kind: "custom"; configCode: string };

export interface BenchmarkOptions {
  method?: string | null;
  methodA?: string | null;
  methodB?: string | null;
  sizes?: number[] | null;
  strata?: string[] | null;
  samples: number;
  warmup: number;
  seed: number;
  timeoutS: number;
  recursionLimit?: number | null;
  profile: boolean;
  unordered: boolean;
}

export interface RunWorkerRequest {
  id: string;
  type: "run" | "compare";
  source: ProblemSourcePayload;
  solutionACode: string;
  solutionBCode?: string;
  options: BenchmarkOptions;
}

export type WorkerControlMessage =
  | { kind: "init"; pyodideBaseUrl: string; pythonZipUrl: string }
  | RunWorkerRequest;

export interface BrowserRuntimeTelemetry {
  tickNs: number;
  targetBatchNs: number;
  crossOriginIsolated: boolean;
  wasmHeapBytes: number;
}

export type WorkerErrorType =
  | "ConfigValidationError"
  | "SolutionDiscoveryError"
  | "DifferentialMismatchError"
  | "BenchmarkTimeoutError"
  | "BenchmarkRuntimeError";

export interface ProgressEvent {
  id: string;
  kind: "progress";
  stage: string;
  size?: number;
  stratum?: string;
  message: string;
  percent?: number;
}

export interface ReadyEvent {
  id: string;
  kind: "ready";
  pyodideVersion: string;
  wasmHeapBytes: number;
}

export interface ResultEvent {
  id: string;
  kind: "result";
  report: BenchmarkJsonReport;
  textReport: string;
  browserRuntime: BrowserRuntimeTelemetry;
}

export interface ErrorEventPayload {
  id: string;
  kind: "error";
  errorType: WorkerErrorType;
  message: string;
  tracebackText?: string;
  mismatch?: Record<string, unknown> | null;
  wasmHeapBytes?: number;
}

export type WorkerResponseMessage =
  | ReadyEvent
  | ProgressEvent
  | ResultEvent
  | ErrorEventPayload;

export interface SolutionInfo {
  file_path: string;
  class_name: string;
  method_name: string;
  param_names: string[];
  min_args: number;
  max_args: number | null;
  has_varargs: boolean;
  annotations: Record<string, string>;
}

export interface ConfigSummary {
  file_path: string;
  sizes: number[];
  strata: string[];
  samples: number;
  warmup: number;
  seed: number;
  timeout_s: number;
  has_validate: boolean;
  has_compare_outputs: boolean;
  input_type: string | null;
  sizes_explicit: boolean;
  config_ref: Record<string, unknown> | null;
  problem_id: number | null;
  problem_slug: string | null;
  official_constraints: Record<string, unknown> | null;
  tier: string | null;
  source: string | null;
}

export interface TimingStats {
  samples: number;
  median_ns: number;
  iqr_ns: number;
  q25_ns: number;
  q75_ns: number;
  min_ns: number;
  max_ns: number;
  p95_ns: number;
  raw_ns: number[];
  inner_reps: number;
}

export interface MemoryStats {
  measured: boolean;
  current_bytes: number;
  peak_bytes: number;
  note: string;
}

export interface OpcodeStats {
  measured: boolean;
  opcodes: number | null;
  run1_opcodes: number | null;
  run2_opcodes: number | null;
  agreed: boolean;
  note: string;
}

export interface SizeMeasurement {
  size: number;
  stratum: string;
  timing: TimingStats;
  memory: MemoryStats;
  opcodes: OpcodeStats | null;
}

export interface ModelFit {
  complexity: string;
  r2: number | null;
  nrmse: number;
  bic: number;
  a_coeff: number;
  b_coeff: number;
  valid: boolean;
}

export interface ScalingResult {
  stratum: string;
  classification: string;
  is_inconclusive: boolean;
  reason: string;
  sizes_used: number[];
  medians_ns: number[];
  best_fit: ModelFit | null;
  runner_up: ModelFit | null;
  candidates: ModelFit[];
  disclaimer: string;
  bootstrap_support: number | null;
  bootstrap_distribution: Record<string, number> | null;
}

export interface DiagnosticWarning {
  code: string;
  severity: string;
  line: number;
  col: number;
  symbol: string;
  message: string;
  explanation: string;
}

export interface ProfileHotspot {
  function: string;
  filename: string;
  line: number;
  ncalls: string;
  tottime_s: number;
  cumtime_s: number;
}

export interface ProfileResult {
  enabled: boolean;
  size: number | null;
  stratum: string | null;
  total_time_s: number;
  hotspots: ProfileHotspot[];
  error: string | null;
}

export interface DifferentialMismatch {
  size: number;
  stratum: string;
  case_index: number;
  seed: number;
  inputs_repr: string;
  output_a_repr: string;
  output_b_repr: string;
  reason: string;
}

export interface DifferentialCheckResult {
  passed: boolean;
  cases_checked: number;
  used_custom_comparator: boolean;
  used_validator: boolean;
  mismatch: DifferentialMismatch | null;
}

export interface ComparisonEntry {
  size: number;
  stratum: string;
  stats_a: TimingStats;
  stats_b: TimingStats;
  memory_a: MemoryStats;
  memory_b: MemoryStats;
  speedup_a_over_b: number;
  faster: "A" | "B" | "inconclusive" | string;
  statistically_meaningful: boolean;
  note: string;
  ratio_a_over_b: number | null;
  ci_low_a_over_b: number | null;
  ci_high_a_over_b: number | null;
  noise_floor: number | null;
  opcodes_a: OpcodeStats | null;
  opcodes_b: OpcodeStats | null;
}

export interface RunBenchmarkReport {
  schema_version: "1.0";
  report_type: "run";
  solution: SolutionInfo;
  config: ConfigSummary;
  validation_passed: boolean | null;
  cases_validated: number;
  measurements: SizeMeasurement[];
  scaling: ScalingResult[];
  diagnostics: DiagnosticWarning[];
  diagnostics_note: string;
  profile: ProfileResult;
  conclusions: string[];
  opcode_scaling: ScalingResult[];
  opcode_note: string;
}

export interface CompareBenchmarkReport {
  schema_version: "1.0";
  report_type: "compare";
  solution_a: SolutionInfo;
  solution_b: SolutionInfo;
  config: ConfigSummary;
  differential: DifferentialCheckResult;
  comparisons: ComparisonEntry[];
  scaling_a: ScalingResult[];
  scaling_b: ScalingResult[];
  diagnostics_a: DiagnosticWarning[];
  diagnostics_b: DiagnosticWarning[];
  diagnostics_note: string;
  profile_a: ProfileResult;
  profile_b: ProfileResult;
  overall_winner: "A" | "B" | "mixed" | "inconclusive" | string;
  overall_speedup: number | null;
  conclusions: string[];
  aa_noise_floor: number | null;
  opcode_scaling_a: ScalingResult[];
  opcode_scaling_b: ScalingResult[];
  opcode_note: string;
}

export type BenchmarkJsonReport = RunBenchmarkReport | CompareBenchmarkReport;
