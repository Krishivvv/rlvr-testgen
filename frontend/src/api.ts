// The server's data, typed loosely where it comes straight from a stored file:
// a field that is missing stays missing, and the UI says "unavailable".

export type StepState = "pending" | "running" | "completed" | "failed" | "skipped";

export interface Step {
  name: string;
  state: StepState;
  detail: string | null;
  elapsed_s: number | null;
}

export interface Job<R = unknown> {
  id: string;
  kind: "generate" | "coverage_gap";
  status: "running" | "completed" | "failed";
  elapsed_s: number;
  steps: Step[];
  result: R | null;
  error: string | null;
}

export interface Policy {
  id: string;
  label: string;
  name: string;
  state: string;
  detail: string;
  trained: boolean;
}

export interface Status {
  sandbox: { available: boolean; backend: string };
  model_server: { available: boolean; url: string; file: string | null };
  model: { label: string; build: string; short: string };
  default_policy: string;
  policies: Policy[];
  active_job: string | null;
}

export interface Component {
  name: string;
  raw: number;
  weight: number;
  weighted: number;
  evaluated: boolean;
  detail: string;
}

export interface Penalty {
  name: string;
  raw: number;
  coefficient: number;
  weighted: number;
  detail: string;
  triggered_by: string[];
}

export interface Outcome {
  id: string;
  operator: string;
  line: number | null;
  verdict: string;
}

export interface Mutation {
  score?: number;
  killed?: number;
  survived?: number;
  broken?: number;
  indeterminate?: number;
  scored?: number;
  total_generated?: number;
  reference_passed?: boolean;
  catalogue_version?: string;
  detail?: string;
  outcomes?: Outcome[];
}

export interface Reward {
  reward: number;
  components: Component[];
  penalties: Penalty[];
  short_circuit_stage: string | null;
  config_digest: string;
  config_name: string;
  provisional_weights: boolean;
  extraction_rule: string;
  measurement_failed: boolean;
  execution: {
    status?: string;
    collected?: number;
    passed?: number;
    failed?: number;
    errored?: number;
    detail?: string;
  };
  coverage: {
    branch_coverage?: number;
    statement_coverage?: number;
    covered_branches?: number;
    total_branches?: number;
    covered_statements?: number;
    total_statements?: number;
  };
  mutation: Mutation;
  timings_s: Record<string, number>;
  mutation_note: string;
  sandbox_backend: string;
  inventory: { detections?: string[]; test_function_count?: number; assertion_count?: number };
}

export interface MutantChange {
  id: string;
  operator: string;
  line: number | null;
  before: string;
  after: string;
}

export interface RunResult {
  function_name: string;
  function_code: string;
  generation: {
    text: string;
    prompt_tokens: number;
    completion_tokens: number;
    seconds: number;
    finish_reason: string;
    sample_seed?: number;
  };
  test_code: string;
  test_report?: TestRow[] | null;
  prompt?: string;
  policy?: string | null;
  reward: Reward;
  mutants: MutantChange[];
  model: { label: string; build: string; state: string };
}

export interface TestRow {
  name: string;
  outcome: string;
  message: string[];
}

export interface RecordedRun {
  recorded_at: string;
  commit: string | null;
  source: string;
  result: RunResult;
  steps: Step[];
}

export interface GapSuite {
  name: string;
  code: string;
  statement_coverage: number;
  branch_coverage: number;
  covered_branches: number;
  total_branches: number;
  covered_statements: number;
  total_statements: number;
  mutation: Mutation;
  coverage_seconds: number;
  mutation_seconds: number;
}

export interface GapData {
  catalogue_version: string;
  function: string;
  mutants: MutantChange[];
  suites: GapSuite[];
  sandbox_backend?: string;
}

export interface MetricCell {
  mean: number;
  std: number;
  seeds: number;
  per_seed: number[];
}

export interface SplitBlock {
  tasks: number;
  candidates: number;
  completion_tokens: number;
  measurement_failed: number;
  metrics: Record<string, MetricCell>;
}

export interface Interval {
  tasks: number;
  mean_difference: number;
  ci95_low: number;
  ci95_high: number;
}

export interface Curve {
  steps: number[];
  reward: number[];
  kl: number[];
  mutation: number[];
  measurement_failures: number;
  final_step: number;
}

export interface Comparison {
  runs: Record<string, string[]>;
  table: Record<string, Record<string, SplitBlock>>;
  comparisons: Record<string, Record<string, Record<string, Interval>>>;
  incidence: Record<string, Record<string, number>>;
  curves: Record<string, Curve[]>;
}

export interface AuditRow {
  run: string;
  kind: "evaluation" | "training";
  passed: boolean;
  records?: number;
  expected_records?: number;
  measurement_failures?: number;
  merged_from?: string[];
  sandboxes?: string[];
  duplicates?: number;
  summary_matches?: boolean;
  inconsistent_rewards?: number;
  final_step?: number;
  commit?: string;
  checks: Record<string, boolean>;
}

export interface RunListRow {
  run_id: string;
  baseline: string | null;
  reported_as: string | null;
  records: number | null;
  audit_passed: boolean | null;
  splits: string[];
}

export interface RunDetail {
  run_id: string;
  summary: {
    baseline?: string;
    eval_config_digest?: string;
    reward_config_digest?: string;
    prompt_digest?: string;
    samples_per_task?: number;
    pass_threshold?: number;
    decoding?: Record<string, unknown>;
    splits?: Record<
      string,
      {
        tasks: number;
        candidates: number;
        completion_tokens: number;
        measurement_failed: number;
        metrics: Record<string, { mean: number; std: number; n: number }>;
      }
    >;
  } | null;
  manifest: {
    created_at?: string;
    git_commit?: string;
    generator?: {
      backend?: string;
      model?: string;
      model_id?: string;
      model_sha256?: string;
      dtype?: string;
      adapters?: string[];
      adapters_sha256?: string[];
    };
    scoring_sessions?: { sandbox?: { backend?: string; degraded?: boolean; python?: string } }[];
    sandbox?: { backend?: string; degraded?: boolean };
    merged_from?: { directory: string }[];
  } | null;
  incidence: unknown;
  audit: AuditRow | null;
}

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch {
    throw new ApiError(0, "The local server is not responding.");
  }
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") message = body.detail;
      else if (Array.isArray(body.detail)) message = body.detail[0]?.msg ?? message;
    } catch {
      /* keep the generic message */
    }
    throw new ApiError(response.status, message);
  }
  return response.json() as Promise<T>;
}

const post = <T>(path: string, body?: unknown) =>
  request<T>(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });

export const api = {
  status: () => request<Status>("/api/status"),
  startRun: (source: string, function_name: string, policy: string | null, sample: number) =>
    post<Job<RunResult>>("/api/runs", { source, function_name, policy, sample }),
  startGap: () => post<Job<GapData>>("/api/coverage-gap/run"),
  job: <R>(id: string) => request<Job<R>>(`/api/runs/${id}`),
  comparison: () => request<Comparison>("/api/evidence/comparison"),
  gap: () => request<GapData>("/api/evidence/coverage-gap"),
  audit: () => request<AuditRow[]>("/api/evidence/audit"),
  ledger: () => request<{ markdown: string }>("/api/evidence/ledger"),
  recorded: () => request<RecordedRun>("/api/evidence/recorded-run"),
  runs: () => request<RunListRow[]>("/api/evidence/runs"),
  run: (id: string) => request<RunDetail>(`/api/evidence/runs/${encodeURIComponent(id)}`),
};
