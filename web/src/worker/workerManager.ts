import { getPyodideBaseUrl, getPythonZipUrl } from "../data/dataClient";
import type {
  ProgressEvent,
  ResultEvent,
  RunWorkerRequest,
  WorkerControlMessage,
  WorkerErrorType,
  WorkerResponseMessage,
} from "../types/bench";

export const MAX_RUNS_PER_WORKER = 8;
export const MAX_WASM_HEAP_BYTES = 268_435_456; // 256 MB

export interface WorkerLike {
  postMessage: (message: WorkerControlMessage) => void;
  terminate: () => void;
  onmessage: ((event: MessageEvent<WorkerResponseMessage>) => void) | null;
  onerror: ((event: ErrorEvent) => void) | null;
  onmessageerror: ((event: MessageEvent) => void) | null;
}

export class BenchmarkWorkerError extends Error {
  readonly errorType: WorkerErrorType;
  readonly tracebackText?: string;
  readonly mismatch?: Record<string, unknown> | null;
  readonly lastProgress?: ProgressEvent | null;
  readonly cancelled: boolean;

  constructor(
    errorType: WorkerErrorType,
    message: string,
    options?: {
      tracebackText?: string;
      mismatch?: Record<string, unknown> | null;
      lastProgress?: ProgressEvent | null;
      cancelled?: boolean;
    },
  ) {
    super(message);
    this.name = errorType;
    this.errorType = errorType;
    this.tracebackText = options?.tracebackText;
    this.mismatch = options?.mismatch ?? null;
    this.lastProgress = options?.lastProgress ?? null;
    this.cancelled = Boolean(options?.cancelled);
  }
}

export interface WorkerStatusSnapshot {
  state: "idle" | "booting" | "ready" | "running";
  pyodideVersion: string | null;
  completedRunsSinceBoot: number;
  lastWasmHeapBytes: number;
  recycleCount: number;
}

export interface WorkerManagerOptions {
  createWorker?: () => WorkerLike;
  pyodideBaseUrl?: string;
  pythonZipUrl?: string;
  maxRunsPerWorker?: number;
  maxWasmHeapBytes?: number;
}

function defaultCreateWorker(): WorkerLike {
  return new Worker(new URL("./pyWorker.ts", import.meta.url), {
    type: "module",
  }) as unknown as WorkerLike;
}

function formatProgressAttribution(progress: ProgressEvent | null): string {
  if (!progress) return "no stage reported yet";
  const parts: string[] = [`stage=${progress.stage}`];
  if (progress.size !== undefined) parts.push(`size=${progress.size}`);
  if (progress.stratum) parts.push(`stratum=${progress.stratum}`);
  return parts.join(", ");
}

interface PendingRun {
  req: RunWorkerRequest;
  resolve: (result: ResultEvent) => void;
  reject: (err: BenchmarkWorkerError) => void;
  onProgress?: (ev: ProgressEvent) => void;
  lastProgress: ProgressEvent | null;
  phaseTimer: ReturnType<typeof setTimeout> | null;
  overallTimer: ReturnType<typeof setTimeout> | null;
  timeoutMs: number;
}

export class WorkerManager {
  private readonly createWorkerFn: () => WorkerLike;
  private readonly pyodideBaseUrlProvider: () => string;
  private readonly pythonZipUrlProvider: () => string;
  private readonly maxRunsPerWorker: number;
  private readonly maxWasmHeapBytes: number;

  private worker: WorkerLike | null = null;
  private readyPromise: Promise<void> | null = null;
  private resolveReady: (() => void) | null = null;
  private rejectReady: ((err: Error) => void) | null = null;
  private isReady = false;

  private activeRun: PendingRun | null = null;
  private pendingDispatchCount = 0;
  private cancelEpoch = 0;
  private requestCounter = 0;

  private pyodideVersion: string | null = null;
  private completedRunsSinceBoot = 0;
  private lastWasmHeapBytes = 0;
  private recycleCount = 0;

  constructor(options?: WorkerManagerOptions) {
    this.createWorkerFn = options?.createWorker ?? defaultCreateWorker;
    this.pyodideBaseUrlProvider = options?.pyodideBaseUrl
      ? () => options.pyodideBaseUrl!
      : () => getPyodideBaseUrl();
    this.pythonZipUrlProvider = options?.pythonZipUrl
      ? () => options.pythonZipUrl!
      : () => getPythonZipUrl();
    this.maxRunsPerWorker = options?.maxRunsPerWorker ?? MAX_RUNS_PER_WORKER;
    this.maxWasmHeapBytes = options?.maxWasmHeapBytes ?? MAX_WASM_HEAP_BYTES;
  }

  getStatus(): WorkerStatusSnapshot {
    let state: WorkerStatusSnapshot["state"] = "idle";
    if (this.activeRun) state = "running";
    else if (this.isReady) state = "ready";
    else if (this.readyPromise) state = "booting";
    return {
      state,
      pyodideVersion: this.pyodideVersion,
      completedRunsSinceBoot: this.completedRunsSinceBoot,
      lastWasmHeapBytes: this.lastWasmHeapBytes,
      recycleCount: this.recycleCount,
    };
  }

  async ensureReady(): Promise<void> {
    if (this.isReady && this.worker) {
      return;
    }
    if (this.readyPromise) {
      return this.readyPromise;
    }

    const worker = this.createWorkerFn();
    this.worker = worker;
    this.isReady = false;
    this.completedRunsSinceBoot = 0;
    this.lastWasmHeapBytes = 0;

    this.readyPromise = new Promise<void>((resolve, reject) => {
      this.resolveReady = resolve;
      this.rejectReady = reject;
    });

    worker.onmessage = (event) => {
      this.handleWorkerMessage(event.data);
    };
    worker.onerror = (event) => {
      const detail =
        event?.message ||
        (event?.error instanceof Error ? event.error.message : "Uncaught worker error");
      this.handleWorkerCrash(`Worker crashed: ${detail}`);
    };
    worker.onmessageerror = () => {
      this.handleWorkerCrash("Worker failed to deserialize message");
    };

    // IMPORTANT: Do NOT arm execution watchdog during initial Pyodide download/init.
    worker.postMessage({
      kind: "init",
      pyodideBaseUrl: this.pyodideBaseUrlProvider(),
      pythonZipUrl: this.pythonZipUrlProvider(),
    });

    return this.readyPromise;
  }

  async run(
    payload: Omit<RunWorkerRequest, "id" | "type">,
    onProgress?: (ev: ProgressEvent) => void,
  ): Promise<ResultEvent> {
    return this.dispatch(
      {
        ...payload,
        id: this.nextRequestId("run"),
        type: "run",
      },
      onProgress,
    );
  }

  async compare(
    payload: Omit<RunWorkerRequest, "id" | "type">,
    onProgress?: (ev: ProgressEvent) => void,
  ): Promise<ResultEvent> {
    return this.dispatch(
      {
        ...payload,
        id: this.nextRequestId("cmp"),
        type: "compare",
      },
      onProgress,
    );
  }

  cancel(): void {
    this.cancelEpoch += 1;
    const pending = this.activeRun;
    const progressAttr = formatProgressAttribution(pending?.lastProgress ?? null);
    this.clearTimers(pending);
    this.activeRun = null;

    if (this.rejectReady) {
      this.rejectReady(
        new BenchmarkWorkerError(
          "BenchmarkTimeoutError",
          "Pyodide initialization cancelled by user.",
          { cancelled: true },
        ),
      );
    }

    this.terminateWorker(true);

    if (pending) {
      pending.reject(
        new BenchmarkWorkerError(
          "BenchmarkTimeoutError",
          `Benchmark cancelled by user (${progressAttr}).`,
          {
            lastProgress: pending.lastProgress,
            cancelled: true,
          },
        ),
      );
    }
  }

  dispose(): void {
    this.clearTimers(this.activeRun);
    this.activeRun = null;
    this.terminateWorker(false);
  }

  private nextRequestId(prefix: string): string {
    this.requestCounter += 1;
    return `${prefix}-${Date.now()}-${this.requestCounter}`;
  }

  private async dispatch(
    req: RunWorkerRequest,
    onProgress?: (ev: ProgressEvent) => void,
  ): Promise<ResultEvent> {
    if (this.activeRun || this.pendingDispatchCount > 0) {
      throw new BenchmarkWorkerError(
        "BenchmarkRuntimeError",
        "Another benchmark run is already in progress.",
      );
    }

    const startCancelEpoch = this.cancelEpoch;
    this.pendingDispatchCount += 1;
    try {
      await this.ensureReady();
    } finally {
      this.pendingDispatchCount -= 1;
    }

    if (this.cancelEpoch !== startCancelEpoch) {
      throw new BenchmarkWorkerError(
        "BenchmarkTimeoutError",
        "Benchmark cancelled by user.",
        { cancelled: true },
      );
    }

    if (!this.worker || !this.isReady) {
      throw new BenchmarkWorkerError(
        "BenchmarkRuntimeError",
        "Worker could not be initialized.",
      );
    }

    const timeoutS = Number.isFinite(req.options.timeoutS) && req.options.timeoutS > 0
      ? req.options.timeoutS
      : 10;
    const timeoutMs = Math.max(100, Math.round(timeoutS * 1000));
    const overallCapMs = Math.max(timeoutMs * 6, timeoutMs + 15_000);

    return new Promise<ResultEvent>((resolve, reject) => {
      const pending: PendingRun = {
        req,
        resolve,
        reject,
        onProgress,
        lastProgress: null,
        phaseTimer: null,
        overallTimer: null,
        timeoutMs,
      };
      this.activeRun = pending;

      // Start post-ready watchdog ONLY now that request is dispatched.
      this.resetPhaseTimer(pending);
      pending.overallTimer = setTimeout(() => {
        this.handleTimeout(
          pending,
          `Overall benchmark time cap (${(overallCapMs / 1000).toFixed(1)}s) exceeded`,
        );
      }, overallCapMs);

      try {
        this.worker!.postMessage(req);
      } catch (err) {
        this.clearTimers(pending);
        this.activeRun = null;
        this.terminateWorker(true);
        reject(
          new BenchmarkWorkerError(
            "BenchmarkRuntimeError",
            err instanceof Error
              ? `Failed to post message to worker: ${err.message}`
              : `Failed to post message to worker: ${String(err)}`,
          ),
        );
      }
    });
  }

  private resetPhaseTimer(pending: PendingRun): void {
    if (pending.phaseTimer !== null) {
      clearTimeout(pending.phaseTimer);
    }
    pending.phaseTimer = setTimeout(() => {
      this.handleTimeout(
        pending,
        `Benchmark timed out after ${pending.req.options.timeoutS}s without progress`,
      );
    }, pending.timeoutMs);
  }

  private clearTimers(pending: PendingRun | null): void {
    if (!pending) return;
    if (pending.phaseTimer !== null) {
      clearTimeout(pending.phaseTimer);
      pending.phaseTimer = null;
    }
    if (pending.overallTimer !== null) {
      clearTimeout(pending.overallTimer);
      pending.overallTimer = null;
    }
  }

  private handleTimeout(pending: PendingRun, reason: string): void {
    if (this.activeRun !== pending) return;
    const lastProgress = pending.lastProgress;
    const progressAttr = formatProgressAttribution(lastProgress);
    this.clearTimers(pending);
    this.activeRun = null;
    this.terminateWorker(true);

    pending.reject(
      new BenchmarkWorkerError(
        "BenchmarkTimeoutError",
        `${reason} (${progressAttr}). Worker was terminated cleanly.`,
        { lastProgress },
      ),
    );
  }

  private handleWorkerCrash(message: string): void {
    const pending = this.activeRun;
    const lastProgress = pending?.lastProgress ?? null;
    this.clearTimers(pending);
    this.activeRun = null;

    if (this.rejectReady) {
      this.rejectReady(
        new BenchmarkWorkerError("BenchmarkRuntimeError", message, {
          lastProgress,
        }),
      );
    }

    this.terminateWorker(true);

    if (pending) {
      const progressAttr = formatProgressAttribution(lastProgress);
      pending.reject(
        new BenchmarkWorkerError(
          "BenchmarkRuntimeError",
          `${message} (${progressAttr}).`,
          { lastProgress },
        ),
      );
    }
  }

  private handleWorkerMessage(msg: WorkerResponseMessage): void {
    if (!msg || typeof msg !== "object") return;

    if (msg.kind === "ready") {
      this.isReady = true;
      this.pyodideVersion = msg.pyodideVersion;
      if (typeof msg.wasmHeapBytes === "number" && msg.wasmHeapBytes > 0) {
        this.lastWasmHeapBytes = msg.wasmHeapBytes;
      }
      if (this.resolveReady) {
        const resolve = this.resolveReady;
        this.resolveReady = null;
        this.rejectReady = null;
        resolve();
      }
      return;
    }

    // Init-stage error before any activeRun
    if (!this.activeRun && msg.kind === "error" && msg.id === "") {
      const err = new BenchmarkWorkerError(msg.errorType, msg.message, {
        tracebackText: msg.tracebackText,
        mismatch: msg.mismatch,
      });
      if (this.rejectReady) {
        const reject = this.rejectReady;
        this.resolveReady = null;
        this.rejectReady = null;
        reject(err);
      }
      this.terminateWorker(true);
      return;
    }

    const pending = this.activeRun;
    if (!pending || (msg.id && msg.id !== pending.req.id)) {
      return;
    }

    if (msg.kind === "progress") {
      pending.lastProgress = msg;
      this.resetPhaseTimer(pending);
      pending.onProgress?.(msg);
      return;
    }

    if (msg.kind === "result") {
      this.clearTimers(pending);
      this.activeRun = null;
      this.completedRunsSinceBoot += 1;
      if (msg.browserRuntime?.wasmHeapBytes > 0) {
        this.lastWasmHeapBytes = msg.browserRuntime.wasmHeapBytes;
      }
      this.maybeRecycleWorker();
      pending.resolve(msg);
      return;
    }

    if (msg.kind === "error") {
      this.clearTimers(pending);
      this.activeRun = null;
      this.completedRunsSinceBoot += 1;
      if (typeof msg.wasmHeapBytes === "number" && msg.wasmHeapBytes > 0) {
        this.lastWasmHeapBytes = msg.wasmHeapBytes;
      }
      this.maybeRecycleWorker();
      pending.reject(
        new BenchmarkWorkerError(msg.errorType, msg.message, {
          tracebackText: msg.tracebackText,
          mismatch: msg.mismatch,
          lastProgress: pending.lastProgress,
        }),
      );
    }
  }

  private maybeRecycleWorker(): void {
    if (
      this.completedRunsSinceBoot >= this.maxRunsPerWorker ||
      this.lastWasmHeapBytes > this.maxWasmHeapBytes
    ) {
      this.terminateWorker(true);
    }
  }

  private terminateWorker(countAsRecycle: boolean): void {
    if (this.worker) {
      this.worker.onmessage = null;
      this.worker.onerror = null;
      this.worker.onmessageerror = null;
      try {
        this.worker.terminate();
      } catch {
        // ignore termination errors
      }
      this.worker = null;
      if (countAsRecycle) {
        this.recycleCount += 1;
      }
    }
    this.isReady = false;
    this.readyPromise = null;
    this.resolveReady = null;
    this.rejectReady = null;
    this.completedRunsSinceBoot = 0;
  }
}

export const workerManager = new WorkerManager();
