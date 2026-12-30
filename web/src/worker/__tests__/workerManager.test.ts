import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type {
  ResultEvent,
  RunWorkerRequest,
  WorkerControlMessage,
  WorkerResponseMessage,
} from "../../types/bench";
import {
  BenchmarkWorkerError,
  MAX_WASM_HEAP_BYTES,
  WorkerManager,
  type WorkerLike,
} from "../workerManager";

class MockWorker implements WorkerLike {
  onmessage: ((event: MessageEvent<WorkerResponseMessage>) => void) | null = null;
  onerror: ((event: ErrorEvent) => void) | null = null;
  onmessageerror: ((event: MessageEvent) => void) | null = null;
  posted: WorkerControlMessage[] = [];
  terminated = false;

  postMessage(msg: WorkerControlMessage): void {
    this.posted.push(msg);
  }

  terminate(): void {
    this.terminated = true;
  }

  emitMessage(data: WorkerResponseMessage): void {
    this.onmessage?.({ data } as MessageEvent<WorkerResponseMessage>);
  }

  emitError(message: string): void {
    this.onerror?.({ message } as ErrorEvent);
  }
}

function makeSampleResult(id: string, wasmHeapBytes = 32_000_000): ResultEvent {
  return {
    id,
    kind: "result",
    textReport: "1. Overview\n",
    browserRuntime: {
      tickNs: 100_000,
      targetBatchNs: 5_000_000,
      crossOriginIsolated: false,
      wasmHeapBytes,
    },
    report: {
      schema_version: "1.0",
      report_type: "run",
      solution: {
        file_path: "solution.py",
        class_name: "Solution",
        method_name: "twoSum",
        param_names: ["nums", "target"],
        min_args: 2,
        max_args: 2,
        has_varargs: false,
        annotations: {},
      },
      config: {
        file_path: "<preset:two-sum>",
        sizes: [25, 65],
        strata: ["random"],
        samples: 5,
        warmup: 1,
        seed: 42,
        timeout_s: 2,
        has_validate: true,
        has_compare_outputs: false,
        input_type: "integer_list_and_target",
        sizes_explicit: true,
        config_ref: null,
        problem_id: 1,
        problem_slug: "two-sum",
        official_constraints: null,
        tier: "curated",
        source: null,
      },
      validation_passed: true,
      cases_validated: 6,
      measurements: [],
      scaling: [],
      diagnostics: [],
      diagnostics_note: "",
      profile: {
        enabled: false,
        size: null,
        stratum: null,
        total_time_s: 0,
        hotspots: [],
        error: null,
      },
      conclusions: [],
      opcode_scaling: [],
      opcode_note: "",
    },
  };
}

async function flushMicrotasks(): Promise<void> {
  await Promise.resolve();
  await Promise.resolve();
  await Promise.resolve();
}

const basePayload: Omit<RunWorkerRequest, "id" | "type"> = {
  source: { kind: "tier1", slug: "two-sum" },
  solutionACode: "class Solution:\n    def twoSum(self, nums, target): return [0, 1]\n",
  options: {
    samples: 5,
    warmup: 1,
    seed: 42,
    timeoutS: 1,
    profile: false,
    unordered: false,
  },
};

describe("WorkerManager lifecycle, watchdog, & recycling", () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("does not arm watchdog during initial Pyodide boot", async () => {
    const workers: MockWorker[] = [];
    const manager = new WorkerManager({
      createWorker: () => {
        const w = new MockWorker();
        workers.push(w);
        return w;
      },
      pyodideBaseUrl: "http://localhost/pyodide/",
      pythonZipUrl: "http://localhost/python/leetbench_web.zip",
    });

    const runPromise = manager.run(basePayload);

    // Boot takes 25s even though timeoutS is 1s -> must NOT time out during boot!
    await vi.advanceTimersByTimeAsync(25_000);
    expect(workers).toHaveLength(1);
    expect(workers[0].terminated).toBe(false);

    workers[0].emitMessage({
      id: "",
      kind: "ready",
      pyodideVersion: "0.27.8",
      wasmHeapBytes: 16_000_000,
    });
    await flushMicrotasks();

    const req = workers[0].posted[1] as RunWorkerRequest;
    expect(req.type).toBe("run");
    workers[0].emitMessage(makeSampleResult(req.id));

    const res = await runPromise;
    expect(res.kind).toBe("result");
  });

  it("terminates worker on timeout and cites last progress stage/size/stratum", async () => {
    const workers: MockWorker[] = [];
    const manager = new WorkerManager({
      createWorker: () => {
        const w = new MockWorker();
        workers.push(w);
        return w;
      },
      pyodideBaseUrl: "http://localhost/pyodide/",
      pythonZipUrl: "http://localhost/python/leetbench_web.zip",
    });

    const runPromise = manager.run(basePayload);
    const caught = runPromise.catch((err) => err);

    workers[0].emitMessage({
      id: "",
      kind: "ready",
      pyodideVersion: "0.27.8",
      wasmHeapBytes: 16_000_000,
    });
    await flushMicrotasks();

    const req = workers[0].posted[1] as RunWorkerRequest;
    workers[0].emitMessage({
      id: req.id,
      kind: "progress",
      stage: "measure",
      size: 1000,
      stratum: "adversarial",
      message: "Measuring...",
    });

    // Advance past 1s timeout without further progress
    await vi.advanceTimersByTimeAsync(1100);

    const err = await caught;
    expect(err).toBeInstanceOf(BenchmarkWorkerError);
    expect((err as BenchmarkWorkerError).errorType).toBe("BenchmarkTimeoutError");
    expect((err as BenchmarkWorkerError).message).toContain("stage=measure");
    expect((err as BenchmarkWorkerError).message).toContain("size=1000");
    expect((err as BenchmarkWorkerError).message).toContain("stratum=adversarial");
    expect(workers[0].terminated).toBe(true);

    // Next run spawns a fresh worker cleanly
    const nextRun = manager.run(basePayload);
    expect(workers).toHaveLength(2);
    workers[1].emitMessage({
      id: "",
      kind: "ready",
      pyodideVersion: "0.27.8",
      wasmHeapBytes: 16_000_000,
    });
    await flushMicrotasks();
    const req2 = workers[1].posted[1] as RunWorkerRequest;
    workers[1].emitMessage(makeSampleResult(req2.id));
    await expect(nextRun).resolves.toMatchObject({ kind: "result" });
  });

  it("resets per-phase watchdog on progress and enforces overall cap", async () => {
    const workers: MockWorker[] = [];
    const manager = new WorkerManager({
      createWorker: () => {
        const w = new MockWorker();
        workers.push(w);
        return w;
      },
      pyodideBaseUrl: "http://localhost/pyodide/",
      pythonZipUrl: "http://localhost/python/leetbench_web.zip",
    });

    const runPromise = manager.run(basePayload);
    const caught = runPromise.catch((err) => err);
    workers[0].emitMessage({
      id: "",
      kind: "ready",
      pyodideVersion: "0.27.8",
      wasmHeapBytes: 16_000_000,
    });
    await flushMicrotasks();

    const req = workers[0].posted[1] as RunWorkerRequest;

    // Progress at 800ms keeps run alive past 1000ms
    await vi.advanceTimersByTimeAsync(800);
    workers[0].emitMessage({
      id: req.id,
      kind: "progress",
      stage: "measure",
      size: 250,
      stratum: "random",
      message: "Still working",
    });
    await vi.advanceTimersByTimeAsync(800);
    expect(workers[0].terminated).toBe(false);

    // Continuous progress every 800ms hits overall cap (max(1000*6, 16000) = 16000ms)
    for (let i = 0; i < 20; i++) {
      if (workers[0].terminated) break;
      workers[0].emitMessage({
        id: req.id,
        kind: "progress",
        stage: "measure",
        size: 250,
        stratum: "random",
        message: "Looping",
      });
      await vi.advanceTimersByTimeAsync(800);
    }

    const err = await caught;
    expect(err).toBeInstanceOf(BenchmarkWorkerError);
    expect((err as BenchmarkWorkerError).errorType).toBe("BenchmarkTimeoutError");
    expect(workers[0].terminated).toBe(true);
  });

  it("supports immediate cancel() and crash recovery on worker.onerror", async () => {
    const workers: MockWorker[] = [];
    const manager = new WorkerManager({
      createWorker: () => {
        const w = new MockWorker();
        workers.push(w);
        return w;
      },
      pyodideBaseUrl: "http://localhost/pyodide/",
      pythonZipUrl: "http://localhost/python/leetbench_web.zip",
    });

    const p1 = manager.run(basePayload);
    const c1 = p1.catch((e) => e);
    workers[0].emitMessage({
      id: "",
      kind: "ready",
      pyodideVersion: "0.27.8",
      wasmHeapBytes: 16_000_000,
    });
    await flushMicrotasks();
    manager.cancel();

    const err1 = await c1;
    expect(err1).toBeInstanceOf(BenchmarkWorkerError);
    expect((err1 as BenchmarkWorkerError).cancelled).toBe(true);
    expect(workers[0].terminated).toBe(true);

    // Crash recovery
    const p2 = manager.run(basePayload);
    const c2 = p2.catch((e) => e);
    workers[1].emitMessage({
      id: "",
      kind: "ready",
      pyodideVersion: "0.27.8",
      wasmHeapBytes: 16_000_000,
    });
    await flushMicrotasks();
    workers[1].emitError("WASM memory out of bounds");

    const err2 = await c2;
    expect(err2).toBeInstanceOf(BenchmarkWorkerError);
    expect((err2 as BenchmarkWorkerError).errorType).toBe("BenchmarkRuntimeError");
    expect(workers[1].terminated).toBe(true);
  });

  it("recycles worker after 8 runs or when wasmHeapBytes > 256MB", async () => {
    const workers: MockWorker[] = [];
    const manager = new WorkerManager({
      createWorker: () => {
        const w = new MockWorker();
        workers.push(w);
        return w;
      },
      pyodideBaseUrl: "http://localhost/pyodide/",
      pythonZipUrl: "http://localhost/python/leetbench_web.zip",
    });

    // 8 consecutive runs on worker[0] -> recycles on 8th completion
    for (let i = 0; i < 8; i++) {
      const p = manager.run(basePayload);
      if (i === 0) {
        workers[0].emitMessage({
          id: "",
          kind: "ready",
          pyodideVersion: "0.27.8",
          wasmHeapBytes: 20_000_000,
        });
      }
      await flushMicrotasks();
      const req = workers[0].posted[workers[0].posted.length - 1] as RunWorkerRequest;
      workers[0].emitMessage(makeSampleResult(req.id, 30_000_000));
      await p;
    }
    expect(workers[0].terminated).toBe(true);
    expect(manager.getStatus().recycleCount).toBe(1);

    // 9th run spawns worker[1]; exceeding 256MB recycles immediately
    const p9 = manager.run(basePayload);
    workers[1].emitMessage({
      id: "",
      kind: "ready",
      pyodideVersion: "0.27.8",
      wasmHeapBytes: 20_000_000,
    });
    await flushMicrotasks();
    const req9 = workers[1].posted[1] as RunWorkerRequest;
    workers[1].emitMessage(makeSampleResult(req9.id, MAX_WASM_HEAP_BYTES + 1024));
    await p9;

    expect(workers[1].terminated).toBe(true);
    expect(manager.getStatus().recycleCount).toBe(2);
  });
});
