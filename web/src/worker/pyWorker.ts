/// <reference lib="webworker" />

import type {
  ProgressEvent,
  RunWorkerRequest,
  WorkerControlMessage,
  WorkerResponseMessage,
} from "../types/bench";

interface PyProxyLike {
  get?: (key: string) => unknown;
  copy?: () => unknown;
  destroy?: () => void;
  [key: string]: unknown;
}

interface PyodideInstance {
  version?: string;
  _module?: {
    HEAP8?: {
      byteLength?: number;
    };
  };
  unpackArchive: (
    buffer: ArrayBuffer | Uint8Array,
    format: string,
    options?: { extractDir?: string },
  ) => void;
  runPython: (code: string) => unknown;
  pyimport: (name: string) => PyProxyLike;
}

let pyodideInstance: PyodideInstance | null = null;
let runnerModuleProxy: PyProxyLike | null = null;
let runBenchmarkFn: ((payloadJson: string, cb: (ev: unknown) => void) => string) | null = null;
let compareSolutionsFn: ((payloadJson: string, cb: (ev: unknown) => void) => string) | null = null;
let initPromise: Promise<void> | null = null;

function destroyProxyQuietly(proxy: unknown): void {
  if (
    proxy != null &&
    (typeof proxy === "object" || typeof proxy === "function") &&
    typeof (proxy as PyProxyLike).destroy === "function"
  ) {
    try {
      (proxy as PyProxyLike).destroy!();
    } catch {
      // ignore proxy destruction errors
    }
  }
}

function detachBorrowedProxy(proxy: unknown): {
  value: unknown;
  copied: boolean;
} {
  if (
    proxy != null &&
    (typeof proxy === "object" || typeof proxy === "function") &&
    typeof (proxy as PyProxyLike).copy === "function"
  ) {
    const copied = (proxy as PyProxyLike).copy!();
    destroyProxyQuietly(proxy);
    return { value: copied, copied: true };
  }
  return { value: proxy, copied: false };
}

function readWasmHeapBytes(pyodide: PyodideInstance | null): number {
  try {
    const len = pyodide?._module?.HEAP8?.byteLength;
    return typeof len === "number" && Number.isFinite(len) ? len : 0;
  } catch {
    return 0;
  }
}

function readProxyField(proxy: unknown, key: string): unknown {
  if (proxy == null || typeof proxy !== "object") return undefined;
  const p = proxy as PyProxyLike;
  if (typeof p.get === "function") {
    return p.get(key);
  }
  return p[key];
}

function postWorkerMessage(msg: WorkerResponseMessage): void {
  self.postMessage(msg);
}

async function handleInit(pyodideBaseUrl: string, pythonZipUrl: string): Promise<void> {
  if (pyodideInstance) {
    postWorkerMessage({
      id: "",
      kind: "ready",
      pyodideVersion: String(pyodideInstance.version ?? "unknown"),
      wasmHeapBytes: readWasmHeapBytes(pyodideInstance),
    });
    return;
  }

  const normalizedBase = pyodideBaseUrl.endsWith("/")
    ? pyodideBaseUrl
    : `${pyodideBaseUrl}/`;

  const mod = (await import(
    /* @vite-ignore */ `${normalizedBase}pyodide.mjs`
  )) as {
    loadPyodide: (opts: { indexURL: string }) => Promise<PyodideInstance>;
    version?: string;
  };

  const pyodide = await mod.loadPyodide({ indexURL: normalizedBase });

  const zipResp = await fetch(pythonZipUrl);
  if (!zipResp.ok) {
    throw new Error(
      `Failed to fetch Python runtime bundle (${zipResp.status} ${zipResp.statusText})`,
    );
  }
  const zipBuf = await zipResp.arrayBuffer();
  pyodide.unpackArchive(zipBuf, "zip", { extractDir: "/lib/leetbench_pkg" });

  pyodide.runPython(`
import sys
if "/lib/leetbench_pkg" not in sys.path:
    sys.path.insert(0, "/lib/leetbench_pkg")
import leetbench.browser_runner
`);

  const runnerMod = pyodide.pyimport("leetbench.browser_runner");
  let runDetached: { value: unknown; copied: boolean } | null = null;
  let cmpDetached: { value: unknown; copied: boolean } | null = null;
  try {
    const rawRunProxy =
      typeof runnerMod.get === "function"
        ? runnerMod.get("run_browser_benchmark")
        : runnerMod.run_browser_benchmark;
    const rawCmpProxy =
      typeof runnerMod.get === "function"
        ? runnerMod.get("compare_browser_solutions")
        : runnerMod.compare_browser_solutions;

    runDetached = detachBorrowedProxy(rawRunProxy);
    cmpDetached = detachBorrowedProxy(rawCmpProxy);

    if (
      typeof runDetached.value !== "function" ||
      typeof cmpDetached.value !== "function"
    ) {
      throw new Error("leetbench.browser_runner did not export expected entrypoints");
    }

    if (runnerModuleProxy) {
      destroyProxyQuietly(runnerModuleProxy);
      runnerModuleProxy = null;
    }

    if (runDetached.copied && cmpDetached.copied) {
      destroyProxyQuietly(runnerMod);
    } else {
      // Keep runnerMod alive for the worker's lifetime when proxies were not detached via copy().
      runnerModuleProxy = runnerMod;
    }

    pyodideInstance = pyodide;
    runBenchmarkFn = runDetached.value as typeof runBenchmarkFn;
    compareSolutionsFn = cmpDetached.value as typeof compareSolutionsFn;
  } catch (err) {
    if (runDetached?.copied) {
      destroyProxyQuietly(runDetached.value);
    }
    if (cmpDetached?.copied) {
      destroyProxyQuietly(cmpDetached.value);
    }
    destroyProxyQuietly(runnerMod);
    throw err;
  }

  postWorkerMessage({
    id: "",
    kind: "ready",
    pyodideVersion: String(pyodide.version ?? mod.version ?? "unknown"),
    wasmHeapBytes: readWasmHeapBytes(pyodide),
  });
}

function handleRunRequest(req: RunWorkerRequest): void {
  if (!pyodideInstance || !runBenchmarkFn || !compareSolutionsFn) {
    postWorkerMessage({
      id: req.id,
      kind: "error",
      errorType: "BenchmarkRuntimeError",
      message: "Pyodide worker is not initialized yet.",
      wasmHeapBytes: readWasmHeapBytes(pyodideInstance),
    });
    return;
  }

  const progressCb = (rawEvent: unknown): void => {
    try {
      const stageRaw = readProxyField(rawEvent, "stage");
      const messageRaw = readProxyField(rawEvent, "message");
      const sizeRaw = readProxyField(rawEvent, "size");
      const stratumRaw = readProxyField(rawEvent, "stratum");
      const percentRaw = readProxyField(rawEvent, "percent");

      const progressMsg: ProgressEvent = {
        id: req.id,
        kind: "progress",
        stage: typeof stageRaw === "string" ? stageRaw : "running",
        message: typeof messageRaw === "string" ? messageRaw : "",
      };
      if (typeof sizeRaw === "number" && Number.isFinite(sizeRaw)) {
        progressMsg.size = sizeRaw;
      }
      if (typeof stratumRaw === "string" && stratumRaw.length > 0) {
        progressMsg.stratum = stratumRaw;
      }
      if (typeof percentRaw === "number" && Number.isFinite(percentRaw)) {
        progressMsg.percent = percentRaw;
      }
      postWorkerMessage(progressMsg);
    } finally {
      if (
        rawEvent != null &&
        typeof rawEvent === "object" &&
        typeof (rawEvent as PyProxyLike).destroy === "function"
      ) {
        try {
          (rawEvent as PyProxyLike).destroy!();
        } catch {
          // ignore proxy destruction errors
        }
      }
    }
  };

  try {
    const fn = req.type === "compare" ? compareSolutionsFn : runBenchmarkFn;
    const rawJson = fn(JSON.stringify(req), progressCb);
    const parsed = JSON.parse(rawJson) as WorkerResponseMessage;
    const heapBytes = readWasmHeapBytes(pyodideInstance);

    if (parsed.kind === "result") {
      if (!parsed.browserRuntime.wasmHeapBytes) {
        parsed.browserRuntime.wasmHeapBytes = heapBytes;
      }
    } else if (parsed.kind === "error") {
      if (!parsed.wasmHeapBytes) {
        parsed.wasmHeapBytes = heapBytes;
      }
    }

    postWorkerMessage(parsed);
  } catch (err) {
    postWorkerMessage({
      id: req.id,
      kind: "error",
      errorType: "BenchmarkRuntimeError",
      message:
        err instanceof Error
          ? `Worker execution failed: ${err.message}`
          : `Worker execution failed: ${String(err)}`,
      tracebackText: err instanceof Error ? err.stack : undefined,
      wasmHeapBytes: readWasmHeapBytes(pyodideInstance),
    });
  }
}

self.onmessage = (event: MessageEvent<WorkerControlMessage>) => {
  const msg = event.data;
  if (!msg || typeof msg !== "object") return;

  if ("kind" in msg && msg.kind === "init") {
    initPromise = handleInit(msg.pyodideBaseUrl, msg.pythonZipUrl).catch((err) => {
      initPromise = null;
      postWorkerMessage({
        id: "",
        kind: "error",
        errorType: "BenchmarkRuntimeError",
        message:
          err instanceof Error
            ? `Failed to initialize Pyodide runtime: ${err.message}`
            : `Failed to initialize Pyodide runtime: ${String(err)}`,
        tracebackText: err instanceof Error ? err.stack : undefined,
        wasmHeapBytes: readWasmHeapBytes(pyodideInstance),
      });
    });
    return;
  }

  const runReq = msg as RunWorkerRequest;
  if (initPromise) {
    void initPromise.then(() => {
      handleRunRequest(runReq);
    });
  } else {
    handleRunRequest(runReq);
  }
};
