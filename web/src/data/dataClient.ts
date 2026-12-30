import type {
  DataManifest,
  ExampleEntry,
  ExamplesIndexFile,
  ProblemChunk,
  ProblemIndexEntry,
  ProblemIndexFile,
  TemplateEntry,
  TemplatesIndexFile,
} from "../types/bench";

export const MAX_PROBLEM_CACHE = 8;

export interface InitialCatalog {
  manifest: DataManifest;
  tier1Problems: ProblemIndexEntry[];
  templates: TemplateEntry[];
  examples: ExampleEntry[];
}

export function getResolvedAppBaseUrl(
  baseEnv: string = import.meta.env.BASE_URL ?? "./",
  locationHref: string = typeof window !== "undefined"
    ? window.location.href
    : "http://localhost/",
): string {
  const normalizedBase = baseEnv.endsWith("/") ? baseEnv : `${baseEnv}/`;
  return new URL(normalizedBase, locationHref).href;
}

export function resolveAppAssetUrl(
  relativePath: string,
  baseUrl: string = getResolvedAppBaseUrl(),
): string {
  const clean = relativePath.replace(/^\/+/, "");
  return new URL(clean, baseUrl).href;
}

export function getPyodideBaseUrl(
  baseUrl: string = getResolvedAppBaseUrl(),
): string {
  const override = import.meta.env.VITE_PYODIDE_BASE_URL;
  if (override && typeof override === "string" && override.trim().length > 0) {
    const resolved = new URL(override.trim(), baseUrl).href;
    return resolved.endsWith("/") ? resolved : `${resolved}/`;
  }
  return resolveAppAssetUrl("pyodide/", baseUrl);
}

export function getPythonZipUrl(
  baseUrl: string = getResolvedAppBaseUrl(),
): string {
  return resolveAppAssetUrl("python/leetbench_web.zip", baseUrl);
}

export type FetchLike = typeof fetch;

export class DataClient {
  private readonly baseUrl: string;
  private readonly fetchImpl: FetchLike;
  private initialPromise: Promise<InitialCatalog> | null = null;
  private tier2Promise: Promise<ProblemIndexEntry[]> | null = null;
  private tier2Cache: ProblemIndexEntry[] | null = null;
  private readonly chunkCache = new Map<string, ProblemChunk>();
  private readonly inflightChunks = new Map<string, Promise<ProblemChunk>>();

  constructor(options?: { baseUrl?: string; fetchImpl?: FetchLike }) {
    this.baseUrl = options?.baseUrl ?? getResolvedAppBaseUrl();
    this.fetchImpl = options?.fetchImpl ?? ((...args) => globalThis.fetch(...args));
  }

  private async fetchJson<T>(relativePath: string): Promise<T> {
    const url = resolveAppAssetUrl(relativePath, this.baseUrl);
    const res = await this.fetchImpl(url, {
      headers: { Accept: "application/json" },
    });
    if (!res.ok) {
      throw new Error(
        `Failed to fetch ${relativePath} (${res.status} ${res.statusText || "HTTP error"})`,
      );
    }
    return (await res.json()) as T;
  }

  fetchInitialCatalog(): Promise<InitialCatalog> {
    if (this.initialPromise) {
      return this.initialPromise;
    }
    const promise = (async () => {
      const [manifest, tier1File, templatesFile, examplesFile] =
        await Promise.all([
          this.fetchJson<DataManifest>("data/manifest.json"),
          this.fetchJson<ProblemIndexFile>("data/tier1/index.json"),
          this.fetchJson<TemplatesIndexFile>("data/templates/index.json"),
          this.fetchJson<ExamplesIndexFile>("data/examples/index.json"),
        ]);
      return {
        manifest,
        tier1Problems: tier1File.problems,
        templates: templatesFile.templates,
        examples: examplesFile.examples,
      };
    })().catch((err) => {
      this.initialPromise = null;
      throw err;
    });
    this.initialPromise = promise;
    return promise;
  }

  fetchTier2Index(): Promise<ProblemIndexEntry[]> {
    if (this.tier2Cache !== null) {
      return Promise.resolve(this.tier2Cache);
    }
    if (this.tier2Promise !== null) {
      return this.tier2Promise;
    }
    const promise = this.fetchJson<ProblemIndexFile>("data/tier2/index.json")
      .then((file) => {
        this.tier2Cache = file.problems;
        return file.problems;
      })
      .catch((err) => {
        this.tier2Promise = null;
        throw err;
      });
    this.tier2Promise = promise;
    return promise;
  }

  isTier2Loaded(): boolean {
    return this.tier2Cache !== null;
  }

  getCachedChunkKeys(): string[] {
    return Array.from(this.chunkCache.keys());
  }

  getCachedChunkCount(): number {
    return this.chunkCache.size;
  }

  clearChunkCache(): void {
    this.chunkCache.clear();
    this.inflightChunks.clear();
  }

  async fetchProblemChunk<T extends ProblemChunk = ProblemChunk>(
    chunkPath: string,
  ): Promise<T> {
    const normalized = chunkPath.replace(/^\/+/, "").replace(/^data\//, "");
    const cached = this.chunkCache.get(normalized);
    if (cached) {
      // Promote to most-recently-used
      this.chunkCache.delete(normalized);
      this.chunkCache.set(normalized, cached);
      return cached as T;
    }

    const inflight = this.inflightChunks.get(normalized);
    if (inflight) {
      return (await inflight) as T;
    }

    const promise = this.fetchJson<T>(`data/${normalized}`)
      .then((chunk) => {
        if (this.chunkCache.has(normalized)) {
          this.chunkCache.delete(normalized);
        } else if (this.chunkCache.size >= MAX_PROBLEM_CACHE) {
          const oldestKey = this.chunkCache.keys().next().value;
          if (oldestKey !== undefined) {
            this.chunkCache.delete(oldestKey);
          }
        }
        this.chunkCache.set(normalized, chunk);
        return chunk;
      })
      .finally(() => {
        this.inflightChunks.delete(normalized);
      });

    this.inflightChunks.set(normalized, promise);
    return promise;
  }
}

export const dataClient = new DataClient();
