import { describe, expect, it, vi } from "vitest";
import {
  DataClient,
  MAX_PROBLEM_CACHE,
  getResolvedAppBaseUrl,
  resolveAppAssetUrl,
} from "../dataClient";

function makeJsonResponse(data: unknown, ok = true, status = 200): Response {
  return {
    ok,
    status,
    statusText: ok ? "OK" : "Not Found",
    json: async () => data,
  } as Response;
}

describe("URL resolution", () => {
  it("resolves relative ./ base and /cp-bench/ subpath identically", () => {
    const relBase = getResolvedAppBaseUrl("./", "https://example.github.io/cp-bench/index.html");
    expect(relBase).toBe("https://example.github.io/cp-bench/");
    expect(resolveAppAssetUrl("data/manifest.json", relBase)).toBe(
      "https://example.github.io/cp-bench/data/manifest.json",
    );

    const subBase = getResolvedAppBaseUrl("/cp-bench/", "https://example.github.io/cp-bench/");
    expect(subBase).toBe("https://example.github.io/cp-bench/");
    expect(resolveAppAssetUrl("pyodide/pyodide.mjs", subBase)).toBe(
      "https://example.github.io/cp-bench/pyodide/pyodide.mjs",
    );
  });
});

describe("DataClient lazy loading & LRU cache", () => {
  it("fetches only initial metadata and never preloads tier2", async () => {
    const requestedUrls: string[] = [];
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      requestedUrls.push(url);
      if (url.endsWith("data/manifest.json")) {
        return makeJsonResponse({
          schema_version: "1.0",
          generated_at: "2026-12-29T00:00:00Z",
          counts: { total: 2869, tier1: 26, tier2: 2843, tier2_with_cases: 2641, tier3_templates: 17, examples: 4 },
          tier2_splits: { train: 2641, test: 228 },
        });
      }
      if (url.endsWith("data/tier1/index.json")) {
        return makeJsonResponse({ schema_version: "1.0", problems: [] });
      }
      if (url.endsWith("data/templates/index.json")) {
        return makeJsonResponse({ schema_version: "1.0", templates: [] });
      }
      if (url.endsWith("data/examples/index.json")) {
        return makeJsonResponse({ schema_version: "1.0", examples: [] });
      }
      throw new Error(`Unexpected fetch: ${url}`);
    });

    const client = new DataClient({
      baseUrl: "https://test.local/cp-bench/",
      fetchImpl: fetchMock as unknown as typeof fetch,
    });

    const catalog = await client.fetchInitialCatalog();
    expect(catalog.manifest.counts.tier2).toBe(2843);
    expect(requestedUrls).toHaveLength(4);
    expect(requestedUrls.some((u) => u.includes("tier2"))).toBe(false);
    expect(client.isTier2Loaded()).toBe(false);
  });

  it("lazily fetches and caches tier2/index.json on demand", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("data/tier2/index.json")) {
        return makeJsonResponse({
          schema_version: "1.0",
          problems: [{ id: 42, slug: "trapping-rain-water", title: "Trapping Rain Water", difficulty: "Hard", kind: null, tags: ["array"], lists: [], method: "trap", param_names: ["height"], param_types: ["List[int]"], return_type: "int", prelude: [], tier: "dataset", split: "train", case_count: 322, has_cases: true, supported: true, chunk: "tier2/problems/00/trapping-rain-water.json" }],
        });
      }
      throw new Error(`Unexpected fetch: ${url}`);
    });

    const client = new DataClient({
      baseUrl: "https://test.local/",
      fetchImpl: fetchMock as unknown as typeof fetch,
    });

    const first = await client.fetchTier2Index();
    const second = await client.fetchTier2Index();
    expect(first).toHaveLength(1);
    expect(second).toBe(first);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(client.isTier2Loaded()).toBe(true);
  });

  it("maintains an 8-entry LRU cache for problem chunks", async () => {
    let fetchCount = 0;
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      fetchCount += 1;
      const url = String(input);
      const slug = url.split("/").pop()?.replace(".json", "") ?? "p";
      return makeJsonResponse({ slug, id: fetchCount });
    });

    const client = new DataClient({
      baseUrl: "https://test.local/",
      fetchImpl: fetchMock as unknown as typeof fetch,
    });

    // Fetch 8 problems (0..7)
    for (let i = 0; i < MAX_PROBLEM_CACHE; i++) {
      await client.fetchProblemChunk(`tier2/problems/00/p${i}.json`);
    }
    expect(client.getCachedChunkCount()).toBe(8);

    // Touch p0 to promote it as most-recently-used; p1 becomes oldest
    await client.fetchProblemChunk("tier2/problems/00/p0.json");
    expect(fetchMock).toHaveBeenCalledTimes(8); // p0 came from cache

    // Fetch p8 -> should evict p1, keeping p0
    await client.fetchProblemChunk("tier2/problems/00/p8.json");
    expect(client.getCachedChunkCount()).toBe(8);
    const keys = client.getCachedChunkKeys();
    expect(keys).toContain("tier2/problems/00/p0.json");
    expect(keys).not.toContain("tier2/problems/00/p1.json");
    expect(keys).toContain("tier2/problems/00/p8.json");

    // Fetch more problems (p9..p14) -> size never exceeds 8
    for (let i = 9; i < 15; i++) {
      await client.fetchProblemChunk(`tier2/problems/00/p${i}.json`);
      expect(client.getCachedChunkCount()).toBeLessThanOrEqual(8);
    }
  });
});
