import path from "node:path";
import { fileURLToPath } from "node:url";
import { expect, test } from "@playwright/test";
import {
  attachPageMonitors,
  configureOptions,
  getJsHeapUsedBytes,
  getWorkerPillMetrics,
  openBlankCustomProblem,
  runAndAwaitResults,
  selectExample,
  selectTier1Problem,
  selectTier2Problem,
  selectTier3Template,
  setCodeMirrorValue,
  waitForInitialCatalog,
} from "./helpers";
import { startStaticServer, type StaticServerHandle } from "./staticServer";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DIST_DIR = path.resolve(__dirname, "..", "dist");

const TIER2_LRU_SLUGS = [
  "add-two-numbers",
  "longest-substring-without-repeating-characters",
  "median-of-two-sorted-arrays",
  "longest-palindromic-substring",
  "zigzag-conversion",
  "reverse-integer",
  "string-to-integer-atoi",
  "palindrome-number",
  "container-with-most-water",
];

const ARRAY_FAST_SOL = `from typing import List


class Solution:
    def solve(self, nums: List[int]) -> int:
        return sum(nums)
`;

const TWO_SUM_FAST_SOL = `from typing import List


class Solution:
    def twoSum(self, nums: List[int], target: int) -> List[int]:
        seen = {}
        for i, x in enumerate(nums):
            if target - x in seen:
                return [seen[target - x], i]
            seen[x] = i
        return []
`;

const CONTAINS_DUP_SOL = `from typing import List


class Solution:
    def containsDuplicate(self, nums: List[int]) -> bool:
        return len(set(nums)) != len(nums)
`;

const MAX_SUBARRAY_SOL = `from typing import List


class Solution:
    def maxSubArray(self, nums: List[int]) -> int:
        best = cur = nums[0]
        for x in nums[1:]:
            cur = max(x, cur + x)
            best = max(best, cur)
        return best
`;

const BEST_STOCK_SOL = `from typing import List


class Solution:
    def maxProfit(self, prices: List[int]) -> int:
        lo = prices[0]
        best = 0
        for p in prices[1:]:
            if p < lo:
                lo = p
            elif p - lo > best:
                best = p - lo
        return best
`;

const HOUSE_ROBBER_SOL = `from typing import List


class Solution:
    def rob(self, nums: List[int]) -> int:
        a = b = 0
        for x in nums:
            a, b = b, max(b, a + x)
        return b
`;

const CUSTOM_FAST_CONFIG = `SIZES = [25, 65]
STRATA = ["random"]

def generate(n, rng, stratum):
    return ([rng.randint(0, 100) for _ in range(n)],)

def validate(args, res):
    return res == sum(args[0])
`;

const INFINITE_LOOP_METHOD = `from typing import List


class Solution:
    def twoSum(self, nums: List[int], target: int) -> List[int]:
        while True:
            pass
`;

test.describe("Memory Efficiency, Lazy Loading, & Stability", () => {
  let server: StaticServerHandle;

  test.beforeAll(async () => {
    server = await startStaticServer(DIST_DIR);
  });

  test.afterAll(async () => {
    await server.close();
  });

  test("lazy-loads Tier-2 index and single problem chunks only on demand with zero errors", async ({
    page,
  }) => {
    const tracker = attachPageMonitors(page);
    await waitForInitialCatalog(page, server.url);

    // Browse built-in problems, templates, and examples — Tier-2 index and chunks must NOT be fetched.
    await selectTier1Problem(page, "contains-duplicate");
    await selectTier3Template(page, "array");
    await selectExample(page, "01_linear_vs_binary_search");

    const tier2IndexReqsBefore = tracker.requestedUrls.filter((u) =>
      u.includes("/data/tier2/index.json"),
    );
    const tier2ChunkReqsBefore = tracker.requestedUrls.filter((u) =>
      u.includes("/data/tier2/problems/"),
    );
    expect(tier2IndexReqsBefore).toEqual([]);
    expect(tier2ChunkReqsBefore).toEqual([]);

    // Open dropdown and click "Show all" -> index.json fetched once, ZERO problem chunks preloaded.
    await page.getByTestId("problem-picker-trigger").click();
    await page.getByTestId("load-all-problems-btn").click();
    await expect(page.getByTestId("problem-search")).toBeVisible({
      timeout: 20_000,
    });
    await expect(page.getByTestId("problems-loading")).toBeHidden({
      timeout: 20_000,
    });

    const tier2IndexReqsAfterTab = tracker.requestedUrls.filter((u) =>
      u.includes("/data/tier2/index.json"),
    );
    const tier2ChunkReqsAfterTab = tracker.requestedUrls.filter((u) =>
      u.includes("/data/tier2/problems/"),
    );
    expect(tier2IndexReqsAfterTab.length).toBe(1);
    expect(tier2ChunkReqsAfterTab).toEqual([]);

    // Select 1 Tier-2 problem -> ONLY that single chunk fetched.
    await selectTier2Problem(page, "trapping-rain-water");
    await expect(page.getByTestId("selected-problem-title")).toContainText(
      "Trapping Rain Water",
    );

    const tier2ChunkReqsAfterSelect = tracker.requestedUrls.filter((u) =>
      u.includes("/data/tier2/problems/"),
    );
    expect(tier2ChunkReqsAfterSelect.length).toBe(1);
    expect(tier2ChunkReqsAfterSelect[0]).toContain(
      "/data/tier2/problems/00/trapping-rain-water.json",
    );

    // Exercise 8-entry LRU eviction across 9 Tier-2 problems
    for (const slug of TIER2_LRU_SLUGS) {
      await selectTier2Problem(page, slug);
    }
    const reqCountBeforeRevisit = tracker.requestedUrls.filter((u) =>
      u.includes("/data/tier2/problems/"),
    ).length;
    expect(reqCountBeforeRevisit).toBe(1 + TIER2_LRU_SLUGS.length);

    // Re-selecting the 9th (most recent) problem hits LRU cache -> 0 new requests.
    await selectTier2Problem(page, TIER2_LRU_SLUGS[TIER2_LRU_SLUGS.length - 1]);
    expect(
      tracker.requestedUrls.filter((u) => u.includes("/data/tier2/problems/"))
        .length,
    ).toBe(reqCountBeforeRevisit);

    // Re-selecting the 1st Tier-2 problem (evicted after 8 entries) triggers a fetch.
    await selectTier2Problem(page, TIER2_LRU_SLUGS[0]);
    expect(
      tracker.requestedUrls.filter((u) => u.includes("/data/tier2/problems/"))
        .length,
    ).toBe(reqCountBeforeRevisit + 1);

    tracker.assertClean();
    tracker.dispose();
  });

  test("bounded JS & WASM heap across >= 10 consecutive runs, problem switches, worker recycle, and timeout recovery", async ({
    page,
  }) => {
    const tracker = attachPageMonitors(page);
    const cdp = await page.context().newCDPSession(page);
    await cdp.send("Performance.enable");

    await waitForInitialCatalog(page, server.url);
    const jsHeaps: number[] = [];
    const wasmHeaps: number[] = [];

    const recordHeaps = async () => {
      jsHeaps.push(await getJsHeapUsedBytes(cdp));
      const badge = page.getByTestId("browser-runtime-badge");
      if (await badge.isVisible()) {
        const text = await badge.innerText();
        const match = text.match(/heap=([\d.]+)\s*(B|KiB|MiB|GiB|KB|MB|GB)/i);
        if (match) {
          const val = Number(match[1]);
          const unit = match[2].toUpperCase();
          const mult =
            unit === "GIB" || unit === "GB"
              ? 1024 ** 3
              : unit === "MIB" || unit === "MB"
                ? 1024 ** 2
                : unit === "KIB" || unit === "KB"
                  ? 1024
                  : 1;
          wasmHeaps.push(val * mult);
        }
      }
    };

    const runSteps: Array<{
      select: () => Promise<void>;
      code: string;
      sizes: string;
    }> = [
      {
        select: () => selectTier1Problem(page, "two-sum"),
        code: TWO_SUM_FAST_SOL,
        sizes: "50, 100",
      },
      {
        select: () => selectTier1Problem(page, "contains-duplicate"),
        code: CONTAINS_DUP_SOL,
        sizes: "50, 100",
      },
      {
        select: () => selectTier1Problem(page, "maximum-subarray"),
        code: MAX_SUBARRAY_SOL,
        sizes: "50, 100",
      },
      {
        select: () => selectTier1Problem(page, "best-time-to-buy-and-sell-stock"),
        code: BEST_STOCK_SOL,
        sizes: "50, 100",
      },
      {
        select: () => selectTier1Problem(page, "house-robber"),
        code: HOUSE_ROBBER_SOL,
        sizes: "50, 100",
      },
      {
        select: () => selectTier3Template(page, "array"),
        code: ARRAY_FAST_SOL,
        sizes: "25, 65",
      },
      {
        select: () => selectTier3Template(page, "sorted-array"),
        code: ARRAY_FAST_SOL,
        sizes: "25, 65",
      },
      {
        select: async () => {
          await openBlankCustomProblem(page);
          await setCodeMirrorValue(page, "editor-config-py", CUSTOM_FAST_CONFIG);
        },
        code: ARRAY_FAST_SOL,
        sizes: "25, 65",
      },
    ];

    // Execute 8 runs -> triggers MAX_RUNS_PER_WORKER (8) worker recycle!
    for (let i = 0; i < runSteps.length; i++) {
      await runSteps[i].select();
      await setCodeMirrorValue(page, "editor-solution-a", runSteps[i].code);
      await configureOptions(page, {
        sizes: runSteps[i].sizes,
        strata: ["random"],
        samples: 3,
        warmup: 1,
        profile: false,
      });
      await runAndAwaitResults(page);
      await recordHeaps();
    }

    const afterEightPill = await getWorkerPillMetrics(page);
    expect(afterEightPill.recycleCount).toBeGreaterThanOrEqual(1);
    expect(afterEightPill.completedRunsSinceBoot).toBe(0);

    // Operation 9: Timeout / infinite-loop interruption
    await selectTier1Problem(page, "two-sum");
    await setCodeMirrorValue(page, "editor-solution-a", INFINITE_LOOP_METHOD);
    await configureOptions(page, {
      sizes: "50, 100",
      strata: ["random"],
      samples: 3,
      warmup: 1,
      timeoutS: 1.5,
      profile: false,
    });
    await page.getByTestId("run-benchmark-btn").click();
    await expect(page.getByTestId("error-banner")).toBeVisible({
      timeout: 20_000,
    });
    await expect(page.getByTestId("error-banner")).toContainText(
      "BenchmarkTimeoutError",
    );
    await expect(page.getByTestId("run-benchmark-btn")).toBeEnabled();

    // Operation 10 & 11: Clean recovery runs after timeout & recycle
    for (let k = 0; k < 2; k++) {
      await selectTier1Problem(page, "two-sum");
      await setCodeMirrorValue(page, "editor-solution-a", TWO_SUM_FAST_SOL);
      await configureOptions(page, {
        sizes: "50, 100",
        strata: ["random"],
        samples: 3,
        warmup: 1,
        timeoutS: 10,
        profile: false,
      });
      await runAndAwaitResults(page);
      await recordHeaps();
    }

    const finalPill = await getWorkerPillMetrics(page);
    expect(finalPill.recycleCount).toBeGreaterThanOrEqual(2);

    // Assert JSHeapUsedSize and wasmHeapBytes stayed bounded
    expect(jsHeaps.length).toBeGreaterThanOrEqual(10);
    const baselineJsHeap = jsHeaps[0];
    const finalJsHeap = jsHeaps[jsHeaps.length - 1];
    const maxJsHeap = Math.max(...jsHeaps);
    expect(maxJsHeap - baselineJsHeap).toBeLessThan(200 * 1024 * 1024);
    expect(finalJsHeap).toBeLessThan(350 * 1024 * 1024);

    expect(wasmHeaps.length).toBeGreaterThanOrEqual(10);
    for (const wasmHeap of wasmHeaps) {
      expect(wasmHeap).toBeLessThanOrEqual(268_435_456);
    }

    tracker.assertClean();
    tracker.dispose();
  });
});
