import path from "node:path";
import { fileURLToPath } from "node:url";
import { expect, test } from "@playwright/test";
import {
  attachPageMonitors,
  configureOptions,
  downloadJsonReport,
  runAndAwaitResults,
  selectTier1Problem,
  selectTier3Template,
  setCodeMirrorValue,
  setMode,
  waitForInitialCatalog,
} from "./helpers";
import { startStaticServer, type StaticServerHandle } from "./staticServer";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DIST_DIR = path.resolve(__dirname, "..", "dist");

const TWO_SUM_LINEAR = `from typing import List


class Solution:
    def twoSum(self, nums: List[int], target: int) -> List[int]:
        seen = {}
        for i, x in enumerate(nums):
            need = target - x
            if need in seen:
                return [seen[need], i]
            seen[x] = i
        return []
`;

const BINARY_SEARCH_SORTED_ARRAY = `from typing import List


class Solution:
    def solve(self, nums: List[int]) -> int:
        target = nums[-1]
        lo, hi = 0, len(nums) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if nums[mid] == target:
                return mid
            if nums[mid] < target:
                lo = mid + 1
            else:
                hi = mid - 1
        return -1
`;

const LINEAR_SCAN_SORTED_ARRAY = `from typing import List


class Solution:
    def solve(self, nums: List[int]) -> int:
        target = nums[-1]
        for i, x in enumerate(nums):
            if x == target:
                return i
        return -1
`;

const INFINITE_LOOP_METHOD = `from typing import List


class Solution:
    def twoSum(self, nums: List[int], target: int) -> List[int]:
        while True:
            pass
`;

const INFINITE_LOOP_TOP_LEVEL = `while True:
    pass


class Solution:
    def twoSum(self, nums, target):
        return []
`;

test.describe("Browser Noise Reduction & Timeout Protection", () => {
  let server: StaticServerHandle;

  test.beforeAll(async () => {
    server = await startStaticServer(DIST_DIR);
  });

  test.afterAll(async () => {
    await server.close();
  });

  test("A vs A produces inconclusive verdict with aa_noise_floor >= 0.05", async ({
    page,
  }) => {
    const tracker = attachPageMonitors(page);
    await waitForInitialCatalog(page, server.url);
    await selectTier1Problem(page, "two-sum");

    await setMode(page, "compare");
    await setCodeMirrorValue(page, "editor-solution-a", TWO_SUM_LINEAR);
    await setCodeMirrorValue(page, "editor-solution-b", TWO_SUM_LINEAR);
    await configureOptions(page, {
      sizes: "250, 500, 1000, 2000",
      strata: ["random"],
      samples: 10,
      warmup: 2,
      profile: false,
    });
    await runAndAwaitResults(page);

    const report = (await downloadJsonReport(page)) as Record<string, any>;
    expect(report.schema_version).toBe("1.0");
    expect(report.differential.passed).toBe(true);
    expect(report.overall_winner).toBe("inconclusive");
    expect(report.aa_noise_floor).toBeGreaterThanOrEqual(0.05);
    await expect(page.getByTestId("overall-winner-badge")).toContainText(
      "Inconclusive",
    );
    await expect(page.getByTestId("aa-noise-floor")).toBeVisible();

    tracker.assertClean();
    tracker.dispose();
  });

  test("reliably separates O(N) vs O(N^2) and O(log N) vs O(N) complexities", async ({
    page,
  }) => {
    const tracker = attachPageMonitors(page);
    await waitForInitialCatalog(page, server.url);

    // 1) O(N) vs O(N^2) via 02_quadratic_vs_linear example (adversarial stratum exercises full O(N^2))
    await page.getByTestId("tab-custom").click();
    await page.getByTestId("example-item-02_quadratic_vs_linear").click();
    await setMode(page, "compare");
    await configureOptions(page, {
      sizes: "500, 1000, 2000, 4000",
      strata: ["adversarial"],
      samples: 10,
      warmup: 2,
      profile: false,
    });
    await runAndAwaitResults(page);

    const quadVsLin = (await downloadJsonReport(page)) as Record<string, any>;
    expect(quadVsLin.differential.passed).toBe(true);
    expect(quadVsLin.overall_winner).toBe("A");
    expect(quadVsLin.overall_speedup).toBeGreaterThan(1.5);
    const linBest = quadVsLin.scaling_a[0]?.best_fit?.complexity;
    const linClass = quadVsLin.scaling_a[0]?.classification;
    const quadClass = quadVsLin.scaling_b[0]?.classification;
    expect(linClass).toBeDefined();
    expect(quadClass).toBe("O(N^2)");
    expect(linClass).not.toBe(quadClass);
    expect(["O(1)", "O(log N)", "O(N)", "O(N log N)"]).toContain(linBest);
    expect(quadVsLin.opcode_scaling_a[0]?.classification).toBe("O(N)");

    // 2) O(log N) vs O(N) on sorted-array with wide size span (250..64000 separates O(log N) vs O(N) vs O(N log N))
    await selectTier3Template(page, "sorted-array");
    await setMode(page, "compare");
    await setCodeMirrorValue(
      page,
      "editor-solution-a",
      BINARY_SEARCH_SORTED_ARRAY,
    );
    await setCodeMirrorValue(
      page,
      "editor-solution-b",
      LINEAR_SCAN_SORTED_ARRAY,
    );
    await configureOptions(page, {
      sizes: "250, 1000, 4000, 16000, 64000",
      strata: ["sorted"],
      samples: 10,
      warmup: 2,
      profile: false,
    });
    await runAndAwaitResults(page);

    const logVsLin = (await downloadJsonReport(page)) as Record<string, any>;
    expect(logVsLin.differential.passed).toBe(true);
    expect(logVsLin.overall_winner).toBe("A");
    expect(logVsLin.overall_speedup).toBeGreaterThan(10);
    const logBest = logVsLin.scaling_a[0]?.best_fit?.complexity;
    const linearScanBest = logVsLin.scaling_b[0]?.best_fit?.complexity;
    expect(["O(1)", "O(log N)"]).toContain(logBest);
    expect(["O(N)", "O(N log N)"]).toContain(linearScanBest);
    expect(logBest).not.toBe(linearScanBest);
    expect(["O(1)", "O(log N)"]).toContain(
      logVsLin.opcode_scaling_a[0]?.classification,
    );
    expect(logVsLin.opcode_scaling_b[0]?.classification).toBe("O(N)");

    tracker.assertClean();
    tracker.dispose();
  });

  test("isolates infinite loops (inside method and top-level) with BenchmarkTimeoutError and recovers cleanly", async ({
    page,
  }) => {
    const tracker = attachPageMonitors(page);
    await waitForInitialCatalog(page, server.url);
    await selectTier1Problem(page, "two-sum");
    await setMode(page, "run");

    // 1) Infinite loop inside solution method
    await setCodeMirrorValue(page, "editor-solution-a", INFINITE_LOOP_METHOD);
    await configureOptions(page, {
      sizes: "100, 200",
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

    // 2) Top-level infinite loop (while True: pass at module import time)
    await setCodeMirrorValue(page, "editor-solution-a", INFINITE_LOOP_TOP_LEVEL);
    await page.getByTestId("run-benchmark-btn").click();
    await expect(page.getByTestId("error-banner")).toBeVisible({
      timeout: 20_000,
    });
    await expect(page.getByTestId("error-banner")).toContainText(
      "BenchmarkTimeoutError",
    );
    await expect(page.getByTestId("run-benchmark-btn")).toBeEnabled();

    // 3) Subsequent normal benchmark recovers and completes cleanly
    await setCodeMirrorValue(page, "editor-solution-a", TWO_SUM_LINEAR);
    await configureOptions(page, {
      sizes: "250, 500, 1000, 2000",
      strata: ["random"],
      samples: 6,
      warmup: 1,
      timeoutS: 10,
      profile: false,
    });
    await runAndAwaitResults(page);
    const report = (await downloadJsonReport(page)) as Record<string, any>;
    expect(report.schema_version).toBe("1.0");
    expect(report.validation_passed).toBe(true);

    tracker.assertClean();
    tracker.dispose();
  });
});
