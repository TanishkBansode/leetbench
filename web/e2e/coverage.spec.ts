import { execSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { expect, test } from "@playwright/test";
import {
  assertFiveSectionResults,
  attachPageMonitors,
  configureOptions,
  downloadJsonReport,
  openBlankCustomProblem,
  runAndAwaitResults,
  selectTier1Problem,
  selectTier2Problem,
  selectTier3Template,
  setCodeMirrorValue,
  setMode,
  waitForInitialCatalog,
} from "./helpers";
import { startStaticServer, type StaticServerHandle } from "./staticServer";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WEB_DIR = path.resolve(__dirname, "..");
const DIST_DIR = path.join(WEB_DIR, "dist");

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

const TWO_SUM_QUADRATIC = `from typing import List


class Solution:
    def twoSum(self, nums: List[int], target: int) -> List[int]:
        n = len(nums)
        for i in range(n):
            need = target - nums[i]
            for j in range(i + 1, n):
                if nums[j] == need:
                    return [i, j]
        return []
`;

const TRAP_TWO_POINTER = `from typing import List


class Solution:
    def trap(self, height: List[int]) -> int:
        if not height:
            return 0
        lo, hi = 0, len(height) - 1
        left_max = right_max = 0
        water = 0
        while lo < hi:
            if height[lo] < height[hi]:
                if height[lo] >= left_max:
                    left_max = height[lo]
                else:
                    water += left_max - height[lo]
                lo += 1
            else:
                if height[hi] >= right_max:
                    right_max = height[hi]
                else:
                    water += right_max - height[hi]
                hi -= 1
        return water
`;

const TRAP_QUADRATIC = `from typing import List


class Solution:
    def trap(self, height: List[int]) -> int:
        n = len(height)
        water = 0
        for i in range(n):
            left_max = max(height[: i + 1])
            right_max = max(height[i:])
            water += max(0, min(left_max, right_max) - height[i])
        return water
`;

const ARRAY_LINEAR = `from typing import List


class Solution:
    def solve(self, nums: List[int]) -> int:
        total = 0
        for x in nums:
            total += x
        return total
`;

const ARRAY_QUADRATIC = `from typing import List


class Solution:
    def solve(self, nums: List[int]) -> int:
        total = 0
        for i, x in enumerate(nums):
            acc = 0
            for j in range(i + 1):
                if j == i:
                    acc = x
            total += acc
        return total
`;

const CUSTOM_CONFIG_PY = `SIZES = [25, 65, 160, 400]
STRATA = ["random", "sorted"]

def generate(n, rng, stratum):
    arr = [rng.randint(-1000, 1000) for _ in range(n)]
    if stratum == "sorted":
        arr.sort()
    return (arr,)

def validate(args, result):
    (arr,) = args
    return result == sum(x * x for x in arr)
`;

const CUSTOM_SOL_A = `from typing import List


class Solution:
    def solve(self, nums: List[int]) -> int:
        total = 0
        for x in nums:
            total += x * x
        return total
`;

const CUSTOM_SOL_B = `from typing import List


class Solution:
    def solve(self, nums: List[int]) -> int:
        return sum(x * x for x in nums)
`;

test.describe("Static Website & Problem Coverage", () => {
  let server: StaticServerHandle;

  test.beforeAll(async () => {
    server = await startStaticServer(DIST_DIR);
  });

  test.afterAll(async () => {
    await server.close();
  });

  test("Tier-1 curated preset (two-sum): single run & head-to-head compare", async ({
    page,
  }) => {
    const tracker = attachPageMonitors(page);
    await waitForInitialCatalog(page, server.url);
    await selectTier1Problem(page, "two-sum");

    // (a1) Single-solution run
    await setMode(page, "run");
    await setCodeMirrorValue(page, "editor-solution-a", TWO_SUM_LINEAR);
    await configureOptions(page, {
      sizes: "250, 500, 1000, 2000",
      strata: ["random"],
      samples: 8,
      warmup: 2,
      profile: true,
    });
    await runAndAwaitResults(page);
    const runReport = (await downloadJsonReport(page)) as Record<string, any>;
    await assertFiveSectionResults(page, runReport, "run");
    expect(runReport.validation_passed).toBe(true);
    expect(runReport.cases_validated).toBeGreaterThan(0);
    expect(runReport.config.problem_slug).toBe("two-sum");

    // (a2) Head-to-head compare: O(N) vs O(N^2)
    await setMode(page, "compare");
    await setCodeMirrorValue(page, "editor-solution-a", TWO_SUM_LINEAR);
    await setCodeMirrorValue(page, "editor-solution-b", TWO_SUM_QUADRATIC);
    await runAndAwaitResults(page);
    const cmpReport = (await downloadJsonReport(page)) as Record<string, any>;
    await assertFiveSectionResults(page, cmpReport, "compare");
    expect(cmpReport.differential.passed).toBe(true);
    expect(cmpReport.differential.cases_checked).toBeGreaterThan(0);
    expect(cmpReport.overall_winner).toBe("A");

    tracker.assertClean();
    tracker.dispose();
  });

  test("Tier-2 dataset problem (trapping-rain-water): single run & head-to-head compare", async ({
    page,
  }) => {
    const tracker = attachPageMonitors(page);
    await waitForInitialCatalog(page, server.url);
    await selectTier2Problem(page, "trapping-rain-water");
    await expect(page.getByTestId("selected-problem-title")).toContainText(
      "Trapping Rain Water",
    );

    // (b1) Single-solution run
    await setMode(page, "run");
    await setCodeMirrorValue(page, "editor-solution-a", TRAP_TWO_POINTER);
    await configureOptions(page, {
      sizes: "25, 65, 160, 400",
      strata: ["random"],
      samples: 7,
      warmup: 2,
      profile: true,
    });
    await runAndAwaitResults(page);
    const runReport = (await downloadJsonReport(page)) as Record<string, any>;
    await assertFiveSectionResults(page, runReport, "run");
    expect(runReport.validation_passed).toBe(true);
    expect(runReport.cases_validated).toBeGreaterThan(0);
    expect(runReport.config.problem_slug).toBe("trapping-rain-water");

    // (b2) Head-to-head compare
    await setMode(page, "compare");
    await setCodeMirrorValue(page, "editor-solution-a", TRAP_TWO_POINTER);
    await setCodeMirrorValue(page, "editor-solution-b", TRAP_QUADRATIC);
    await runAndAwaitResults(page);
    const cmpReport = (await downloadJsonReport(page)) as Record<string, any>;
    await assertFiveSectionResults(page, cmpReport, "compare");
    expect(cmpReport.differential.passed).toBe(true);
    expect(cmpReport.differential.cases_checked).toBeGreaterThan(0);
    expect(["A", "B", "inconclusive", "mixed"]).toContain(cmpReport.overall_winner);

    tracker.assertClean();
    tracker.dispose();
  });

  test("Tier-3 template (array) single/compare + Customize in config.py + Custom problem", async ({
    page,
  }) => {
    const tracker = attachPageMonitors(page);
    await waitForInitialCatalog(page, server.url);
    await selectTier3Template(page, "array");
    await expect(page.getByTestId("selected-problem-title")).toContainText(
      "Template: array",
    );

    // (c1) Tier-3 single run
    await setMode(page, "run");
    await setCodeMirrorValue(page, "editor-solution-a", ARRAY_LINEAR);
    await configureOptions(page, {
      sizes: "25, 65, 160, 400",
      strata: ["random"],
      samples: 6,
      warmup: 1,
      profile: true,
    });
    await runAndAwaitResults(page);
    const tplRunReport = (await downloadJsonReport(page)) as Record<string, any>;
    await assertFiveSectionResults(page, tplRunReport, "run");

    // (c2) Tier-3 head-to-head compare
    await setMode(page, "compare");
    await setCodeMirrorValue(page, "editor-solution-a", ARRAY_LINEAR);
    await setCodeMirrorValue(page, "editor-solution-b", ARRAY_QUADRATIC);
    await runAndAwaitResults(page);
    const tplCmpReport = (await downloadJsonReport(page)) as Record<string, any>;
    await assertFiveSectionResults(page, tplCmpReport, "compare");
    expect(tplCmpReport.differential.passed).toBe(true);

    // "Customize in config.py" populates Custom mode and runs cleanly
    await page.getByTestId("customize-config-btn").click();
    await expect(page.getByTestId("editor-config-py")).toBeVisible();
    await expect(page.getByTestId("editor-config-py")).toContainText("INPUT_TYPE");
    await setMode(page, "run");
    await setCodeMirrorValue(page, "editor-solution-a", ARRAY_LINEAR);
    await configureOptions(page, {
      sizes: "25, 65, 160, 400",
      strata: ["random"],
      samples: 5,
      warmup: 1,
      profile: false,
    });
    await runAndAwaitResults(page);
    const exportedRunReport = (await downloadJsonReport(page)) as Record<string, any>;
    expect(exportedRunReport.schema_version).toBe("1.0");

    // (d) User-provided custom problem & custom config.py (single + compare)
    await openBlankCustomProblem(page);
    await setCodeMirrorValue(page, "editor-config-py", CUSTOM_CONFIG_PY);
    await setCodeMirrorValue(page, "editor-solution-a", CUSTOM_SOL_A);
    await configureOptions(page, {
      sizes: "25, 65, 160, 400",
      strata: ["random"],
      samples: 6,
      warmup: 1,
      profile: true,
    });
    await runAndAwaitResults(page);
    const customRunReport = (await downloadJsonReport(page)) as Record<string, any>;
    await assertFiveSectionResults(page, customRunReport, "run");
    expect(customRunReport.validation_passed).toBe(true);

    await setMode(page, "compare");
    await setCodeMirrorValue(page, "editor-solution-a", CUSTOM_SOL_A);
    await setCodeMirrorValue(page, "editor-solution-b", CUSTOM_SOL_B);
    await runAndAwaitResults(page);
    const customCmpReport = (await downloadJsonReport(page)) as Record<string, any>;
    await assertFiveSectionResults(page, customCmpReport, "compare");
    expect(customCmpReport.differential.passed).toBe(true);
    expect(customCmpReport.differential.used_validator).toBe(true);

    tracker.assertClean();
    tracker.dispose();
  });

  test("GitHub Pages subpath hosting (VITE_BASE_PATH=/cp-bench/) loads and executes cleanly", async ({
    page,
  }) => {
    const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "cp-bench-subpath-"));
    const tmpDist = path.join(tmpRoot, "dist");
    let subpathServer: StaticServerHandle | null = null;

    try {
      execSync(`npx vite build --outDir "${tmpDist}"`, {
        cwd: WEB_DIR,
        env: { ...process.env, VITE_BASE_PATH: "/cp-bench/" },
        stdio: "pipe",
      });

      subpathServer = await startStaticServer(tmpDist, {
        mountPrefix: "/cp-bench/",
      });

      const tracker = attachPageMonitors(page);
      await waitForInitialCatalog(page, subpathServer.url);
      await setCodeMirrorValue(page, "editor-solution-a", TWO_SUM_LINEAR);
      await configureOptions(page, {
        sizes: "250, 500, 1000, 2000",
        strata: ["random"],
        samples: 5,
        warmup: 1,
        profile: false,
      });
      await runAndAwaitResults(page);
      const report = (await downloadJsonReport(page)) as Record<string, any>;
      expect(report.schema_version).toBe("1.0");
      expect(report.validation_passed).toBe(true);

      // Verify requests stayed under /cp-bench/ subpath
      const assetReqs = tracker.requestedUrls.filter((u) =>
        u.startsWith(`http://127.0.0.1:${subpathServer!.port}`),
      );
      expect(assetReqs.length).toBeGreaterThan(5);
      for (const reqUrl of assetReqs) {
        const pathname = new URL(reqUrl).pathname;
        expect(pathname.startsWith("/cp-bench/")).toBe(true);
      }

      tracker.assertClean();
      tracker.dispose();
    } finally {
      await subpathServer?.close();
      fs.rmSync(tmpRoot, { recursive: true, force: true });
    }
  });
});
