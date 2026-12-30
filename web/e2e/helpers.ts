import { expect, type CDPSession, type Page, type Request, type Response } from "@playwright/test";
import fs from "node:fs";

export interface NetworkTracker {
  requestedUrls: string[];
  failedRequests: Array<{ url: string; reason: string }>;
  httpErrors: Array<{ url: string; status: number }>;
  consoleErrors: string[];
  pageErrors: string[];
  assertClean: () => void;
  dispose: () => void;
}

export function attachPageMonitors(page: Page): NetworkTracker {
  const requestedUrls: string[] = [];
  const failedRequests: Array<{ url: string; reason: string }> = [];
  const httpErrors: Array<{ url: string; status: number }> = [];
  const consoleErrors: string[] = [];
  const pageErrors: string[] = [];

  const onRequest = (req: Request) => {
    requestedUrls.push(req.url());
  };
  const onRequestFailed = (req: Request) => {
    failedRequests.push({
      url: req.url(),
      reason: req.failure()?.errorText || "unknown failure",
    });
  };
  const onResponse = (res: Response) => {
    if (res.status() >= 400) {
      httpErrors.push({ url: res.url(), status: res.status() });
    }
  };
  const onConsole = (msg: { type: () => string; text: () => string }) => {
    if (msg.type() === "error") {
      consoleErrors.push(msg.text());
    }
  };
  const onPageError = (err: Error) => {
    pageErrors.push(err.message);
  };

  page.on("request", onRequest);
  page.on("requestfailed", onRequestFailed);
  page.on("response", onResponse);
  page.on("console", onConsole);
  page.on("pageerror", onPageError);

  return {
    requestedUrls,
    failedRequests,
    httpErrors,
    consoleErrors,
    pageErrors,
    assertClean() {
      expect(failedRequests, `Unexpected failed network requests: ${JSON.stringify(failedRequests)}`).toEqual([]);
      expect(httpErrors, `Unexpected HTTP >= 400 responses: ${JSON.stringify(httpErrors)}`).toEqual([]);
      expect(consoleErrors, `Unexpected console.error messages: ${JSON.stringify(consoleErrors)}`).toEqual([]);
      expect(pageErrors, `Unexpected uncaught page errors: ${JSON.stringify(pageErrors)}`).toEqual([]);
    },
    dispose() {
      page.off("request", onRequest);
      page.off("requestfailed", onRequestFailed);
      page.off("response", onResponse);
      page.off("console", onConsole);
      page.off("pageerror", onPageError);
    },
  };
}

export async function waitForInitialCatalog(page: Page, path = "/"): Promise<void> {
  await page.goto(path, { waitUntil: "domcontentloaded" });
  await expect(page.getByTestId("selected-problem-title")).toContainText("#1 Two Sum", {
    timeout: 20_000,
  });
}

export async function setCodeMirrorValue(
  page: Page,
  editorTestId: string,
  code: string,
): Promise<void> {
  const cmContent = page.getByTestId(editorTestId).locator(".cm-content");
  await cmContent.waitFor({ state: "visible" });
  await cmContent.click();
  await page.keyboard.press("ControlOrMeta+a");
  await page.keyboard.press("Backspace");
  await page.keyboard.insertText(code);
  const nonEmptyLines = code
    .split("\n")
    .map((l) => l.trim())
    .filter((l) => l.length > 0);
  const anchorLine = nonEmptyLines[nonEmptyLines.length - 1] ?? "";
  if (anchorLine) {
    await expect(cmContent).toContainText(anchorLine);
  }
}

export interface RunOptionsInput {
  sizes?: string;
  strata?: string[];
  samples?: number;
  warmup?: number;
  seed?: number;
  timeoutS?: number;
  profile?: boolean;
  unordered?: boolean;
}

export async function configureOptions(
  page: Page,
  opts: RunOptionsInput,
): Promise<void> {
  const panel = page.getByTestId("options-panel");
  if (!(await panel.isVisible())) {
    await page.getByTestId("toggle-options-btn").click();
    await expect(panel).toBeVisible();
  }

  if (opts.sizes !== undefined) {
    await page.getByTestId("opt-sizes").fill(opts.sizes);
  }
  if (opts.samples !== undefined) {
    await page.getByTestId("opt-samples").fill(String(opts.samples));
  }
  if (opts.warmup !== undefined) {
    await page.getByTestId("opt-warmup").fill(String(opts.warmup));
  }
  if (opts.seed !== undefined) {
    await page.getByTestId("opt-seed").fill(String(opts.seed));
  }
  if (opts.timeoutS !== undefined) {
    await page.getByTestId("opt-timeout").fill(String(opts.timeoutS));
  }
  if (opts.profile !== undefined) {
    const cb = page.getByTestId("opt-profile");
    if ((await cb.isChecked()) !== opts.profile) {
      await cb.click();
    }
  }
  if (opts.unordered !== undefined) {
    const cb = page.getByTestId("opt-unordered");
    if ((await cb.isChecked()) !== opts.unordered) {
      await cb.click();
    }
  }
  if (opts.strata !== undefined) {
    const checkboxes = panel.locator(".strata-checks input[type='checkbox']");
    const count = await checkboxes.count();
    for (let i = 0; i < count; i++) {
      const cb = checkboxes.nth(i);
      const labelText = (await cb.locator("..").innerText()).trim();
      const shouldCheck = opts.strata.includes(labelText);
      if ((await cb.isChecked()) !== shouldCheck) {
        await cb.click();
      }
    }
  }
}

export async function runAndAwaitResults(
  page: Page,
  timeoutMs = 90_000,
): Promise<void> {
  await page.getByTestId("run-benchmark-btn").click();
  await expect(page.getByTestId("results-panel")).toBeVisible({ timeout: timeoutMs });
  await expect(page.getByTestId("run-benchmark-btn")).toBeEnabled({ timeout: 10_000 });
}

export async function downloadJsonReport(page: Page): Promise<Record<string, unknown>> {
  const [download] = await Promise.all([
    page.waitForEvent("download"),
    page.getByTestId("download-json-btn").click(),
  ]);
  const filePath = await download.path();
  if (!filePath) {
    throw new Error("Download path was null");
  }
  const raw = fs.readFileSync(filePath, "utf-8");
  return JSON.parse(raw) as Record<string, unknown>;
}

export async function setMode(page: Page, mode: "run" | "compare"): Promise<void> {
  const btn = page.getByTestId(mode === "run" ? "mode-run" : "mode-compare");
  await btn.click();
  await expect(btn).toHaveAttribute("aria-pressed", "true");
  if (mode === "compare") {
    await expect(page.getByTestId("editor-solution-b")).toBeVisible();
  }
}

async function openProblemDropdown(page: Page): Promise<void> {
  const menu = page.getByTestId("problem-picker-menu");
  if (!(await menu.isVisible())) {
    await page.getByTestId("problem-picker-trigger").click();
    await expect(menu).toBeVisible();
  }
}

export async function selectTier1Problem(page: Page, slug: string): Promise<void> {
  await openProblemDropdown(page);
  const item = page.getByTestId(`problem-item-${slug}`);
  if (!(await item.isVisible())) {
    await page.getByTestId("problem-search").fill(slug);
  }
  await expect(item).toBeVisible({ timeout: 20_000 });
  await item.click();
  await expect(page.getByTestId("problem-picker-menu")).toBeHidden();
}

export async function selectTier2Problem(page: Page, slug: string): Promise<void> {
  await openProblemDropdown(page);
  const search = page.getByTestId("problem-search");
  if (!(await search.isVisible())) {
    await page.getByRole("button", { name: /Back to problems/i }).click();
    await expect(search).toBeVisible();
  }
  await search.fill(slug);
  const item = page.getByTestId(`problem-item-${slug}`);
  await expect(item).toBeVisible({ timeout: 20_000 });
  await item.click();
  await expect(page.getByTestId("problem-picker-menu")).toBeHidden({ timeout: 20_000 });
}

export async function selectTier3Template(page: Page, name: string): Promise<void> {
  await openProblemDropdown(page);
  const tplBtn = page.getByTestId("open-templates-view-btn");
  if (await tplBtn.isVisible()) {
    await tplBtn.click();
  }
  const item = page.getByTestId(`template-item-${name}`);
  await expect(item).toBeVisible();
  await item.click();
  await expect(page.getByTestId("problem-picker-menu")).toBeHidden();
}

export async function selectExample(page: Page, id: string): Promise<void> {
  await openProblemDropdown(page);
  const exBtn = page.getByTestId("open-examples-view-btn");
  if (await exBtn.isVisible()) {
    await exBtn.click();
  }
  const item = page.getByTestId(`example-item-${id}`);
  await expect(item).toBeVisible();
  await item.click();
  await expect(page.getByTestId("problem-picker-menu")).toBeHidden();
}

export async function openBlankCustomProblem(page: Page): Promise<void> {
  await page.getByTestId("blank-custom-btn").click();
  await expect(page.getByTestId("editor-config-py")).toBeVisible();
  await expect(page.getByTestId("selected-problem-title")).toContainText("Custom Problem");
}

export async function assertFiveSectionResults(
  page: Page,
  report: Record<string, any>,
  mode: "run" | "compare",
): Promise<void> {
  expect(report.schema_version).toBe("1.0");
  expect(report.report_type).toBe(mode);

  // Section 1: Verdict & Overview Banner
  await expect(page.getByTestId("results-panel")).toBeVisible();
  await expect(page.getByTestId("verdict-banner")).toBeVisible();
  await expect(page.getByTestId("correctness-badge")).toBeVisible();
  await expect(page.getByTestId("browser-runtime-badge")).toBeVisible();

  // Section 2: Scaling SVG chart + scaling cards
  const scalingChart = page.getByTestId("scaling-chart");
  await expect(scalingChart).toBeVisible();
  await expect(scalingChart.locator("svg")).toBeVisible();
  expect(await scalingChart.locator("svg circle").count()).toBeGreaterThan(0);

  // Section 3 (Compare mode): Forest CI SVG chart + overall winner + A/A noise floor
  if (mode === "compare") {
    await expect(page.getByTestId("overall-winner-badge")).toBeVisible();
    await expect(page.getByTestId("aa-noise-floor")).toBeVisible();
    const forestChart = page.getByTestId("comparison-forest-chart");
    await expect(forestChart).toBeVisible();
    await expect(forestChart.locator("svg")).toBeVisible();
    expect(await forestChart.locator("svg circle").count()).toBeGreaterThan(0);
  }

  // Section 4: Measurements table
  const table = page.getByTestId("measurements-table");
  await expect(table).toBeVisible();
  expect(await table.locator("tbody tr").count()).toBeGreaterThan(0);

  // Section 5: Diagnostics, profiler, conclusions & text report toggle
  await expect(page.locator(".conclusions-list li").first()).toBeVisible();
  const toggleTextBtn = page.getByTestId("toggle-text-report-btn");
  await toggleTextBtn.click();
  await expect(page.getByTestId("text-report-view")).toBeVisible();
  await toggleTextBtn.click();
  await expect(page.getByTestId("text-report-view")).toBeHidden();
}

export async function getJsHeapUsedBytes(cdp: CDPSession): Promise<number> {
  const { metrics } = await cdp.send("Performance.getMetrics");
  const entry = metrics.find((m) => m.name === "JSHeapUsedSize");
  if (!entry) {
    throw new Error("JSHeapUsedSize metric not reported by CDP");
  }
  return entry.value;
}

export async function getWorkerPillMetrics(page: Page): Promise<{
  completedRunsSinceBoot: number;
  recycleCount: number;
  text: string;
}> {
  const pill = page.getByTestId("worker-status-pill");
  const title = (await pill.getAttribute("title")) ?? "";
  const text = await pill.innerText();
  const runsMatch = title.match(/Completed runs in current worker:\s*(\d+)\//);
  const recycleMatch = title.match(/Worker recycles:\s*(\d+)/);
  return {
    completedRunsSinceBoot: runsMatch ? Number(runsMatch[1]) : 0,
    recycleCount: recycleMatch ? Number(recycleMatch[1]) : 0,
    text,
  };
}
