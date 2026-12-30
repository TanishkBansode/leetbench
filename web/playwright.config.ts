import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { chromium, defineConfig } from "@playwright/test";

function resolveChromiumExecutable(): string | undefined {
  const envPath = process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH;
  if (envPath && fs.existsSync(envPath)) {
    return envPath;
  }

  try {
    const defaultPath = chromium.executablePath();
    if (defaultPath && fs.existsSync(defaultPath)) {
      return defaultPath;
    }
  } catch {
    // Fall back to cached browser scan below.
  }

  const cacheRoots = [
    process.env.PLAYWRIGHT_BROWSERS_PATH,
    path.join(os.homedir(), "Library", "Caches", "ms-playwright"),
    path.join(os.homedir(), ".cache", "ms-playwright"),
  ].filter((d): d is string => Boolean(d) && fs.existsSync(d));

  for (const root of cacheRoots) {
    let entries: string[] = [];
    try {
      entries = fs.readdirSync(root).sort().reverse();
    } catch {
      continue;
    }

    for (const entry of entries) {
      if (entry.startsWith("chromium_headless_shell-")) {
        const candidates = [
          path.join(root, entry, "chrome-headless-shell-mac-arm64", "chrome-headless-shell"),
          path.join(root, entry, "chrome-headless-shell-mac-x64", "chrome-headless-shell"),
          path.join(root, entry, "chrome-headless-shell-linux", "chrome-headless-shell"),
          path.join(root, entry, "chrome-linux", "headless_shell"),
        ];
        for (const cand of candidates) {
          if (fs.existsSync(cand)) return cand;
        }
      }
      if (entry.startsWith("chromium-")) {
        const candidates = [
          path.join(
            root,
            entry,
            "chrome-mac-arm64",
            "Google Chrome for Testing.app",
            "Contents",
            "MacOS",
            "Google Chrome for Testing",
          ),
          path.join(
            root,
            entry,
            "chrome-mac",
            "Google Chrome for Testing.app",
            "Contents",
            "MacOS",
            "Google Chrome for Testing",
          ),
          path.join(root, entry, "chrome-linux", "chrome"),
        ];
        for (const cand of candidates) {
          if (fs.existsSync(cand)) return cand;
        }
      }
    }
  }

  const systemChrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
  if (fs.existsSync(systemChrome)) {
    return systemChrome;
  }

  return undefined;
}

const executablePath = resolveChromiumExecutable();

export default defineConfig({
  testDir: "./e2e",
  testMatch: "**/*.spec.ts",
  timeout: 120_000,
  expect: {
    timeout: 30_000,
  },
  fullyParallel: false,
  workers: 1,
  retries: 0,
  reporter: [["list"]],
  use: {
    headless: true,
    acceptDownloads: true,
    viewport: { width: 1440, height: 960 },
    launchOptions: executablePath ? { executablePath } : undefined,
    trace: "off",
  },
});
