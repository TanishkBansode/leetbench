import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const webDir = path.resolve(__dirname, "..");
const srcDir = path.join(webDir, "node_modules", "pyodide");
const destDir = path.join(webDir, "public", "pyodide");

const CORE_FILES = [
  "pyodide.mjs",
  "pyodide.js",
  "pyodide.asm.wasm",
  "pyodide.asm.js",
  "python_stdlib.zip",
  "pyodide-lock.json",
];

if (!fs.existsSync(srcDir)) {
  console.error(`Pyodide source directory not found: ${srcDir}`);
  process.exit(1);
}

fs.mkdirSync(destDir, { recursive: true });

// Remove any stale files not in CORE_FILES
for (const entry of fs.readdirSync(destDir)) {
  if (!CORE_FILES.includes(entry)) {
    fs.rmSync(path.join(destDir, entry), { recursive: true, force: true });
  }
}

for (const file of CORE_FILES) {
  const srcPath = path.join(srcDir, file);
  const destPath = path.join(destDir, file);
  if (!fs.existsSync(srcPath)) {
    console.error(`Required Pyodide core file missing: ${srcPath}`);
    process.exit(1);
  }
  const srcStat = fs.statSync(srcPath);
  const destExists = fs.existsSync(destPath);
  const destStat = destExists ? fs.statSync(destPath) : null;
  if (
    !destStat ||
    destStat.size !== srcStat.size ||
    destStat.mtimeMs < srcStat.mtimeMs
  ) {
    fs.copyFileSync(srcPath, destPath);
  }
}

console.log(`Copied ${CORE_FILES.length} core Pyodide files to ${destDir}`);
