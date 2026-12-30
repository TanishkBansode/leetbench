import fs from "node:fs";
import fsp from "node:fs/promises";
import http from "node:http";
import path from "node:path";

const MIME_TYPES: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".wasm": "application/wasm",
  ".zip": "application/zip",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".ico": "image/x-icon",
};

export interface StaticServerHandle {
  url: string;
  baseUrl: string;
  port: number;
  close: () => Promise<void>;
}

export async function startStaticServer(
  distDir: string,
  options?: { mountPrefix?: string },
): Promise<StaticServerHandle> {
  const rootDir = path.resolve(distDir);
  if (!fs.existsSync(rootDir)) {
    throw new Error(`Static dist directory does not exist: ${rootDir}`);
  }

  let prefix = options?.mountPrefix ?? "/";
  if (!prefix.startsWith("/")) prefix = `/${prefix}`;
  if (!prefix.endsWith("/")) prefix = `${prefix}/`;

  const server = http.createServer(async (req, res) => {
    try {
      const reqUrl = new URL(req.url ?? "/", "http://127.0.0.1");
      let pathname = decodeURIComponent(reqUrl.pathname);

      if (prefix !== "/") {
        const barePrefix = prefix.slice(0, -1);
        if (pathname === barePrefix) {
          res.writeHead(302, { Location: prefix });
          res.end();
          return;
        }
        if (!pathname.startsWith(prefix)) {
          res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
          res.end("Not Found");
          return;
        }
        pathname = pathname.slice(prefix.length - 1);
      }

      if (pathname === "/" || pathname === "") {
        pathname = "/index.html";
      }

      const relPath = pathname.replace(/^\/+/, "");
      const resolvedPath = path.resolve(rootDir, relPath);
      const rootWithSep = rootDir.endsWith(path.sep)
        ? rootDir
        : `${rootDir}${path.sep}`;

      if (resolvedPath !== rootDir && !resolvedPath.startsWith(rootWithSep)) {
        res.writeHead(403, { "Content-Type": "text/plain; charset=utf-8" });
        res.end("Forbidden");
        return;
      }

      let targetPath = resolvedPath;
      let stat = await fsp.stat(targetPath).catch(() => null);
      if (stat && stat.isDirectory()) {
        targetPath = path.join(targetPath, "index.html");
        stat = await fsp.stat(targetPath).catch(() => null);
      }

      if (!stat || !stat.isFile()) {
        res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
        res.end("Not Found");
        return;
      }

      const ext = path.extname(targetPath).toLowerCase();
      const contentType = MIME_TYPES[ext] ?? "application/octet-stream";
      const data = await fsp.readFile(targetPath);

      res.writeHead(200, {
        "Content-Type": contentType,
        "Content-Length": data.byteLength,
        "Cache-Control": "no-store",
      });
      if (req.method === "HEAD") {
        res.end();
      } else {
        res.end(data);
      }
    } catch (err) {
      res.writeHead(500, { "Content-Type": "text/plain; charset=utf-8" });
      res.end(err instanceof Error ? err.message : "Internal Server Error");
    }
  });

  await new Promise<void>((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", () => resolve());
  });

  const addr = server.address();
  if (!addr || typeof addr === "string") {
    throw new Error("Failed to resolve bound server address");
  }

  const origin = `http://127.0.0.1:${addr.port}`;
  const baseUrl = `${origin}${prefix}`;

  return {
    url: baseUrl,
    baseUrl,
    port: addr.port,
    close: () =>
      new Promise<void>((resolve, reject) => {
        server.close((err) => (err ? reject(err) : resolve()));
      }),
  };
}
