// Serves a built site for the browser checks: node serve.ts <port> [folder].
// The build uses full addresses, so they are pointed here.
import { createServer } from "node:http";
import { existsSync, readFileSync, statSync } from "node:fs";
import { extname, normalize } from "node:path";
import { publicDir, siteUrl } from "./report.ts";

const port = Number(process.argv[2]);
const root = process.argv[3] ?? publicDir;
const types: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css",
  ".js": "text/javascript",
  ".json": "application/json",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".gif": "image/gif",
  ".ico": "image/x-icon",
  ".woff2": "font/woff2",
  ".xml": "application/xml",
};

createServer((request, response) => {
  const path = normalize(decodeURIComponent(new URL(request.url ?? "/", "http://localhost").pathname));
  let file = `${root}/${path}`;
  if (existsSync(file) && statSync(file).isDirectory()) file += "/index.html";
  if (path.includes("..") || !existsSync(file)) {
    response.writeHead(404).end();
    return;
  }
  const type = types[extname(file)] ?? "application/octet-stream";
  const body = readFileSync(file);
  response.writeHead(200, { "content-type": type });
  response.end(type.startsWith("text/") ? body.toString("utf8").replaceAll(siteUrl, `http://localhost:${port}/`) : body);
}).listen(port);
