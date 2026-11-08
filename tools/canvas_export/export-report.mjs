// node export-report.mjs CANVAS.tsx OUT.html "TITLE" [zh-CN|en]: a one-page canvas (the reports
// in docs/perf) as one static HTML file. The canvas is bundled with mock-report.jsx standing in
// for cursor/canvas and rendered once with React's server renderer; export.sh also prints it to PDF.
import { build } from "esbuild";
import { mkdirSync, rmSync, writeFileSync } from "fs";
import { createRequire } from "module";
import { dirname, join } from "path";
import { fileURLToPath } from "url";

const here = dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const [src, out, title, lang = "zh-CN"] = process.argv.slice(2);
if (!src || !out || !title) {
  console.error('usage: node export-report.mjs CANVAS.tsx OUT.html "TITLE" [zh-CN|en]');
  process.exit(1);
}
const fonts = lang === "en"
  ? `"Noto Sans", "Segoe UI", "Helvetica Neue", Arial, "Noto Sans CJK SC", sans-serif`
  : `"Noto Sans CJK SC", "Noto Sans SC", "Microsoft YaHei", "PingFang SC", "Segoe UI", sans-serif`;

// next to node_modules, so that the bundle's require("react") finds this directory's React
const bundle = join(here, `.bundle-${process.pid}.cjs`);
await build({
  entryPoints: [src],
  bundle: true,
  format: "cjs",
  platform: "node",
  outfile: bundle,
  jsx: "automatic",
  alias: { "cursor/canvas": join(here, "mock-report.jsx") },
  external: ["react", "react/jsx-runtime", "react-dom", "react-dom/server"],
  logLevel: "warning",
});

const React = require("react");
const { renderToStaticMarkup } = require("react-dom/server");
let body;
try {
  body = renderToStaticMarkup(React.createElement(require(bundle).default));
} finally {
  rmSync(bundle, { force: true });
}

const css = `
:root { color-scheme: light; }
* { box-sizing: border-box; }
body { margin: 0; background: #ffffff; color: #1f2328;
  font-family: ${fonts};
  font-size: 13px; line-height: 1.55; }
main { max-width: 1280px; margin: 0 auto; padding: 28px 32px 40px; }
h1 { font-size: 22px; line-height: 1.3; margin: 0; font-weight: 600; }
h2 { font-size: 16px; line-height: 1.35; margin: 6px 0 0; font-weight: 600; }
h3 { font-size: 14px; line-height: 1.4; margin: 0; font-weight: 600; }
p.text { margin: 0; }
.size-small { font-size: 11.5px; line-height: 1.5; }
.tone-secondary { color: #57606a; }
.tone-tertiary { color: #6e7781; }
.stat { min-width: 160px; flex: 1 1 0; }
.stat-value { font-size: 22px; font-weight: 600; line-height: 1.2; }
.stat-label { font-size: 11.5px; color: #57606a; margin-top: 2px; }
.callout { border: 1px solid #b6d4fe; background: #f1f7ff; border-radius: 6px; padding: 10px 14px; }
.callout-title { font-weight: 600; margin-bottom: 4px; }
table { border-collapse: collapse; width: 100%; font-size: 12px; }
th, td { border-bottom: 1px solid #d8dee4; padding: 4px 8px; vertical-align: top; }
th { background: #f6f8fa; font-weight: 600; }
tr.tone-success td { background: #eef8f1; }
hr { border: none; border-top: 1px solid #d8dee4; margin: 6px 0; width: 100%; }
.bars { display: flex; flex-direction: column; gap: 6px; }
.bar-row { display: flex; align-items: center; gap: 8px; }
.bar-label { flex: 0 0 200px; font-size: 12px; }
.bar-track { flex: 1 1 auto; display: flex; align-items: center; gap: 6px; }
.bar { flex: none; height: 14px; background: #0969da; border-radius: 2px; }
.bar-value { font-size: 11.5px; color: #57606a; white-space: nowrap; }
@media screen and (max-width: 1100px) { .grid { display: block !important; } .grid > * { margin-bottom: 16px; } }
@media print {
  body { font-size: 12.5px; }
  table { font-size: 11.5px; }
  table.small { break-inside: avoid; }
  table.cols-6 th:nth-child(1) { width: 15%; }
  table.cols-6 th:nth-child(3) { width: 25%; }
  main { max-width: none; padding: 0; }
  .grid { display: block !important; }
  .grid > * { margin-bottom: 14px; }
  .stack { display: block !important; }
  .stack > * + * { margin-top: 10px; }
  tr, .stat, .callout, .bar-row { break-inside: avoid; }
  h2, h3 { break-after: avoid; }
}
@page { size: A4 landscape; margin: 8mm 10mm; }
`;

const html = `<!doctype html>
<html lang="${lang}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${title}</title>
<style>${css}</style>
</head>
<body><main>${body}</main></body>
</html>
`;
mkdirSync(dirname(out), { recursive: true });
writeFileSync(out, html);
console.log(`wrote ${out} (${html.length} bytes)`);
