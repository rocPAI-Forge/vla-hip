// node export-tabs.mjs CANVAS.tsx OUT.html "TITLE" [zh-CN|en]: a canvas with tabs (the
// architecture canvas in docs/canvas) as one static HTML file, bundled with mock-tabs.jsx.
// On screen the tabs switch with a few lines of script; in print every tab is shown, each on its own page.
import { build } from "esbuild";
import { mkdirSync, rmSync, writeFileSync } from "fs";
import { createRequire } from "module";
import { dirname, join } from "path";
import { fileURLToPath } from "url";

const here = dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const [src, out, title, lang = "zh-CN"] = process.argv.slice(2);
if (!src || !out || !title) {
  console.error('usage: node export-tabs.mjs CANVAS.tsx OUT.html "TITLE" [zh-CN|en]');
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
  alias: { "cursor/canvas": join(here, "mock-tabs.jsx") },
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
.pill { display: inline-block; padding: 3px 12px; border: 1px solid #d0d7de; border-radius: 999px;
  font-size: 12.5px; color: #57606a; background: #ffffff; cursor: pointer; user-select: none; }
.pill.active { background: #1f2328; border-color: #1f2328; color: #ffffff; }
.callout { border: 1px solid #b6d4fe; background: #f1f7ff; border-radius: 6px; padding: 10px 14px; }
.callout-neutral { border-color: #d0d7de; background: #f6f8fa; }
.callout-title { font-weight: 600; margin-bottom: 4px; }
table { border-collapse: collapse; width: 100%; font-size: 12px; }
th, td { border-bottom: 1px solid #d8dee4; padding: 4px 8px; vertical-align: top; }
th { background: #f6f8fa; font-weight: 600; }
table.striped tbody tr:nth-child(even) td { background: #f6f8fa; }
hr { border: none; border-top: 1px solid #d8dee4; margin: 6px 0; width: 100%; }
svg text { font-family: inherit; }
@media screen and (max-width: 1100px) { .grid { display: block !important; } .grid > * { margin-bottom: 16px; } }
@media print {
  body { font-size: 12px; counter-reset: toc sec; }
  table { font-size: 11px; }
  main { max-width: none; padding: 0; }
  .stack { display: block !important; }
  .stack > * + * { margin-top: 10px; }
  .row { display: block !important; margin-top: 14px; }
  [data-tab-target] { display: block; margin: 3px 0; font-size: 13px; }
  [data-tab-target]::before { content: counter(toc) ". "; counter-increment: toc; }
  [data-tab-target] .pill, [data-tab-target] .pill.active { border: none; padding: 0; background: none; color: #1f2328; font-size: 13px; }
  [data-tab] { display: block !important; break-before: page; counter-increment: sec; }
  [data-tab]::before { content: counter(sec) ". " attr(data-title); display: block; font-size: 17px; font-weight: 600; margin: 0 0 10px; }
  svg { max-height: 172mm; }
  tr, .callout, svg { break-inside: avoid; }
  h2, h3 { break-after: avoid; }
}
@page { size: A4 landscape; margin: 8mm 10mm; }
`;

const js = `
document.querySelectorAll("[data-tab-target]").forEach(function (b) {
  b.addEventListener("click", function () {
    var id = b.getAttribute("data-tab-target");
    document.querySelectorAll("[data-tab]").forEach(function (p) {
      p.style.display = p.getAttribute("data-tab") === id ? "block" : "none";
    });
    document.querySelectorAll("[data-tab-target] .pill").forEach(function (q) {
      q.classList.toggle("active", q.parentNode === b);
    });
  });
});
`;

const html = `<!doctype html>
<html lang="${lang}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${title}</title>
<style>${css}</style>
</head>
<body><main>${body}</main>
<script>${js}</script>
</body>
</html>
`;
mkdirSync(dirname(out), { recursive: true });
writeFileSync(out, html);
console.log(`wrote ${out} (${html.length} bytes)`);
