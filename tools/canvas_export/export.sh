#!/bin/bash
# A Cursor canvas (.canvas.tsx) as one static HTML file and an A4 landscape PDF, the way the
# reports in docs/perf and docs/architecture were made:
#
#   tools/canvas_export/export.sh report|tabs CANVAS OUT TITLE [zh-CN|en]
#
# writes OUT.html and OUT.pdf. report: a one-page canvas (export-report.mjs); tabs: a canvas
# whose tabs switch with a few lines of script on screen and print on pages of their own
# (export-tabs.mjs). The canvas may import only the cursor/canvas components that
# mock-report.jsx / mock-tabs.jsx stand in for. Needs Node 18 or later with this directory's
# packages (npm ci --prefix tools/canvas_export), WeasyPrint for the PDF (pip install
# weasyprint==70.0; WEASYPRINT names the binary, default weasyprint), and for Chinese pages the
# Noto Sans CJK SC font.
set -euo pipefail
here=$(dirname "$(readlink -f "$0")")
usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 1; }
[ $# -ge 4 ] && [[ $1 == report || $1 == tabs ]] || usage
[ -d "$here/node_modules" ] || { echo "export.sh: run npm ci --prefix $here first" >&2; exit 1; }
mode=$1 src=$2 out=$3 title=$4 lang=${5:-zh-CN}
node "$here/export-$mode.mjs" "$src" "$out.html" "$title" "$lang"
"${WEASYPRINT:-weasyprint}" -q "$out.html" "$out.pdf"
if command -v pdfinfo > /dev/null; then
    echo "wrote $out.pdf ($(pdfinfo "$out.pdf" | awk '/^Pages:/ {print $2}') pages)"
else
    echo "wrote $out.pdf"
fi
