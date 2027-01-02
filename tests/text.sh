#!/bin/sh
# text.sh: a text as a page of pen strokes, its tables, its measures, closed ground; with NWC also the ink net's program on the CPU. MCCDIR; PY: a python with numpy, scipy and PIL. No real map.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python3} O=${O:-out/tt} bad=0; case $(uname -s) in Linux) X= ;; *) X=.exe ;; esac; R="$(pwd -W 2>/dev/null || pwd)/out"
[ -e out/script$X ] || sh build.sh script
SCRIPT="$R/script$X" "$PY" -X utf8 tests/text_check.py "$O" || bad=1
if [ -n "${NWC:-}" ]; then
  [ -e out/ink2d$X ] || sh build.sh ink2d
  SCRIPT="$R/script$X" INK2D="$R/ink2d$X" "$PY" -X utf8 tests/ink2d_check.py "$O-ink2d" || bad=1
else echo "ink2d: left out, NWC (a built nwc) is not given"; fi
exit $bad
