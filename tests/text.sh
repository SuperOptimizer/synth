#!/bin/sh
# text.sh: a text as a page of pen strokes, its tables, its measures, closed ground. MCCDIR; PY: a python with numpy, scipy and PIL. No net, no real map.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python3}; case $(uname -s) in Linux) X= ;; *) X=.exe ;; esac
[ -e out/script$X ] || sh build.sh script
SCRIPT="$(pwd -W 2>/dev/null || pwd)/out/script$X" "$PY" -X utf8 tests/text_check.py "${O:-out/tt}"
