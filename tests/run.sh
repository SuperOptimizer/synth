#!/bin/sh
# tests/run.sh [NAME..]: every quick test, on the CPU alone, no real CT, no network: about 15 minutes with 6 threads. MCCDIR and NWC (a built nwc) as for build.sh; PYTHON: with numpy, scipy and PIL
#   NAMES: roll crush render fray onfield rollvol make ladder cube bignet paint sheet critic measure text. LOGS: where what they say goes (out/tests). FULL=1: crush's longest case too
cd "$(dirname "$0")/.." || exit 2
: "${MCCDIR:?the folder of mcc}" "${PYTHON:=python3}" "${LOGS:=out/tests}"
export PY="$PYTHON" PYTHON MCUDA_BACKEND=cpu NWC_BACKEND=cpu NWC_CACHE="${NWC_CACHE:-$PWD/out/cache}" NWC_TUNE=0 NWC_SEARCH=0 OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}" GPU=
[ -n "${FULL:-}" ] || export SHORT=1
mkdir -p "$LOGS" "$NWC_CACHE"; bad=0; t0=$(date +%s)
for t in ${*:-roll crush render fray onfield rollvol make ladder cube bignet paint sheet critic measure text}; do
  case $t in cube|bignet|paint|sheet|critic) [ -n "${NWC:-}" ] || { echo "$t: left out, NWC (a built nwc) is not given"; continue; } ;; esac
  a=$(date +%s)
  if [ "$t" = ladder ]; then "$PYTHON" tools/ladder.py test; else sh "tests/$t.sh"; fi > "$LOGS/$t.log" 2>&1 && r=ok || { r=FAILED; bad=$((bad + 1)); }
  echo "$t: $r, $(($(date +%s) - a)) s"; [ $r = ok ] || tail -5 "$LOGS/$t.log"
done
echo "all: $bad failed, $(($(date +%s) - t0)) s"; [ $bad = 0 ]
