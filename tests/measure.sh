#!/bin/sh
# measure.sh: the real side's tools: measure.py against figures known by formula, the ladder's score on made-up fibres, the lists of real boxes, and that reserved scans are refused.
#   GPU=1: styles.py's search as well, on styles whose dials are known (10 minutes; GPULOCK: a file to hold with flock meanwhile). PY: a python with numpy and scipy. No real CT is fetched.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python3} O=${O:-out/tm} bad=0
mkdir -p "$O"
t() { echo "$1"; shift; "$@" || { echo "FAILED: $*"; bad=1; }; }
t "measure.py on boxes made by formula" "$PY" tests/measure_check.py "$O"
t "the ladder's score" "$PY" tools/ladder.py test
t "the lists of real boxes" "$PY" tools/realbox.py check
t "reserved scans are refused" "$PY" -c '
import sys; sys.path.insert(0, "tools"); from vcbox import allowed, GP   # the rule alone: nothing is fetched
v = lambda s, u: f"{s}/volumes/{u}-masked.zarr"; bad = 0
no = [(v(s, g[0] + "-x"), 0, g[1] + 1) for s, g in GP.items()] + [(v(s, g[0] + "-x"), 2, g[1] // 4 + 1) for s, g in GP.items()] + [(v(s, "19990101000000-x"), 0, 128) for s in GP] + [(v("PHerc0332", "20251211183505-2.399um-0.2m-78keV"), 0, 128), (v("PHerc0172", "20241024131838-7.910um-53keV"), 0, 128)]
for a in no:
    if not allowed(*a, False): bad = 1; print("  NOT REFUSED", *a)
print(f"  {len(no)} places of {len(GP)} prize scrolls, the test scroll and a DLS scan"); sys.exit(bad)'
if [ -n "$GPU" ]; then
  for p in roll breakup render; do sh build.sh $p; done
  for u in 2.4 9.6; do t "styles.py finds known dials again, $u um" env GPU="${GPULOCK:+flock $GPULOCK timeout 118}" "$PY" tools/styles.py check $u "$O/s$u"; done
fi
[ $bad = 0 ] && echo "measure: ok"
exit $bad
