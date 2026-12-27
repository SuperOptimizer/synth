#!/bin/sh
# measure.sh: the real side's tools: measure.py against figures known by formula, the ladder's score on made-up fibres, the lists of real boxes, and that reserved scans are refused.
#   GPU=1: styles.py's search as well, on styles whose dials are known (10 minutes; GPULOCK: a file to hold with flock meanwhile). PY: a python with numpy and scipy. No real CT is fetched.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python3} O=${O:-out/tm} bad=0
mkdir -p "$O"
t() { echo "$1"; shift; "$@" || { echo "FAILED: $*"; bad=1; }; }
t "measure.py on boxes made by formula" "$PY" tests/measure_check.py "$O"
t "solid ground without layers" "$PY" -W ignore -c '
import sys, numpy as np; sys.path.insert(0, "tools"); import measure as M; from scipy.ndimage import gaussian_filter as G
x = np.random.default_rng(0).standard_normal((160,) * 3).astype("f4"); n, l = G(x, 1.), G(x, (1.5, 14, 14)); n, l = 110 + 8 * n / n.std(), 110 + 8 * l / l.std(); q = [M.bare(v.astype("f4"), 45., 115.)["bare"] for v in (n, l, np.where(np.arange(160) < 80, n, l))]; print("  bare places: noise %.0f %%, layers %.0f, half and half %.0f" % tuple(q)); assert q[0] > 85 and q[1] < 2 and 30 < q[2] < 60'
t "the ladder's score" "$PY" tools/ladder.py test
t "packs of sheets, two at a known angle" "$PY" -W ignore -c '
import sys, numpy as np; sys.path.insert(0, "tools"); import packs as K
um = 38.4; n = 512; y, x = np.mgrid[:n, :n] * um / 1e3; m = n * um / 2e3; g = np.random.default_rng(1); q = lambda t: np.sin(np.radians(t)) * x + np.cos(np.radians(t)) * y
for a, b, packs in ((0, 0, 1), (20, 40, 1), (0, 60, 2), (-30, 30, 2), (10, 100, 2)):   # sheets 157 um apart in a disc of 17.7 mm, its halves at a and b degrees
    f = 60 + 100 * ((np.where(x < m, q(a), q(b)) / .157) % 1 < .68) + g.normal(0, 8, x.shape); v = dict(zip(K.KEYS, K.layers(np.where(np.hypot(x - m, y - m) < m * .9, f, 60).clip(1, 255).astype("u1")[None], um, "")[0])); got = round(v["packs"] * v["mm2"] / 100)
    print(f"  {a} and {b} degrees: {got} packs, turn {v['"'jump'"']:.0f}, crease {v['"'crease'"'] * v['"'mm2'"'] / 100:.1f} mm"); assert got == packs and (packs == 1 or abs(v["jump"] - (b - a)) < 6 and abs(v["crease"] * v["mm2"] / 100 / .785 - 17.4) < 2)'
t "the lists of real boxes" "$PY" tools/realbox.py check
t "an old box found again in a new reconstruction" "$PY" -W ignore tests/newscan_check.py "$O/new"
t "the drawn boxes the painter is judged on" "$PY" tests/judgeset_check.py "$O/judgeset"
t "cubes of turns joined into one field" "$PY" -W ignore tests/turnjoin_check.py "$O/join"
t "reserved scans are refused" "$PY" -c '
import sys; sys.path.insert(0, "tools"); from vcbox import allowed, GP, NEW   # the rule alone: nothing is fetched
v = lambda s, u: f"{s}/volumes/{u}-masked.zarr"; bad = 0
no = [(v(s, g[0] + "-x"), 0, g[1] + 1) for s, g in GP.items()] + [(v(s, g[0] + "-x"), 2, g[1] // 4 + 1) for s, g in GP.items()] + [(v(s, "19990101000000-x"), 0, 128) for s in GP] + [(v(s, g[0] + "-x"), 0, g[1] + 1) for s, g in NEW.items()] + [(v(s, g[0] + "-x"), 2, g[1] // 4 + 1) for s, g in NEW.items()] + [(v(s, g[0] + "0-x"), 0, 128) for s, g in NEW.items()] + [(v("PHerc0332", "20251211183505-2.399um-0.2m-78keV"), 0, 128), (v("PHerc0172", "20241024131838-7.910um-53keV"), 0, 128)]
for a in no:
    if not allowed(*a, False): bad = 1; print("  NOT REFUSED", *a)
print(f"  {len(no)} places of {len(GP)} prize scrolls, the test scroll and a DLS scan"); sys.exit(bad)'
if [ -n "$GPU" ]; then
  for p in roll breakup render; do sh build.sh $p; done
  for u in 2.4 9.6; do t "styles.py finds known dials again, $u um" env GPU="${GPULOCK:+flock $GPULOCK timeout 118}" "$PY" tools/styles.py check $u "$O/s$u"; done
fi
[ $bad = 0 ] && echo "measure: ok"
exit $bad
