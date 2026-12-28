#!/bin/sh
# refine.sh: the refiner (src/refine.h) on the CPU with made-up boxes (no real CT, no network, no GPU): it trains, stops and goes on, and its net is used like a painter's; it cannot change what is wide, however wild its answer.
# Needs what tests/paint.sh needs. Some six minutes.
set -e
cd "$(dirname "$0")/.."
: "${PY:=python3}" "${NWC:?a built nwc}" "${T:=out/trefine}"
export NWC_BACKEND=cpu MCUDA_BACKEND=cpu NWC_TUNE=0 NWC_SEARCH=0 NWC_THREADS="${NWC_THREADS:-4}" OPENBLAS_NUM_THREADS=2
P=out/paint; [ -e $P ] || P=out/paint.exe; n=0
ok() { n=$((n + 1)); echo "ok $n: $1"; }
no() { if "$@" > "$T/no.log" 2>&1; then echo "FAIL: should have been refused: $*"; exit 1; fi; }
[ -n "$NOBUILD" ] || sh build.sh paint
mkdir -p "$T"; C="$PY tools/paintcheck.py"
$C make "$T/a" --org 5,8,9 --n 128,160,160 --pitch .15; $C make "$T/b" --org 5,1,2 --n 128,160,160 --pitch .2
for q in "a one" "b two"; do k=${q% *} s=${q#* }; mkdir -p "$T/d/${s}_r6" "$T/d/${s}_r1" "$T/w/${s}_s1_0"; cp "$T/$k/ct.u8" "$T/d/${s}_r6/"; cp "$T/$k/ct.u8" "$T/d/${s}_r1/"; grep -v 'scroll\|grey' "$T/$k/box.txt" | tee "$T/d/${s}_r6/box.txt" > "$T/d/${s}_r1/box.txt"
  cp "$T/$k/ct.u8" "$T/$k/ph.f32" "$T/w/${s}_s1_0/"; sed 's/^grey .*/grey 56 132.5/' "$T/$k/box.txt" > "$T/w/${s}_s1_0/box.txt"; done
printf 'rank\tscroll\tvolume\tlevel\tum\tstyle\n' > "$T/list.tsv"
for r in 1 6; do printf "$r\tA\t1-9.362um-1.2m-113keV-masked.zarr\t0\t9.362\tone\n$r\tB\t2-8.640um-1.2m-116keV-masked.zarr\t0\t8.64\ttwo\n" >> "$T/list.tsv"; done
printf '%s\n%s two\n' "$T/w/one_s1_0" "$T/w/two_s1_0" > "$T/drawn"
rm -f "$T/r/critics.nwc" "$T/r/state.nwc" "$T/r/painter.net" "$T/r/store.u8" "$T/r0/state.nwc" "$T/wild/state.nwc"
re="$P refine --drawn $T/drawn --list $T/list.tsv --data $T/d --ranks 6-9 --batch 1 --patch 64 --width 8 --alone 2 --extra 1 --store 4 --say 1 --gauge 2"
$re --out "$T/r0" --steps 1 --alone 9 > "$T/r0.log"; "$P" "$T/w/one_s1_0" "$T/same" --net "$T/r0/painter.net" --style one > "$T/use0.log"
e=0; $re --out "$T/r" --teach 3 --batch 2 --seconds 0 > "$T/teach.log" || e=$?; [ $e = 3 ]; $re --out "$T/r" --teach 3 --batch 2 >> "$T/teach.log"; grep -q 'the critics go on from step 1' "$T/teach.log"; [ "$(grep -c . "$T/r/teach.tsv")" = 3 ]; [ ! -e "$T/r/state.nwc" ]
e=0; $re --out "$T/r" --steps 4 --seconds 0 > "$T/re.log" || e=$?; [ $e = 3 ]; $re --out "$T/r" --steps 4 >> "$T/re.log"
grep -q '^2 boxes' "$T/re.log"; grep -q 'the critics have learned the drawing for 3 steps' "$T/re.log"; grep -q 'going on from step 1, 1 pairs in the store' "$T/re.log"; awk -F'\t' 'NR > 1 && !/^#/ { n++; if ($2 > 0 && $4 > 0) c++; if ($14 > 0) e++; if ($10 > 0) r++ } END { exit !(n == 4 && c >= 3 && e >= 3 && r >= 2) }' "$T/r/loss.tsv"
ok "the critics learn first, alone; it trains with both critics and the store, stops with code 3, goes on where it stopped with its store, and reads only the ranks asked for"
$re --out "$T/wild" --steps 5 --lr .6 --push 20 --keep 0 > "$T/wild.log"
"$P" "$T/w/one_s1_0" "$T/wide" --net "$T/wild/painter.net" --style one > "$T/use.log"; printf '%s %s two 5\n' "$T/w/two_s1_0" "$T/wide2" > "$T/jobs"; "$P" many "$T/jobs" --net "$T/wild/painter.net" >> "$T/use.log"
"$PY" - "$T" <<'X'
import sys, numpy as np
from scipy.ndimage import gaussian_filter as G
T = sys.argv[1]; n = (128, 160, 160); f = lambda p: np.fromfile(f"{T}/{p}/ct.u8", np.uint8).reshape(n).astype("f4")
a = f("w/one_s1_0"); d = np.abs(f("same") - a); assert d.max() <= 1, ("a net that has not learned must leave the drawing as it is", d.max())
for x, y in (("wide", "w/one_s1_0"), ("wide2", "w/two_s1_0")):
    d = f(x) - f(y); r = d.std(); w = G(d, 8)[24:-24, 24:-24, 24:-24]; print(x, "change, greys rms", round(float(r), 2), "of it wider than 8 voxels' blur", round(float(w.std()), 3), "mean", round(float(w.mean()), 3)); assert r > 2, "the wild net changed next to nothing: the test says nothing"
    assert w.std() < .1 * r and abs(w.mean()) < .1 * r, "something wide has changed"
X
cmp "$T/w/one_s1_0/ph.f32" "$T/wide/ph.f32"; ok "a net that has learned nothing gives the drawing back; a wild one changes much, but nothing that is wide; labels go along unchanged"
no "$P" "$T/w/one_s1_0" "$T/x" --net "$T/wild/painter.net" --style three; grep -q 'no such style' "$T/no.log"; sed 's/\tA\t/\tPHerc0841\t/' "$T/list.tsv" > "$T/bad.tsv"
no $P refine --drawn "$T/drawn" --list "$T/bad.tsv" --data "$T/d" --out "$T/x" --patch 64; grep -q 'scroll of the ladder' "$T/no.log"; ok "an unknown look and a scroll of the ladder are refused"
echo "refine: all $n passed"
