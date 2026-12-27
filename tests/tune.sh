#!/bin/sh
# tune.sh: paint's tuning against a critic, on the CPU with made-up boxes (no real CT, no network, no GPU): the locks catch planted faults and let go what is free; a step runs, learns, goes on where it stopped.
# Needs what tests/paint.sh needs. Some three minutes.
set -e
cd "$(dirname "$0")/.."
: "${PY:=python3}" "${NWC:?a built nwc}" "${T:=out/ttune}"
export NWC_BACKEND=cpu MCUDA_BACKEND=cpu NWC_TUNE=0 NWC_SEARCH=0 NWC_THREADS="${NWC_THREADS:-4}" OPENBLAS_NUM_THREADS=2
P=out/paint; [ -e $P ] || P=out/paint.exe; n=0
ok() { n=$((n + 1)); echo "ok $n: $1"; }
no() { if "$@" > "$T/no.log" 2>&1; then echo "FAIL: should have been refused: $*"; exit 1; fi; }
[ -n "$NOBUILD" ] || sh build.sh paint
mkdir -p "$T"

# 1. the locks: narrow gaps and wide ones, R at s 3 and at s 6. locks.txt: PITCH S FAULT lock1 lock2 lock3 (means over the patches)
: > "$T/locks.txt"
for p in .2 .45; do
  "$PY" tests/tune_faults.py "$T/f$p" --pitch $p
  for s in 3 6; do for f in same grey fine s10 s20 s50 gone more gap; do
    printf '%s %s %s ' $p $s $f; "$P" locks "$T/f$p/box" "$T/f$p/$f" --patch 96 --rs $s | tail -1 | sed 's/.*mean: lock1 \([^ ]*\) lock2 \([^ ]*\) lock3 \(.*\)/\1 \2 \3/'
  done; done >> "$T/locks.txt"
done
cat "$T/locks.txt"
"$PY" - "$T/locks.txt" <<'X'
import sys
L = {(p, s, f): [float(v) for v in r] for p, s, f, *r in (l.split() for l in open(sys.argv[1]))}
cost = lambda k: L[k][0] + 10 * L[k][1] + 100 * L[k][2]          # as LOCKW in src/tune.h
for p in (".2", ".45"):
    for s in ("3", "6"):
        assert L[p, s, "same"] == [0, 0, 0], (p, s)
        for f in ("grey", "fine"): assert cost((p, s, f)) < .05, (p, s, f, "is free")
        for f in ("s50", "gone", "more"): assert cost((p, s, f)) > 3, (p, s, f, "must cost")
        assert L[p, s, "s50"][1] > .5 and L[p, s, "s10"][1] < .02, (p, s, "lock 2: half a spacing, a tenth")
assert L[".2", "6", "s20"][0] < 1 and L[".2", "6", "s20"][1] < .02, "a fifth of a spacing is nearly free at s 6"
assert L[".45", "3", "gap"][2] > .001 and L[".45", "3", "gone"][2] == 0, "a clump in a wide gap is lock 3's"
X
ok "swapped, lost and added sheets and a clump in a gap are caught; grey, fine detail and small shifts are free"

# 2. a step
C="$PY tools/paintcheck.py"
$C make "$T/a" --org 5,8,9 --n 128,160,160 --pitch .15; $C make "$T/b" --org 5,1,2 --n 128,160,160 --pitch .2
for q in "a one" "b two"; do k=${q% *} s=${q#* }; mkdir -p "$T/d/${s}_r1" "$T/w/${s}_s1_0"; cp "$T/$k/ct.u8" "$T/d/${s}_r1/"; grep -v 'scroll\|grey' "$T/$k/box.txt" > "$T/d/${s}_r1/box.txt"; cp "$T/$k/ct.u8" "$T/$k/ph.f32" "$T/w/${s}_s1_0/"
  sed 's/^grey .*/grey 56 132.5/' "$T/$k/box.txt" > "$T/w/${s}_s1_0/box.txt"; done   # the levels that the histogram gives the same picture as a real box: else ours have a tenth more papyrus everywhere, and the critic nothing to compare
"$PY" - "$T/d/one_r1/ct.u8" "$T/d/two_r1/ct.u8" <<'X'
import sys, numpy as np                     # lone zeros, as the new reconstructions have them: they must not count as masked ground
for f in sys.argv[1:]: a = np.fromfile(f, np.uint8); a[np.random.default_rng(3).random(a.size) < .003] = 0; a.tofile(f)
X
printf 'rank\tscroll\tvolume\tlevel\tum\tstyle\n1\tA\t1-9.362um-1.2m-113keV-masked.zarr\t0\t9.362\tone\n1\tB\t2-8.640um-1.2m-116keV-masked.zarr\t0\t8.64\ttwo\n' > "$T/list.tsv"
printf '%s\n%s two\n' "$T/w/one_s1_0" "$T/w/two_s1_0" > "$T/drawn"
rm -f "$T/net/state.nwc" "$T/net/painter.net" "$T/tuned/state.nwc" "$T/tuned/painter.net"
"$P" train --list "$T/list.tsv" --data "$T/d" --out "$T/net" --batch 2 --patch 32 --width 8 --lr 3e-3 --warm 5 --say 20 --steps 60 | tail -2
tu="$P tune --net $T/net/painter.net --drawn $T/drawn --list $T/list.tsv --data $T/d --batch 1 --patch 64 --alone 2 --gauge 2 --say 1 --save 100 --rs 3 --walk 5 --through 3"
$tu --out "$T/tuned" --steps 4 | tee "$T/tu.log"; $tu --out "$T/tuned" --steps 6 | tee -a "$T/tu.log"
grep -q 'going on from step 4' "$T/tu.log"; grep -q '^# step 6: papyrus in ours, painted' "$T/tuned/loss.tsv"; awk -F'\t' 'NR > 1 && !/^#/ { n++; if ($9 > 0) p++; if ($2 > 0) c++; if ($13 > 0) e++ } END { exit !(n == 6 && p == 4 && c >= 4 && e >= 4) }' "$T/tuned/loss.tsv"; no cmp "$T/net/painter.net" "$T/tuned/painter.net"
"$P" "$T/w/one_s1_0" "$T/painted" --net "$T/tuned/painter.net" --style one --seed 3 --tile 32 --halo 4 --ramp 8 --steps 2 > "$T/use.log"; ok "a step runs, the critic pulls after its time alone, takes steps of its own on what was painted before, it goes on where it stopped, and the tuned net paints"
echo one > "$T/leave"; $tu --out "$T/left" --steps 1 --leave "$T/leave" | grep -q '1 styles; 1 of 2 drawn'; ok "styles left to the judge are left out"
sed 's/\tA\t/\tPHerc0841\t/' "$T/list.tsv" > "$T/bad.tsv"; no $P tune --net "$T/net/painter.net" --drawn "$T/drawn" --list "$T/bad.tsv" --data "$T/d" --out "$T/x" --patch 64; grep -q 'scroll of the ladder' "$T/no.log"
echo "$T/d/one_r1 one" > "$T/bad"; no $P tune --net "$T/net/painter.net" --drawn "$T/bad" --list "$T/list.tsv" --data "$T/d" --out "$T/x" --patch 64; grep -q 'not a drawn box' "$T/no.log"; ok "a scroll of the ladder, and a real box in place of a drawn one, are refused"
echo "tune: all $n passed"
