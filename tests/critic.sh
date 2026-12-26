#!/bin/sh
# critic.sh: the critic on the CPU, with stand-in boxes made by formula (no real CT, no network, no GPU). Needs MCCDIR, NWC (built), NWC_MCC, NWC_CACHE, and PY: python with numpy, scipy and PIL.
# It proves the machinery: what an answer sees, that it learns, that marks in the grey do not get through the guards, that the map lies where the scores do. Not that a score on real CT is right.
set -e
cd "$(dirname "$0")/.."
: "${PY:=python3}" "${NWC:?a built nwc}" "${T:=out/tcritic}"
export NWC_BACKEND=cpu MCUDA_BACKEND=cpu NWC_TUNE=0 NWC_SEARCH=0 NWC_THREADS="${NWC_THREADS:-4}" OPENBLAS_NUM_THREADS=2
C=out/critic; [ -n "${NOBUILD:-}" ] || sh build.sh critic; [ -e $C ] || C=out/critic.exe; n=0
ok() { n=$((n + 1)); echo "ok $n: $1"; }
mkdir -p "$T"
for l in 1 2 3; do $C selftest --levels $l > "$T/self.log" || { cat "$T/self.log"; exit 1; }; tail -1 "$T/self.log"; done; ok "the pieces, and what an answer sees"

# boxes by formula: four 'scans'
i=0; rm -rf "$T/b"; mkdir -p "$T/b"
for s in A B C D; do i=$((i + 1)); for k in 1 2; do
  $PY tools/paintcheck.py make "$T/b/${s}_x_r$k" --org $((3 + i)),$((6 + k)),9 --n 80,96,96 --pitch .2 > /dev/null; done; done
i=0; : > "$T/same"
for s in A B C D; do for k in 1 2; do
  printf '%d\t%d\t%s_x\t%s\n' $((i / 2)) $((i % 2)) $s "$T/b/${s}_x_r$k" >> "$T/same"; done; i=$((i + 1)); done
tr="--fold 0 --levels 1 --width 8 --patch 24 --batch 8 --steps 200 --say 100 --tests 8 --lr 3e-3"
run() { o=$1 l=$2; shift 2; mkdir -p "$T/$o"; cp "$l" "$T/$o/list"; $C train "$l" --out "$T/$o/0" $tr "$@" > "$T/$o.log"; sed -n 's/^AUC: unseen \([0-9.]*\).*/\1/p' "$T/$o.log"; }
say() { awk -v a="$1" -v lo="$2" -v hi="$3" -v w="$4" 'BEGIN { print w, a; exit !(a >= lo && a <= hi) }'; }
a=$(run bare "$T/same" --guard 0 --plant grey); say "$a" .8 1 "another gain and offset, guards off:"
a=$(run kept "$T/same" --plant grey); say "$a" .3 .7 "the same, guards on:"; ok "it learns, and a mark in the grey is found without the guards and not with them"
$C maps "$T/same" "$T/bare/maps" --net "$T/bare/0/critic.net" --fold 0 --patch 48 --draws 1 --plant grey > "$T/maps.log"
$PY tools/critic.py score "$T/bare" | tee "$T/score.log"
$PY - "$T" <<'X'
import sys, numpy as np
sys.path.insert(0, "tools"); import critic as c
D = c.maps(sys.argv[1] + "/bare/maps"); o, r = (np.nanmean([np.nanmean(d["m"]) for d in D.values() if d["kind"] == k]) for k in (1, 0))
print("mean answer, marked %.2f, not marked %.2f" % (o, r)); sys.exit(not o > r + .5)
X
$PY tools/critic.py worst "$T/bare" "$T/w" --by "$T/bare" --n 4 > "$T/worst.log"; [ -s "$T/w-ours1.jpg" ] && [ -s "$T/w-real.jpg" ]; $PY tools/critic.py inside --real "$T"/b/A_x_r? --at .5,1.01 --all 1 | grep -q "A_x real"; ok "maps, scores and pictures agree with each other"
$PY tools/shapes.py measure "$T/bare" "$T/sh.tsv" --per 10 --mm .3 --procs 2 && $PY tools/shapes.py weigh "$T/sh.tsv" | grep -q "^pitch "; ok "shapes are measured"
sed 's/^um .*/&\nreal PHerc0332/' "$T/b/A_x_r1/box.txt" > "$T/x"; mkdir -p "$T/bad"; cp "$T/b/A_x_r1/ct.u8" "$T/bad/"; cp "$T/x" "$T/bad/box.txt"; printf '0\t0\tA_x\t%s\n' "$T/bad" > "$T/badlist"
if $C view "$T/badlist" "$T/v" > "$T/no.log" 2>&1; then echo "FAIL: PHerc0332 was taken"; exit 1; fi; grep -q 'test scroll' "$T/no.log"; ok "PHerc0332 is refused"
