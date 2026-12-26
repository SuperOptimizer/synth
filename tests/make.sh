#!/bin/sh
# tests/make.sh: make.sh from seed to boxes on a tiny scroll, on the CPU: stopped in the middle of the crush and gone on with, run again without work, another seed refused. MCCDIR as for build.sh. NET, NWC and PYTHON: a painter.net, painted too
set -e
cd "$(dirname "$0")/.."; T=out/maketest; rm -rf out/maketest; mkdir -p out
export MCUDA_BACKEND=cpu MCUDA_THREADS="${MCUDA_THREADS:-6}" ROLL="--turns 5 --mm-high 6 --thick .1 --pitch .17 --core 2" CRUSH="--loads side=.2:angle=30,shrink=.04:z=.3 --rest 40" PAD=1.2 RENDER= UMS="9.6 2.4" BOXES=2 SIDE=64
[ -n "${NOBUILD:-}" ] || sh build.sh roll crush cross breakup boxes render; export NOBUILD=1
fail() { echo "FAIL: $*"; exit 1; }
sh make.sh $T/a 5 > $T.log 2>&1 || { cat $T.log; fail "make.sh"; }
grep -qx "crossings 0" $T/a/B.cross || fail "no crossings test"
[ "$(wc -l < $T/a/boxes.txt)" = 4 ] || fail "not four boxes"
while read -r b; do for f in ct.u8 T.f32 ph.f32 n.i8 m.u8 see.u8; do [ -s "$b/$f" ] || fail "$b has no $f"; done; done < $T/a/boxes.txt
STINT=1 sh make.sh $T/b 5 > $T.log 2>&1 || { cat $T.log; fail "make.sh in stints"; }
grep -q "stopped at step" $T/b/crush.txt || echo "(the crush was done before its first stint ended)"
for f in B.scr simple-9.6/001/ct.u8 simple-2.4/001/T.f32; do cmp $T/a/$f $T/b/$f || fail "in stints: other bytes"; done; echo "ok: in stints the same bytes"
rm $T/b/simple-9.6/done $T/b/simple-9.6/001/box.txt; cp $T/b/simple-9.6/001/ct.u8 $T/ct; sh make.sh $T/b 5 > $T.log 2>&1; grep -q "render: *1 boxes" $T.log || { cat $T.log; fail "did not draw just the box that was missing"; }; cmp $T/ct $T/b/simple-9.6/001/ct.u8; echo "ok: a box that is missing is made again, the same"
sh make.sh $T/b 5 > $T.log 2>&1; grep -qE "roll|crush|render" $T.log && fail "work done twice"; ! sh make.sh $T/b 6 > $T.log 2>&1 || fail "another scroll in the same folder"; echo "ok: nothing is done twice, another scroll is refused"
echo "make: ok"
