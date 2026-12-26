#!/bin/sh
# tests/crush.sh [cross]: cross against exact fractions and planted crossings, then crush on small shapes (on the CPU: MCUDA_BACKEND=cpu). PYTHON: with numpy. MCCDIR as for build.sh
set -e
cd "$(dirname "$0")/.."; O=out/crushtest; mkdir -p $O
sh build.sh cross
"$MCCDIR/mcc" -std=c23 -Wall -Wextra -O2 -D_GNU_SOURCE -Iinclude -o out/crushmake tests/crushmake.c -lm
want() {   # want EXIT CROSSINGS NAME ARGS..: what cross has to say
  e=$1 n=$2 what=$3; shift 3; r=0; out/cross "$@" > $O/said || r=$?
  if [ $r = "$e" ] && { [ "$n" = - ] || grep -qx "crossings $n" $O/said; }; then echo "ok: $what"; else echo "FAILED: $what (exit $r)"; cat $O/said; exit 1; fi
}
m() { out/crushmake "$@"; }
"${PYTHON:-python3}" tests/crosscheck.py out/cross out/crushmake $O
m spiral $O/a.scr turns=10;              want 0 0 "a plain spiral" $O/a.scr;  want 1 0 "the spiral, asked for more room than it has" $O/a.scr --close 1.2
m spiral $O/a.scr turns=10 spike=.25;    want 1 10 "a point pushed through the next turn" $O/a.scr;  want 1 10 "the same without the grid" $O/a.scr --brute
m stack $O/a.scr spike=.3;               want 1 6 "a point that just touches the next sheet" $O/a.scr
m stack $O/a.scr spike=.29999;           want 0 0 "a point that just does not" $O/a.scr
m stack $O/a.scr gap=0 shift=0 n=9 nv=9; want 1 - "two sheets in one place" $O/a.scr
[ "${1:-}" != cross ] || exit 0

# crush: every run has to leave no crossing, the area within 2 %, no edge over 5 % longer, the turns as they were
sh build.sh crush
H=linux-x64; [ -d "$MCCDIR/$H" ] || H=windows-x64
"$MCCDIR/mcc" -std=gnu23 -Wall -Wextra -O2 -ffp-contract=off -D_GNU_SOURCE -Iinclude -isystem "$MCCDIR/$H/ext/include" -o out/crushnear tests/crushnear.cu -L"$MCCDIR/cuda/lib64" -L"$MCCDIR/$H/ext/lib" -lcudart -lblosc -lzstd -llz4 -lz -lm -lpthread
out/crushnear || { echo "FAILED: the closest places"; exit 1; }
export MCUDA_BACKEND="${MCUDA_BACKEND-cpu}" MCUDA_THREADS="${MCUDA_THREADS:-6}"
c() {   # c NAME IN LOADS ARGS..
  what=$1 in=$2 l=$3; shift 3
  out/crush $in $O/b.scr --seed 1 --loads "$l" "$@" > $O/said && out/cross $O/b.scr >> $O/said && "${PYTHON:-python3}" tests/crushstat.py $in $O/b.scr --ok >> $O/said || { echo "FAILED: $what"; cat $O/said; exit 1; }
  echo "ok: $what: $(grep -o 'area [0-9.]*' $O/said), $(grep -o 'least part of the two half thicknesses [0-9.]*' $O/said), $(grep -o 'after [0-9]* rounds' $O/said)"
}
F=tilt=0:ra=0:rb=0:crinkle=0
m stack $O/s.scr sheets=2 gap=.3 n=24 nv=24;         c "two sheets pushed together" $O/s.scr end=.8:steps=4:$F --rest 40
m stack $O/s.scr sheets=8 gap=.25 n=24 nv=24;        c "a flat stack" $O/s.scr end=.5:steps=8:$F --rest 40
m spiral $O/s.scr turns=4 r0=1.2 pitch=.24 high=6;   c "four turns from the side" $O/s.scr side=.5:angle=30:$F --rest 60
cp $O/b.scr $O/once.scr;                             c "the same again" $O/s.scr side=.5:angle=30:$F --rest 60
cmp $O/b.scr $O/once.scr; echo "ok: the same seed gives the same bytes"
out/crush $O/s.scr $O/b.scr --seed 1 --loads side=.5:angle=30:$F --rest 60 --ckpt $O/ck --stop 3 > /dev/null || true; out/crush $O/s.scr $O/b.scr --resume $O/ck > /dev/null
cmp $O/b.scr $O/once.scr; echo "ok: stopped after three steps and gone on: the same bytes"
for k in 1 2; do out/crush $O/s.scr $O/x.scr --seed $k --ckpt $O/ck2 --stop 1 2>/dev/null | grep '^load' | sed 's/^load .: [a-z]* \([0-9.]*\).*/\1/' > $O/dials$k || true; done
[ -s $O/dials1 ] && ! grep -qxFf $O/dials1 $O/dials2 || { echo "FAILED: neighbouring seeds share their loads"; exit 1; }; echo "ok: neighbouring seeds have loads of their own"
# pockets open while it is pressed and stay open; the sheets came 1.3 times as thick as their papyrus and are written as the papyrus is
P=side=.4:angle=30:$F,pocket=.6:z=.12:steps=12
out/crush $O/s.scr $O/x.scr --seed 1 --loads side=.4:angle=30:$F --rest 60 --pad 1.3 > /dev/null
c "pressed as thick sheets, with pockets" $O/s.scr $P --rest 60 --pad 1.3; cp $O/b.scr $O/once.scr
"${PYTHON:-python3}" tests/crushstat.py $O/s.scr $O/x.scr --pockets $O/b.scr 1.3 || { echo "FAILED: pockets"; exit 1; }
out/crush $O/s.scr $O/x.scr --seed 1 --loads side=.4:angle=30:$F --rest 60 --pad 1.6 > /dev/null; out/crush $O/s.scr $O/y.scr --seed 1 --loads side=.4:angle=30:$F --rest 60 --pad 1.6 --uneven 0 > /dev/null
"${PYTHON:-python3}" tests/crushstat.py $O/s.scr $O/x.scr --uneven $O/y.scr || { echo "FAILED: uneven sheets"; exit 1; }
# pressed on (--again): taken up again as it was left; the bends it lies in are its rest shape now, so the four turns ease by a part of the .24 mm between them. And between three faces that are not parallel
out/crush $O/x.scr $O/y.scr --seed 1 --pad 1.6 --again $O/s.scr --loads settle=1e-9:steps=1:$F --rest 10 > /dev/null
"${PYTHON:-python3}" -c "
import numpy as np, sys
f = lambda p: np.fromfile(p, '<f4', 3 * int(np.prod(np.fromfile(p, '<i8', 2, offset=16))), offset=256).reshape(-1, 3)
d = np.linalg.norm(f(sys.argv[1]) - f(sys.argv[2]), axis=1); assert np.median(d) < .06 and d.max() < .3, (np.median(d), d.max()); print(f'ok: pressed on by nothing it moves {1000 * np.median(d):.1f} um, {1000 * d.max():.0f} at most')" $O/x.scr $O/y.scr || { echo "FAILED: pressed on by nothing"; exit 1; }
c "pressed on between three faces" $O/x.scr side=.2:angle=20:wedge=60:$F,side=.2:angle=140:wedge=60:$F,side=.2:angle=260:wedge=60:$F --again $O/s.scr --rest 60 --pad 1.6 --most 1
A="--again $O/s.scr --rest 60 --pad 1.6 --most 1.1 --least .2 --iron 2 --rigid 6 --yield .5"; Q=settle=1e-9:steps=10:$F,side=.1:angle=30:$F
c "pressed on, the waves taken out first" $O/x.scr $Q $A; cp $O/b.scr $O/ironed.scr
out/crush $O/x.scr $O/b.scr --seed 1 --loads $Q $A --ckpt $O/ck --stop 4 > /dev/null || true; out/crush $O/x.scr $O/b.scr --seed 1 $A --resume $O/ck > /dev/null
cmp $O/b.scr $O/ironed.scr; echo "ok: stopped while the waves go out and gone on: the same bytes"
out/crush $O/s.scr $O/b.scr --seed 1 --loads $P --rest 60 --pad 1.3 --ckpt $O/ck --stop 14 > /dev/null || true; out/crush $O/s.scr $O/b.scr --resume $O/ck > /dev/null
cmp $O/b.scr $O/once.scr; echo "ok: stopped among the pockets and gone on: the same bytes"
c "crinkled, then leaning" $O/s.scr side=.3:angle=0:crinkle=.3,lean=50:angle=0:z=.5 --rest 60
c "pressed from the ends" $O/s.scr end=.1:$F --rest 60
[ -n "${SHORT:-}" ] && exit 0
m spiral $O/s.scr turns=10 r0=2.5 pitch=.24 high=20; c "ten turns, 20 mm high, pressed flat" $O/s.scr side=.6:angle=30:$F --rest 60
