#!/bin/sh
# roll.sh: rolled and broken scrolls keep what docs/interfaces.md asks. MCCDIR: mcc; PY: a python with numpy and scipy
set -e
cd "$(dirname "$0")/.."; : "${PY:=python3}"
O=out/roll_test; mkdir -p $O
sh build.sh roll
out/roll $O/a.scr --seed 1 --turns 10 --mm-high 20 >$O/a.txt
out/roll $O/b.scr --seed 1 --turns 10 --mm-high 20 >/dev/null
SYNTH_THREADS=1 out/roll $O/c.scr --seed 1 --turns 10 --mm-high 20 >/dev/null
cmp $O/a.scr $O/b.scr; cmp $O/a.scr $O/c.scr; echo "same seed, same bytes: ok"
"$PY" tests/roll_check.py $O/a.scr --exact
for k in plain tight loose hollow oval bent; do
  echo "== $k"; out/roll $O/k.scr --seed 7 --like $k --turns 12 --mm-high 24 >/dev/null; "$PY" tests/roll_check.py $O/k.scr --exact
done
echo "== 40 turns"; out/roll $O/m.scr --seed 3 --turns 40 --mm-high 60 >/dev/null; "$PY" tests/roll_check.py $O/m.scr
echo "== coarse"; out/roll $O/m.scr --seed 4 --turns 10 --mm-high 60 --step 1.2 --core 4 >/dev/null; "$PY" tests/roll_check.py $O/m.scr --exact
echo "roll.sh: ok"
