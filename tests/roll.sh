#!/bin/sh
# roll.sh: rolled and broken scrolls keep what docs/interfaces.md asks. MCCDIR: mcc; PY: a python with numpy and scipy
set -e
cd "$(dirname "$0")/.."; : "${PY:=python3}"
O=out/roll_test; mkdir -p $O
sh build.sh roll breakup cross
out/roll $O/a.scr --seed 1 --turns 10 --mm-high 20 >$O/a.txt
out/roll $O/b.scr --seed 1 --turns 10 --mm-high 20 >/dev/null
SYNTH_THREADS=1 out/roll $O/c.scr --seed 1 --turns 10 --mm-high 20 >/dev/null
cmp $O/a.scr $O/b.scr; cmp $O/a.scr $O/c.scr; echo "same seed, same bytes: ok"
"$PY" tests/roll_check.py $O/a.scr --exact
for k in plain tight loose hollow oval bent; do
  echo "== $k"; out/roll $O/k.scr --seed 7 --like $k --turns 12 --mm-high 24 >/dev/null; out/cross $O/k.scr | grep -x "crossings 0"; "$PY" tests/roll_check.py $O/k.scr
done
echo "== an oval core: the thick places of the joins find their room"; out/roll $O/k.scr --seed 105 --like oval --turns 12 --mm-high 24 --thick .15 --pitch .2 >/dev/null; out/cross $O/k.scr | tee $O/k.txt | grep nearest
awk '/two half thicknesses/ { for (i = 1; i <= NF; i++) if ($i == "thicknesses") ok = $(i + 1) > .93 } END { exit !ok }' $O/k.txt
echo "== rolled as sheets 1.6 times as thick"; out/roll $O/k.scr --seed 7 --turns 12 --mm-high 24 --pad 1.6 >$O/k.txt; out/cross $O/k.scr | grep -x "crossings 0"; "$PY" tests/roll_check.py $O/k.scr
awk '$1 == "thick" { t = $2 } $1 == "pitch" { p = $2 } END { exit !(t > 1.6 * .085 && t < 1.6 * .125 && p > t && p < 1.5 * t) }' $O/k.txt
echo "== 40 turns"; out/roll $O/m.scr --seed 3 --turns 40 --mm-high 60 >/dev/null; "$PY" tests/roll_check.py $O/m.scr
echo "== coarse"; out/roll $O/m.scr --seed 4 --turns 10 --mm-high 60 --step 1.2 --core 4 >/dev/null; "$PY" tests/roll_check.py $O/m.scr --exact
broken() {   # IN SEED DIALS..: broken twice alike, nothing crossing
  i=$1; n=$2; shift 2
  out/breakup $O/$i.scr $O/$i.b.scr --seed $n "$@" >$O/$i.b.txt; SYNTH_THREADS=1 out/breakup $O/$i.scr $O/$i.b2.scr --seed $n "$@" >/dev/null; cmp $O/$i.b.scr $O/$i.b2.scr
  egrep '^(crushed_share|cracks|shifted|flakes|parting_undone) ' $O/$i.b.txt | tr '\n' ' '; echo; out/cross $O/$i.b.scr | grep -x "crossings 0"
  "$PY" tests/roll_check.py $O/$i.b.scr --broken $O/$i.scr
}
echo "== broken: loose"; out/roll $O/l.scr --seed 11 --like loose --turns 14 --mm-high 30 >/dev/null; broken l 1 --damage 1.5
echo "== broken: tight"; out/roll $O/t.scr --seed 12 --like tight --turns 14 --mm-high 30 >/dev/null; broken t 2 --damage 1.5 --fuse 2
echo "== broken: bent"; "$PY" tests/roll_bend.py $O/l.scr $O/w.scr; out/cross $O/w.scr | grep -x "crossings 0"; broken w 3 --damage 1.5
echo "== only layers parted: into free air alone"; out/breakup $O/l.scr $O/p.scr --seed 5 --damage 0 --ply .3 | grep parted; "$PY" tests/roll_check.py $O/p.scr
echo "== not broken"; out/breakup $O/l.scr $O/n.scr --seed 1 --damage 0 >/dev/null; cmp $O/l.scr $O/n.scr
echo "roll.sh: ok"
