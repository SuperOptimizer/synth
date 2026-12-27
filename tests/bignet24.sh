#!/bin/sh
# tests/bignet24.sh: bignet --cell 4, windows made on the card, packed boxes, growing, the wide look, tiles; on the CPU (about 6 minutes). Needs NWC, MCCDIR, a Python with numpy (PYTHON)
set -e
cd "$(dirname "$0")/.."; P=${PYTHON:-python}; T=out/big24; rm -rf out/big24; mkdir -p $T
: "${NWC:?a built nwc}" "${MCCDIR:?the folder of mcc}"
export MCUDA_BACKEND=cpu NWC_TUNE=0 NWC_SEARCH=0 NWC_THREADS="${NWC_THREADS:-6}" NWC_CACHE="${NWC_CACHE:-$PWD/out/cache}"
[ -n "${NOBUILD:-}" ] || sh build.sh bignet boxpack
fail() { echo "FAIL: $*"; exit 1; }
# shellcheck disable=SC2086
box() { "$P" tests/cubebox.py $T/$1 136 136 136 28 $2; }
box a "-100 60 1 2 4 40"; box b "60 -70 2 2 4 40"; box v "70 220 3 2 4 40"; box old "70 220 3 2"; printf '%s\n' $T/a $T/b > $T/l; echo $T/v > $T/vl; echo $T/old > $T/ol
W="--w 8,16,24,32,48 --enc 0,0,1,1,1 --dec 0,1,1,1 --att 2 --attw 48 --um 9.6 --cell 4"
# 1. labels in other cells, and boxes that are not ours, are refused
# shellcheck disable=SC2086
{ if out/bignet dump $T/ol $T/d 1 $W --side 96 > $T/no.log 2>&1; then fail "took labels of another size"; fi; grep -q "another size" $T/no.log || fail "refused for another reason"
cp -r $T/a $T/no; grep -v scroll $T/a/box.txt > $T/no/box.txt; echo $T/no > $T/nl
if out/bignet dump $T/nl $T/d 1 $W --side 96 > $T/no.log 2>&1; then fail "took a box without a scroll line"; fi; grep -q "not a synthetic box" $T/no.log || fail "refused for another reason"
# 2. at rest a window is a piece of the box, whichever way it is turned; greyed, stretched and damaged its labels stay true
out/bignet dump $T/l $T/d0 12 $W --side 96 --hot 0 --cut 0 --grey 0 > /dev/null; "$P" tests/big24.py exact $T/a $T/b $T/d0 12
# seen by other scanners: other pictures, the same ones again, at the same places, labels untouched
for d in s0 s1; do out/bignet dump $T/l $T/$d 12 $W --side 96 --hot 0 --cut 0 --grey 0 --scanner 1 > /dev/null; done; diff -r $T/s0 $T/s1 || fail "other pictures the second time"; "$P" tests/big24.py scanner $T/d0 $T/s0 12
X="--side 96 --serve 3 --look 32 --lookum 76.8 --hotr 100,250 --hot .3 --scale .9,1.2"
out/bignet dump $T/l $T/d1 3 $W $X > /dev/null; out/bignet dump $T/l $T/d2 3 $W $X > /dev/null; diff -r $T/d1 $T/d2 || fail "not the same windows again"; "$P" tests/big24.py marks $T/d1 3 3
out/bignet dump $T/l $T/dk 2 $W --side 96 --keep 7 --look 32 --lookum 76.8 > /dev/null; "$P" tests/big24.py turns $T/dk 2 7
# (--way: the way the fibres run, turned with the window)
out/bignet dump $T/l $T/dw 2 $W --side 96 --keep 7 --hot 0 --way .5 > /dev/null; "$P" tests/big24.py way $T/dw 2 7
# (--near: all else as it was, and it turns on the card with the rest)
Y="--side 96 --serve 4 --hot 0 --scale .9,1.2"; out/bignet dump $T/l $T/e0 3 $W $Y > /dev/null; out/bignet dump $T/l $T/e1 3 $W $Y --near 1 --nearr 200,0 > /dev/null; "$P" tests/big24.py near $T/e0 $T/e1 3 4
out/bignet dump $T/l $T/ek 1 $W --side 96 --keep 5 --near 1 --nearr 200,0 > /dev/null; "$P" tests/big24.py turns $T/ek 1 5
# 3. packed boxes: exact but for the picture, and the same windows
for b in a b; do out/boxpack $T/$b $T/$b.syn --q 0 > /dev/null; out/boxpack test $T/$b $T/$b.syn > /dev/null || fail "packing $b"; done; printf '%s\n' $T/a.syn $T/b.syn > $T/lp
out/bignet dump $T/lp $T/d3 3 $W $X > /dev/null; "$P" tests/big24.py same $T/d1 $T/d3
out/boxpack $T/a $T/a2.syn --q 2 | tail -1
out/boxpack open $T/a.syn $T/op > /dev/null && cmp $T/a/ct.u8 $T/op/ct.u8 && out/boxpack test $T/op $T/a.syn > /dev/null || fail "boxpack open"   # and out again
# 4. from random weights, windows on the card, one program for all steps; then the same net grown to a larger window
N="--lr 2e-3 --warmup 20 --workers 2 --serve 6 --slots 4 --hotr 60,200 --scale .95,1.1"
out/bignet train $T/lp $T/n $W $N --side 96 --steps 400 --val $T/vl --val-n 2 --val-every 400 > $T/n.log 2>&1 || { tail -5 $T/n.log; fail train; }
grep "^val 400 net " $T/n.log; awk '/^val 400 net / { for (i = 1; i <= NF; i++) if ($i == "right") { ok = $(i + 1) > .95; exit } } END { exit !ok }' $T/n.log || fail "the next sheet is not found"
if grep -q "programs built for one net" $T/n.log; then fail "a program for every step"; fi
[ "$(wc -c < $T/n/net.nwc)" -lt 6000000 ] || fail "the windows went into the net's file"
mkdir $T/g; cp $T/n/last.nwc $T/g/; out/bignet train $T/lp $T/g $W $N --side 128 --steps 410 --keep 3 --watch 5 > $T/g.log 2>&1 || { tail -5 $T/g.log; fail grow; }
# (the sizes of the maps and the gradients: written, none of them nothing or endless; a run that is no better than so much of one number everywhere stops with 4, and only then)
awk -F'\t' '$2 == "map" { m++ } $2 == "grad" { g++ } $2 == "under1e-8" { u++ } !($4 + 0 < 1e4) || ($2 == "map" && !($4 + 0 > 0)) { bad = $0 } END { if (bad || m < 20 || g < 20 || u != g) { print m, g, bad; exit 1 } }' $T/g/watch.tsv || fail "train --watch"
r=0; out/bignet train $T/lp $T/f $W $N --side 96 --steps 60 --flat .001 --flat-steps 10 > $T/f.log 2>&1 || r=$?; [ $r = 4 ] && grep -q '^step 30 ' $T/f.log && grep -q STUCK $T/f.log || { tail -3 $T/f.log; fail "train --flat"; }
grep -q "side 128, batch 1; from step 400 of 410" $T/g.log || fail "does not go on at a larger side"; [ "$(wc -l < $T/g/train.tsv)" = 10 ] || fail "not all steps"
# (each part taken out in turn: the rows are as many as the parts, and the net cannot do without all of them; which one carries the count is chance)
out/bignet parts $T/n/net.nwc $T/vl $W --side 96 --val-n 2 > $T/parts.log 2>&1 || { tail -3 $T/parts.log; fail parts; }
awk '/^check 0 no / { n++ } /^check 0 no [a-z0-9]* / { for (i = 1; i <= NF; i++) if ($i == "right" && (x == "" || $(i + 1) < x)) x = $(i + 1) } END { if (n < 14 || x == "" || x > .9) { print n, x; exit 1 } }' $T/parts.log || fail "parts: what is taken out does not matter"
# (--near: another box is taken only from a slot that no loader is at; the same losses twice)
for k in 1 2; do out/bignet train $T/lp $T/r$k $W $N --side 96 --steps 40 --near .7 --nearr 200,0 > $T/r$k.log 2>&1 || { tail -5 $T/r$k.log; fail "train --near"; }; cut -f1-8 $T/r$k/train.tsv > $T/r$k.t; done; cmp $T/r1.t $T/r2.t || fail "train --near: not the same run again"
awk -F'\t' '$9 > 1e4 { bad = 1 } END { exit bad || NR != 40 }' $T/r1/train.tsv || fail "train --near: the emptied cells' gradients run away"
# (--inb: other weights at the start, in the first layer's biases; the same ones when asked for again)
# a stream with boxes that stay beside it: crops come from both
rm -rf $T/st $T/mx; mkdir $T/st; cp -r $T/a $T/st/x; cp -r $T/b $T/st/y; out/bignet train $T/st $T/mx $W $N --side 96 --steps 100 --least 2 --uses 9 --mix $T/lp,$T/l --mixs .3,.3 > $T/mx.log 2>&1 || { tail -5 $T/mx.log; fail "train --mix"; }
awk '/from --mix/ { a = $(NF - 4); c = $(NF - 3); for (i = 1; i < NF; i++) if ($i == "crops" && $(i + 1) == "taken,") b = $(i - 1) } END { exit !(a + 0 > 0 && b > 0 && c + 0 > 0) }' $T/mx.log || { grep mix $T/mx.log; fail "--mix: not from all three"; }
# (--forbidden: a box of a real scan is learnt from only when the file has been asked; made-up names)
{ printf '%s\n' "# a list for this test" "-|S1|20990101000001|2.4|-|-|-|-|-|-|0|looked at" "-|S2|20990101000002|2.4|-|-|-|-|-|-|0|looked at" "wind|S1|20990101000001|2.4|1000|1000|1000|1100|1100|1100|240|a judged box" "wind,ink|S1|20990101000001|2.4|5000|-|-|-|-|-|0|over the bar" "v3,look|S2|*|-|-|-|-|-|-|-|0|a judged scroll"; echo "# end 5"; } | tr '|' '\t' > $T/fb
real() { rm -rf $T/$1; cp -r $T/a $T/$1; { grep -v '^scroll\|^seed' $T/a/box.txt; printf 'real %s/%s-2.4um ash level %s\nat %s\n%s\n' "$2" "$3" "$4" "$5" "$6"; } > $T/$1/box.txt; echo $T/$1 > $T/fl; }
learns() { out/bignet train $T/fl $T/fx $W $N --side 96 --steps 1 --real 1 "$@" > $T/fx.log 2>&1; }
refused() { why=$1; shift; if learns "$@"; then fail "learnt from forbidden ground: $why"; fi; grep -q "$why" $T/fx.log || { tail -2 $T/fx.log; fail "refused for another reason than: $why"; }; }
real f1 S1 20990101000001 0 "2000 2000 2000" "step 1"; learns --forbidden $T/fb || { tail -3 $T/fx.log; fail "--forbidden: refuses free ground"; }; grep -q "2 scans may be learnt from but for 3" $T/fx.log || fail "--forbidden: says nothing"
refused "no file of forbidden places"; refused "is not there" --forbidden $T/none; sed '$d' $T/fb > $T/fb2; refused "is not whole" --forbidden $T/fb2; grep -v judged $T/fb > $T/fb2; refused "is not whole" --forbidden $T/fb2
at() { real f1 "$1" "$2" "$3" "$4" "$5"; }
for x in 765 1199; do at S1 20990101000001 0 "$x 1000 1000" "step 1"; refused "a judged box" --forbidden $T/fb; done; for x in 764 1200; do at S1 20990101000001 0 "$x 1000 1000" "step 1"; learns --forbidden $T/fb || fail "--forbidden: just clear of a box"; done   # 136 voxels long; the box from 1000 to 1100, 100 round it
at S1 20990101000001 0 "4864 0 0" "step 1"; learns --forbidden $T/fb || fail "--forbidden: just under the bar"; at S1 20990101000001 0 "4865 0 0" "step 1"; refused "over the bar" --forbidden $T/fb; at S1 20990101000001 2 "1217 0 0" "source x"; refused "over the bar" --forbidden $T/fb; at S1 20990101000001 0 "4700 0 0" "step 2.5"; refused "over the bar" --forbidden $T/fb
at S1 20990101000003 0 "0 0 0" "step 1"; refused "nobody has looked at" --forbidden $T/fb; at S2 20990101000002 0 "0 0 0" "step 1"; learns --forbidden $T/fb || fail "--forbidden: a use that is free"; at S2 20990101000002 0 "0 0 0" "place v3 S2"; refused "a judged scroll" --forbidden $T/fb
real f1 S1 20990101000001 0 "0 0 0" "step 1"; grep -v "^at" $T/f1/box.txt > $T/bt; cp $T/bt $T/f1/box.txt; refused "does not say where in it" --forbidden $T/fb
echo $T/a > $T/fl; refused "does not say whose look" --forbidden $T/fb; for x in "S1 S1:0" "none:0" "S1 S2:1" "S2 S1:1"; do rm -rf $T/f1; cp -r $T/a $T/f1; echo "looks ${x%:*}" >> $T/f1/box.txt; echo $T/f1 > $T/fl; if learns --forbidden $T/fb; then r=0; else r=1; fi; [ $r = "${x#*:}" ] || fail "--forbidden: looks ${x%:*}"; done
for k in 0 .1 .1b; do out/bignet train $T/lp $T/i$k $W $N --side 96 --steps 2 --inb "${k%b}" > $T/i$k.log 2>&1 || { tail -5 $T/i$k.log; fail "train --inb"; }; cut -f1-8 $T/i$k/train.tsv > $T/i$k.t; done
# (the rate's own curve: 0,.02 is what it was before there was one; a mean of a net with itself is that net)
for k in 0,.02 0,1; do out/bignet train $T/lp $T/fa$k $W $N --side 96 --steps 2 --warmup 1 --fall $k > $T/fa.log 2>&1 || { tail -5 $T/fa.log; fail "train --fall"; }; cut -f1-8 $T/fa$k/train.tsv > $T/fa$k.t; done
out/bignet train $T/lp $T/fq $W $N --side 96 --steps 2 --warmup 1 > $T/fa.log 2>&1 || fail "train --warmup"; cut -f1-8 $T/fq/train.tsv > $T/fq.t; cmp $T/fq.t "$T/fa0,.02.t" || fail "--fall 0,.02 is not the old curve"
out/bignet train $T/lp $T/fr $W $N --side 96 --steps 50 --warmup 10 --fall 5,.01 --lr 1e-3 > $T/fr.log 2>&1 || { tail -5 $T/fr.log; fail "train --fall 5"; }; grep -q "falls from 0.001 at step 15 to 1e-05 at 50" $T/fr.log || fail "--fall: does not say its curve"
awk '/^step 50 / { ok = $NF > 1e-5 && $NF < 1.5e-5 } END { exit !ok }' $T/fr.log || { grep "^step 50" $T/fr.log; fail "--fall: another rate at the end"; }
mkdir $T/me; cp $T/n/net.txt $T/me/; out/bignet mean $T/me/a.nwc $T/n/net.nwc $T/n/net.nwc > /dev/null && out/bignet mean $T/me/b.nwc $T/n/net.nwc $T/n/last.nwc > /dev/null || fail mean
for k in n/net me/a me/b; do out/bignet check $T/$k.nwc $T/vl --side 96 --val-n 2 2> /dev/null | grep "^check 0 net" > $T/me/$(basename $k).t; done; cmp $T/me/net.t $T/me/a.t || fail "the mean of a net and itself is another net"; if cmp -s $T/me/net.t $T/me/b.t; then fail "the mean of two nets is the first"; fi
cmp $T/i.1.t $T/i.1b.t || fail "train --inb: not the same run again"; if cmp -s $T/i0.t $T/i.1.t; then fail "train --inb: changes nothing"; fi
# (--way: one head more, made last; the first step's other losses are those without it, and what it learns goes down)
out/bignet train $T/lp $T/y $W $N --side 96 --steps 150 --way .5 --val $T/vl --val-n 2 --val-every 150 > $T/y.log 2>&1 || { tail -5 $T/y.log; fail "train --way"; }
[ "$(head -1 $T/y/train.tsv | cut -f3-8)" = "$(head -1 $T/i0/train.tsv | cut -f3-8)" ] || fail "--way: another start"; grep -q "^way .5\|^way 0.5" $T/y/net.txt || fail "--way: not in net.txt"
awk '/fibres. way: loss/ { for (i = 1; i < NF; i++) if ($i == "loss") { v = $(i + 1) + 0; if (!n++) a = v } } END { print "the way: loss", a, "to", v; exit !(n > 2 && v < .8 * a) }' $T/y.log || fail "--way: learns nothing"
# 5. the wide look: trains, is checked; the test of the window runs here too
out/bignet train $T/lp $T/w $W $N --side 96 --look 32 --lookum 76.8 --steps 400 --val $T/vl --val-n 2 --val-every 400 > $T/w.log 2>&1 || { tail -5 $T/w.log; fail "the wide look"; }
awk '/^val 400 net / { print; for (i = 1; i <= NF; i++) if ($i == "right") { ok = $(i + 1) > .95; exit } } END { exit !ok }' $T/w.log || fail "the next sheet is not found with a wide look"
out/bignet check $T/w/net.nwc $T/vl --side 96 --val-n 2 > $T/wc.log 2>&1 || { tail -3 $T/wc.log; fail check; }
awk '/^check 0 (net|distance) / { for (i = 1; i <= NF; i++) if ($i == "right") n += $(i + 1) > .95 } END { exit n != 2 }' $T/wc.log || fail "check: the net and distance know a plain spiral"
#    (at its own side it knows a plain spiral; in a larger window emptied outside, which it never saw, better than half)
for m in 0 1; do out/bignet window $T/n/net.nwc $T/vl $T/w$m.tsv --sides 96 --outer 128 --empty $m --n 1 --rad 24 > $T/wi.log 2>&1 || { tail -3 $T/wi.log; fail window; }
awk -F'\t' -v m=$m '$2 == "plain" && $4 == "distance" { d = $17 > 1000 && $17 == $18 } $2 == "plain" && $3 == 96 { e = $18 > (m ? .5 : .95) * $17; u = $22 > 0 && $23 >= $22 && $23 <= $17 } $2 ~ /^blank/ && $3 == 96 { b = $17 > 10 } END { if (!(d && e && b && u)) { print d, e, b, u; exit 1 } }' $T/w$m.tsv || fail "the window's table, --empty $m"; done
#    (split by the way from turn to turn, 269 um in this box: every pair under a limit above it, over one below it)
for x in 1000,2000:pressed 100,1000:middling 10,20:loose; do out/bignet window $T/n/net.nwc $T/vl $T/ws.tsv --sides 96 --outer 128 --n 1 --rad 24 --split ${x%:*} > $T/ws.log 2>&1 || { tail -3 $T/ws.log; fail "window --split"; }
awk -F'\t' -v k=${x#*:} '$4 != "net" { next } $2 == "plain" { a = $5 ":" $17 ":" $20 } $2 == "plain " k { b = $5 ":" $17 ":" $20 } $2 ~ /^plain ./ { n++ } END { exit !(a != "" && a == b && n == 1) }' $T/ws.tsv || fail "--split $x"; done
out/bignet window $T/n/net.nwc $T/vl $T/w12.tsv --sides 96 --outer 128 --n 2 --rad 24 > /dev/null 2>&1; out/bignet window $T/n/net.nwc $T/vl $T/w2.tsv --sides 96 --outer 128 --n 2 --from 1 --rad 24 > /dev/null 2>&1
awk '$1 != 0' $T/w12.tsv | cmp - $T/w2.tsv || fail "window --from"
awk '/turn to turn/ { ok = $7 > 255 && $11 < 290 } END { exit !ok }' $T/ws.log || fail "the way from turn to turn: $(grep 'turn to turn' $T/ws.log)"
#    (against the window's own mean way: this spiral is even everywhere; and a smaller middle)
out/bignet window $T/n/net.nwc $T/vl $T/wv.tsv --sides 96 --outer 128 --n 1 --rad 24 --uneven .3 --split 1000,2000 --mid 16 > $T/wv.log 2>&1 || { tail -3 $T/wv.log; fail "window --uneven"; }
awk -F'\t' '$4 != "net" { next } $2 == "plain" { a = $5 ":" $17 ":" $20 } $2 == "plain even" { b = $5 ":" $17 ":" $20 } $2 == "plain pressed" { c = $5 ":" $17 ":" $20 } $2 ~ /^plain (narrower|wider)/ { bad = 1 } END { exit !(a != "" && a == b && a == c && !bad) }' $T/wv.tsv || fail "--uneven"
"$P" tools/bigscore.py n=$T/wv.tsv > $T/wv.txt && grep -q "^plain even: 1 places" $T/wv.txt || fail "bigscore.py on a file with no uneven places"
[ "$(awk -F'\t' '$2 == "plain" && $4 == "net" { print $5 }' $T/wv.tsv)" -lt "$(awk -F'\t' '$2 == "plain" && $4 == "net" { print $5 }' $T/w0.tsv)" ] || fail "--mid"
#    (--turns: the answer multiplied to the true count. --cell 4 beside a net changes none of the sizes in its net.txt)
out/bignet window $T/n/net.nwc $T/vl $T/we.tsv --sides 96 --outer 128 --n 2 --rad 0 --mid 24 --cell 4 --turns 1 > $T/we.log 2>&1 || { tail -3 $T/we.log; fail "window --turns"; }
awk -F'\t' '$2 == "plain" && $4 == "net, even" { t += $19; k += $20; n++ } END { exit !(n == 2 && k / t > .97 && k / t < 1.03) }' $T/we.tsv || fail "window --turns: not the true count: $(cat $T/we.tsv)"
"$P" tools/pressgate.py n=$T/we.tsv --group 1 > $T/pg.txt; [ $? != 1 ] && grep -q "^n: .*\(pass\|asks\)" $T/pg.txt || fail "pressgate.py: $(tail -1 $T/pg.txt)"
# 6. tiles: a scan at the net's voxel, turned about, and one twice as coarse
out/bignet tiles $T/n/net.nwc $T/v/ct.u8 136 136 136 $T/vt --tile 64 --overlap 16 --margin 8 --tta 0,13 > $T/t.log 2>&1 || { tail -3 $T/t.log; fail tiles; }
"$P" tests/bigtiles.py $T/v $T/vt .95; "$P" tests/bigtiles.py $T/v $T/vt/t13 .95
"$P" -c "import numpy as np; np.fromfile('$T/v/ct.u8', 'u1').reshape(68, 2, 68, 2, 68, 2).mean((1, 3, 5)).round().astype('u1').tofile('$T/v2.u8')"
out/bignet tiles $T/n/net.nwc $T/v2.u8 68 68 68 $T/vu --tile 32 --overlap 8 --margin 4 --um 19.2 > $T/u.log 2>&1 || { tail -3 $T/u.log; fail "tiles of a coarser scan"; }; "$P" tests/bigtiles.py $T/v $T/vu .9; }
#    and about given places, in windows of their own; a tile that would leave the box is refused
printf '40 44 60\n68 68 68\n100 36 90\n33 100 101\n' > $T/pl; out/bignet tiles $T/n/net.nwc $T/v/ct.u8 136 136 136 $T/vp --tile 64 --at $T/pl > $T/p.log 2>&1 || { tail -3 $T/p.log; fail "tiles --at"; }; "$P" tests/bigtiles.py $T/v $T/vp .95
[ "$(grep -v '^#' $T/vp/*.tsv | cut -f5-7 | tr '\t\n' '  ')" = "4 6 14 18 18 18 34 2 28 0 34 34 " ] || fail "tiles --at: not where they were asked for"
awk '{ print int($1 / 2), int($2 / 2), int($3 / 2) }' $T/pl > $T/pm; out/bignet tiles $T/n/net.nwc $T/v2.u8 68 68 68 $T/vq --tile 32 --um 19.2 --at $T/pm > $T/q.log 2>&1 || { tail -3 $T/q.log; fail "tiles --at of a coarser scan"; }; "$P" tests/bigtiles.py $T/v $T/vq .9
echo "31 68 68" > $T/pl; out/bignet tiles $T/n/net.nwc $T/v/ct.u8 136 136 136 $T/vo --tile 64 --at $T/pl > /dev/null 2>&1 && fail "tiles --at took a place at the box's edge"
# 7. a box of ours as a coarser scanner sees it: the way `tiles --um` brings a scan to the net's voxel, at the right place
out/bignet enlarge --check || fail "enlarge: not the net's own way"
"$P" tests/big24.py coarse $T/en; out/bignet enlarge $T/en/coarse $T/en/fine > /dev/null || fail enlarge; "$P" tests/big24.py enlarged $T/en
# 8. told the way outwards (--out 1, `axis` in box.txt), the direction free: it learns as before and the tiles take --axis; with the direction held it begins from a trained net and runs (whether it learns to count outwards takes thousands of steps: not asked here)
for b in a b; do cp -r $T/$b $T/o$b; done; echo "axis -100 60 -100 60" >> $T/oa/box.txt; echo "axis 60 -70 60 -70" >> $T/ob/box.txt; printf '%s\n' $T/oa $T/ob > $T/ol2
out/bignet train $T/ol2 $T/ou $W $N --side 96 --steps 400 --out 1 --outsign 0 --outj 50 > $T/ou.log 2>&1 || { tail -5 $T/ou.log; fail "train --out"; }; grep -q "^out 1" $T/ou/net.txt || fail "--out: not in net.txt"
out/bignet tiles $T/ou/net.nwc $T/v/ct.u8 136 136 136 $T/vx --tile 64 --overlap 16 --margin 8 --axis 70,220,70,220 > $T/ot.log 2>&1 || { tail -3 $T/ot.log; fail "tiles --axis"; }; "$P" tests/bigtiles.py $T/v $T/vx .95
out/bignet train $T/ol2 $T/oh $W $N --side 96 --steps 440 --out 1 --from $T/n/last.nwc --start 400 > $T/oh.log 2>&1 && grep -q "^step 440 " $T/oh.log || { tail -5 $T/oh.log; fail "train --from"; }
# 9. a wider net gives the same answers
out/bignet mean $T/wn.safetensors $T/n/net.nwc > /dev/null; cp $T/n/net.txt $T/net.txt; mkdir $T/wd; "$P" tools/widen.py $T/wn.safetensors $T/wd/w.safetensors --levels 0,1,2,3,4 > /dev/null || fail widen; out/bignet mean $T/wd/net.nwc $T/wd/w.safetensors > /dev/null
for k in n wd; do out/bignet tiles $T/$k/net.nwc $T/v/ct.u8 136 136 136 $T/q$k --tile 64 --overlap 16 --margin 8 > /dev/null; done
"$P" -c "
import numpy as np, glob
r = lambda f: (lambda b: np.frombuffer(b[:len(b) // 2], '<i2') / 2048.)(open(f, 'rb').read()); F = glob.glob('$T/qn/*.bin'); d = max(abs(r(f) - r(f.replace('qn', 'qwd'))).max() for f in F)
print('a net twice as wide:', len(F), 'tiles, at most', round(float(d), 4), 'of a turn apart'); assert F and d < .02" || fail "the wider net answers otherwise"
echo "tests/bignet24.sh: ok"
