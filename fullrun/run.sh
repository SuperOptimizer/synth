#!/bin/bash
# run.sh: the full 2.4 um run (docs/bignet.md, "The full run"): boxes, 256^3 in three arms, gate P, 512^3, gates P and R, 1024^3, scores. Goes on where it stopped. B/log ends with FULLDONE
# Steps: 1. a machine with one card of 32 GB, 48 cores, 128 GB, 200 GB of disk, and a deadline of its own. 2. setup.sh there. 3. the rolls to B/rolls (what a rolls folder is: lists.sh). 4. : > B/go, only after the yes;
#   nohup bash B/run.sh &, and home.sh at home. Gate R is read there: it brings b/net.nwc home and leaves B/R.yes or B/R.no
# It asks at gate P (P1.yes with the arm in it, and `even` after it: both kinds of look alike from there on; or P1.no; after 512^3 P2.yes, empty or `even`, or P2.no) and at gate R; 45 minutes each, then it ends. Run again it goes on
# Dials of the boxes (PRESSED, HARD, SHARE, BOXES, HELD ..): lists.sh. They are written to B/dials, and a run that goes on keeps them. The numbers below are the plan's
[ -n "${BASH_VERSION:-}" ] || exec bash "$0" "$@"
set -u; B=${B:-/data/full}; cd "$B" || exit 1; [ -t 1 ] || exec >> log 2>&1
[ ! -e /root/env.sh ] || . /root/env.sh; export NWC_CACHE=${NWC_CACHE_:-$B/cache} NWC_THREADS=${TH:-16} NWC_STORE_BF16=40 NWC_TUNE=0 NWC_SEARCH=0; mkdir -p "$NWC_CACHE" boxes gate
HRS=${HRS:-41400} ROLLS=${ROLLS:-$B/rolls} GN=${GN:-40} STREAMS=${STREAMS:-3} DRAW=${DRAW:-7800}
S1=${S1:-256} S2=${S2:-512} S3=${S3:-1024} B1=${B1:-32} B2=${B2:-8} N1=${N1:-6000} N2=${N2:-18000} N3=${N3:-42000} NW=${NW:-20} WIDE=${WIDE:-8,16,96,192,288,480} MORE=${MORE:-} WINO=${WINO:-}
T0=$(cat t0 2> /dev/null || date +%s); echo $T0 > t0; END=$((T0 + HRS)); X=; [ -e synth/out/render.exe ] && X=.exe; P=${PYTHON:-python3}; W="nice -n 5"
say() { echo "$(date -u +%T) $*"; }; left() { echo $((END - $(date +%s) - $1)); }; trap 'e=$?; [ -n "${SM:-}" ] && kill $SM 2> /dev/null; say "FULLDONE exit $e"' EXIT
[ -e go ] || { say "no go: nothing run"; exit 3; }
say "starts, $(($(left 0) / 60)) minutes left; synth $(cat synth/REV 2> /dev/null)"; ( while :; do nvidia-smi --query-gpu=memory.used,utilization.gpu,power.draw --format=csv,noheader,nounits; sleep 20; done >> gpu.csv 2> /dev/null ) & SM=$!
bn() { ./synth/out/bignet$X "$@"; }
# 0. the boxes: lists.sh makes the lists; their boxes are drawn and packed by tools/coarse.py, STREAMS pieces at a time
some() { # a list, from, how many, at once
  sed -n "$2,$(($2 + $3 - 1))p" $1/p/list.txt > $1/now$2.txt; [ ! -s $1/now$2.txt ] || $W $P synth/tools/coarse.py $4 $1/now$2.txt --at $5 --threads 12 --render synth/out/render$X --bignet synth/out/bignet$X --pack synth/out/boxpack$X >> $1/log 2>&1 && : > $1/$2.ok; }
job() { [ -e $1/$2.ok ] || some "$@" || { echo "$1 $2: $(tail -n 1 $1/log | cut -c1-200)" >> failed; }; }
export -f job some; export W P X
if [ ! -e drawn ]; then
  [ -e dials ] || for v in PRESSED HARD SHARE BOXES BOX HELD GB GBOX FB; do [ -z "${!v:-}" ] || printf 'export %s="%s"\n' $v "${!v}"; done > dials; . ./dials
  bash synth/fullrun/lists.sh "$ROLLS" "$B" > lists.txt 2>&1; e=$?; cat lists.txt; [ $e = 0 ] || exit 1
  t=$(date +%s); timeout $DRAW xargs -P $STREAMS -L 1 bash -c 'job "$@"' _ < jobs; say "drawn in $(($(date +%s) - t)) s; $(cat failed 2> /dev/null | wc -l) jobs failed"
  [ $(cat failed 2> /dev/null | wc -l) -le 3 ] || { cut -c1-200 failed | head -n 5; exit 1; }; : > drawn; fi
TR=$(cat rolls.train) HE=$(cat rolls.held)
for r in $TR; do ls $B/boxes/$r/p/*.syn; done 2> /dev/null > train.txt
for r in $HE; do for b in gate/$r-0/p/*.syn; do n=$(basename $b); [ -e gate/$r-1/p/$n ] && echo $n; done | head -n $GN > gate/$r.names; done; G=$(for r in $HE; do cat gate/$r.names; done | wc -l)   # (the same places in both kinds of look)
for k in 0 1; do for r in $HE; do sed "s#^#$B/gate/$r-$k/p/#" gate/$r.names; done > gate/list$k.txt; done; for r in $HE; do ls $B/gate/$r-big/p/*.syn; done > gate/big.txt
for r in $HE; do head -n 2 gate/$r.names | sed "s#^#$B/gate/$r-0/p/#"; head -n 2 gate/$r.names | sed "s#^#$B/gate/$r-1/p/#"; done > val.txt
say "$(wc -l < train.txt) boxes to train on, $(cat $(for r in $TR; do echo boxes/$r/k/looks.tsv; done) | grep -c 'coarse$') places of coarser looks; the gate's places: $(for r in $HE; do printf '%s ' $(wc -l < gate/$r.names); done); $(du -sm boxes gate | awk '{ s += $1 } END { print s }') MB"
[ $G -gt 0 ] && [ -z "$(for r in $HE; do [ $(wc -l < gate/$r.names) = $GN ] || echo $r; done)" ] || { say "a held-back roll has too few places"; exit 1; }
# the nets
tr_() { # name, from, side, batch, until, more
  local n=$1 f=$2 t; [ -e $n/done ] && return 0; mkdir -p $n; [ -z "$f" ] || [ -e $n/last.nwc ] || { [ -e $f/done ] || return 1; cp $f/last.nwc $n/last.nwc; }; t=$(left ${END_:-2400}); [ $t -gt 60 ] || { say "$n: no time"; return 1; }; say "$n starts, to step $5"
  $W timeout -s INT -k 60 $t ./synth/out/bignet$X train ${LIST:-train.txt} $n --cell 4 --steps $N3 --lr 4e-4 --warmup 200 --val val.txt --val-n 8 --val-every ${VE:-1000} --save 500 --seed 1 --workers $NW --watch 100 --flat .95 --flat-steps 500 --side $3 --batch $4 --until $5 $6 $MORE >> $n.log 2>&1 && : > $n/done
  say "$n ends: $(grep '^step' $n.log | tail -n 1 | cut -c1-220)"; [ -e $n/done ]; }
gatep() { # net, side: the held-back rolls' pressed boxes in both kinds of look
  local k; for k in 0 1; do [ -s gate/$1-$k.tsv ] || { $W timeout 1500 ./synth/out/bignet$X window $1/net.nwc gate/list$k.txt gate/$1-$k.t --sides $2 --outer $S2 --n $G --rad 0 --turns 1 --mid ${MID:-48} $WINO > gate/$1-$k.log 2>&1 && mv gate/$1-$k.t gate/$1-$k.tsv || { say "gate P of $1: $(tail -n 1 gate/$1-$k.log | cut -c1-200)"; return 1; }; }; done; }
answer() { # which, what: waits 45 minutes for $1.yes (P1's: the arm's name in it, and `even` after it: both kinds of look alike from there on; P2's: `even` or nothing) or $1.no; nobody answers: as no
  say "ASKS $1: $2"; local i; for i in $(seq 1 ${RW:-540}); do [ -e $1.yes ] || [ -e $1.no ] && break; sleep 5; done; say "$1: $([ -e $1.yes ] && echo yes || { [ -e $1.no ] && echo no || echo 'no answer'; })"; }
arms="a w y"; tr_ a "" $S1 $B1 $N1 "--serve 12 --slots ${LA:-40} --hotr 154,400"; tr_ w "" $S1 $B1 $N1 "--serve 12 --slots ${LA:-40} --hotr 154,400 --w $WIDE"; tr_ y "" $S1 $B1 $N1 "--serve 12 --slots ${LA:-40} --hotr 154,400 --way .5"
if [ ! -e arm ]; then q=; for n in $arms; do [ -e $n/done ] && gatep $n $S1 && q="$q $n=gate/$n-0.tsv,gate/$n-1.tsv"; done
  [ -n "$q" ] || { say "no arm to judge"; exit 1; }; $P synth/tools/pressgate.py $q --group $GN --choose > gate/P1.txt; e=$?; cat gate/P1.txt; [ -z "${REHEARSAL:-}" ] || { say "a rehearsal: $REHEARSAL goes on whatever the gate says"; e=0; echo "goes on: $REHEARSAL" >> gate/P1.txt; }; [ $e != 4 ] || { answer P1 "gate P asks: $(grep '^asks:' gate/P1.txt)"; [ ! -s P1.yes ] || { e=0; echo "goes on: $(cat P1.yes)" >> gate/P1.txt; }; }
  [ $e = 0 ] || [ $e = 3 ] || [ $e = 4 ] || { say "gate P could not be judged: pressgate.py ended with $e"; exit 1; }; [ $e = 0 ] || { say "stops at gate P: no arm passes"; exit 5; }; awk '$1 == "goes" { a = $3; e = $4 } END { print a; if (e == "even") print "" > "even" }' gate/P1.txt > arm; [ -e $(cat arm)/done ] || { say "no such arm: $(cat arm)"; rm arm; exit 1; }; fi
n=$(cat arm); m=; [ $n = w ] && m="--w $WIDE"; [ $n = y ] && m="--way .5"; say "gate P passed: $n goes on"
evenly() { # P1.yes or P2.yes said `even`: from here on both kinds of look get as many windows: seven of ten fine boxes stand in the list twice (37 x 1.7 = 63)
  [ -e even ] || return 0; [ -s train-even.txt ] || { cat train.txt; for r in $TR; do awk -v r=$r '$NF == "fine" && n++ % 10 < 7 { print r, $1 }' boxes/$r/k/looks.tsv; done | while read r b; do f=$(grep "/$r/p/$b.syn$" train.txt) && echo "$f"; done; } > train-even.txt; LIST=train-even.txt; say "both kinds of look alike from here: $(wc -l < train.txt) boxes, $(wc -l < train-even.txt) lines"; }
evenly; tr_ b $n $S2 $B2 $N2 "--serve 24 --slots ${LB:-24} $m" || exit 1
gatep b $S2 && { $P synth/tools/pressgate.py b=gate/b-0.tsv,gate/b-1.tsv --group $GN > gate/P2.txt; e=$?; cat gate/P2.txt; [ $e = 0 ] || [ $e = 3 ] || [ $e = 4 ] || say "gate P could not be judged: pressgate.py ended with $e"; [ $e != 4 ] || { answer P2 "gate P asks after 512^3"; [ ! -e P2.yes ] || { e=0; ! grep -q even P2.yes || : > even; }; }; [ $e = 0 ] || [ -n "${REHEARSAL:-}" ]; } || { say "stops at gate P after 512^3"; exit 5; }
: > b/ready; answer R "gate R is read at home"
[ -e R.yes ] || { say "stops: gate R $([ -e R.no ] && echo 'says no' || echo 'was not answered in time')"; exit 5; }
evenly; tr_ c b $S3 1 $N3 "--serve 24 --slots ${LC:-16} --hotr 154,1500 $m"
# the check's scores once more, on whole boxes of the held-back rolls
[ -e c/net.nwc ] || exit 1; F=$(wc -l < gate/big.txt)
sc() { [ -s $1.tsv ] || { $W timeout $(left 60) ./synth/out/bignet$X window $2/net.nwc gate/big.txt $1.t --outer $S3 --n $F $WINO $3 > $1.log 2>&1 && mv $1.t $1.tsv; say "$1: $(tail -n 1 $1.log | cut -c1-160)"; }; }
sc s-c c "--sides $S3 --rad ${RAD:-256,416} --split 160,200 --uneven .3 --turns 1"; sc s-b b "--sides $S2 --rad ${RAD:-256,416} --split 160,200 --uneven .3 --turns 1"; sc e-c c "--sides ${EM:-208,416,624,1024} --empty 1 --rad 0 --mid 40"
$P synth/tools/bigscore.py b=s-b.tsv c=s-c.tsv > score.txt; $P synth/tools/bigscore.py c=e-c.tsv > emptied.txt; cp b/net.nwc b.nwc; cp c/net.nwc c.nwc
[ -s s-b.tsv ] && [ -s s-c.tsv ] && [ -s e-c.tsv ] && [ -s score.txt ] && [ -s emptied.txt ] || { say "the nets are there, but not all scores"; exit 1; }; say "scored"
