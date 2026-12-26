#!/bin/bash
# fullrun.sh: the full run's scripts (fullrun/) without a card and without a net: the box lists from made-up rolls; what the answers to gate P lead to; home.sh against a made-up machine, a folder here, with made-up answers of gate R
# Built before: sh build.sh boxes. MCCDIR: mcc. PYTHON: with numpy
set -u; cd "$(dirname "$0")/.."; S=$(pwd); P=${PYTHON:-python3}; fail() { echo "FAIL: $*" | tee -a "$S/out/fullrun/bad"; }; own() { cygpath -m "$1" 2> /dev/null || echo "$1"; }
[ ! -e out/fullrun ] || rm -r out/fullrun; mkdir -p out/fullrun; T=$(own "$S/out/fullrun"); for f in fullrun/*.sh; do bash -n $f || fail "$f"; done
# the lists: 6 rolls, one thrown out, two held back
X=; [ -e "$MCCDIR/mcc.exe" ] && X=.exe; "$MCCDIR/mcc$X" -std=c23 -O2 -D_GNU_SOURCE -Iinclude -o $T/mkscr$X tests/mkscr.c -lm || exit 1
printf 'seed\tverdict\n' > $T/rolls.tsv; for r in 7 8 9 11 flat3 12; do mkdir -p $T/rolls/$r; $T/mkscr$X spiral $T/rolls/$r/B.scr turns=14 high=9 seed=${r#flat} > /dev/null || fail "mkscr $r"; printf '%s\t%s\n' $r $([ $r = 12 ] && echo 'thrown out' || echo good) >> $T/rolls.tsv; done; mv $T/rolls.tsv $T/rolls/; echo 8 flat3 > $T/rolls/held.txt
PRESSED=.25 BOXES=60 BOX=512 GB=6 GBOX=256 FB=2 bash fullrun/lists.sh $T/rolls $T/l > $T/l.txt || fail "lists.sh: $(tail -1 $T/l.txt)"; cat $T/l.txt
[ "$(echo $(cat $T/l/rolls.train))" = "11 7 9" ] && [ "$(echo $(cat $T/l/rolls.held))" = "8 flat3" ] || fail "rolls: $(echo $(cat $T/l/rolls.train)) | $(echo $(cat $T/l/rolls.held))"
grep -q "^60 boxes: 15 strongly pressed (0.25), 21 a little, 24 not" $T/l.txt || fail "the share of pressed boxes"
[ $(cat $T/l/boxes/*/p/list.txt | wc -l) = 60 ] && [ $(wc -l < $T/l/jobs) = 27 ] && cmp -s <(cut -d' ' -f2,3 $T/l/gate/flat3-0/p/list.txt) <(cut -d' ' -f2,3 $T/l/gate/flat3-1/p/list.txt) || fail "boxes, jobs, or the gate's two kinds of look at other places"
[ "$(tail -qn +2 $T/l/gate/*-[01]/p/press.tsv | awk '$2 < .5' | wc -l)" = 0 ] || fail "a gate's place that is not strongly pressed"
HELD="7 13" bash fullrun/lists.sh $T/rolls $T/l2 > /dev/null && fail "a held roll that is not there was let pass"
# gate P's verdicts, on made-up tables of two looks: good; counts 1.12 or .85 in one look; wrong where distance is right
$P - $T <<'PY'
import sys
H = "window place side who n12 n32 n64 n128 n192 n384 off12 off32 off64 off128 off192 off384 next_n next_right turns kept sure_n sure_right mixed_right".split()
def table(name, count, wrong):
    with open(f"{sys.argv[1]}/{name}.tsv", "w", newline="\n") as f:
        f.write("\t".join(H) + "\n")
        for w in range(8):
            for who, off, kept in (("distance", 5 + w % 3, 1000), ("net", 0, 1000 * count), ("net, even", 60 * wrong + w % 2, 1000)): f.write("\t".join(map(str, [w, "plain", 0, who, 900, 800, 0, 0, 0, 0, off, off, 0, 0, 0, 0, 100, 100 - off, 1000, kept, 100, 100, 100])) + "\n")
for n, c, w in (("good", 1.02, 0), ("hair", 1.12, 0), ("few", .85, 0), ("bad", 1., 1)): table(n, c, w)
PY
pg() { local want=$1 e; shift; $P tools/pressgate.py "$@" --group 4 > $T/pg.txt 2>&1; e=$?; [ $e = $want ] || fail "pressgate.py $*: exit $e, not $want: $(tail -1 $T/pg.txt)"; }; G=$T/good.tsv
pg 0 a=$G,$G; pg 4 a=$G,$T/hair.tsv; pg 3 a=$T/hair.tsv,$T/hair.tsv; pg 3 a=$G,$T/few.tsv; pg 3 a=$T/bad.tsv,$G; pg 0 a=$T/bad.tsv,$G w=$G,$G --choose; grep -q "^goes on: w$" $T/pg.txt || fail "pressgate.py chose another"
pg 4 a=$T/bad.tsv,$G w=$G,$T/hair.tsv --choose; grep -q "^asks: w$" $T/pg.txt || fail "pressgate.py asks about another"; pg 3 a=$T/bad.tsv,$G w=$G,$T/few.tsv --choose
# gate P's answers: the lines of run.sh themselves
mkdir -p $T/p/gate $T/p/a $T/p/w; cd $T/p; : > a/done; : > w/done; TR="1 2"; : > train.txt
for r in $TR; do mkdir -p boxes/$r/k; for i in $(seq 100 129); do [ $((i % 8)) -lt 3 ] && k=fine || k=coarse; echo "/x/boxes/$r/p/$i.syn" >> train.txt; printf '%s\tP\tS\t%s\n' $i $k >> boxes/$r/k/looks.tsv; done; done
part=$(sed -n '/answer P1/,/no arm passes/p' $S/fullrun/run.sh | sed '1s/^.*\(\[ \$e != 4 \] || { answer P1\)/\1/; $s/; fi$//'); fun=$(sed -n '/^answer()/,/^ *say "ASKS/p; /^evenly()/,/both kinds of look alike from here/p' $S/fullrun/run.sh); [ -n "$part" ] || fail "gate P's lines"
while IFS='|' read -r txt e yes want; do
  got=$(say() { :; }; eval "$fun"; rm -f even arm train-even.txt P1.yes P1.no; echo "$txt" > gate/P1.txt; [ -z "$yes" ] || echo "$yes" > P1.yes; RW=1; LIST=; (eval "$part"; evenly; echo "$(cat arm) $(sort ${LIST:-train.txt} | uniq -c | awk '{ c[$1]++ } END { print c[1] + 0, c[2] + 0 }')") || echo "ends $?"); [ "$got" = "$want" ] || fail "gate P, $txt, answered '$yes': $got, not $want"
done <<'Q'
goes on: w|0||w 60 0
asks: a|4|a|a 60 0
asks: a|4|a even|a 44 16
asks: a|4||ends 5
none goes on|3||ends 5
a fault|1||ends 1
asks: a|4|zz|ends 1
Q
# home.sh; the machine's side waits with run.sh's own answer()
cd "$S"; printf '#!/bin/sh\nexec bash -c "$1"\n' > $T/r.sh; cat > $T/hold.py <<'PY'
import os, sys
if sys.argv[1] == "run": print("made up: no net was run")
elif os.environ["FAKE"] == "broken": sys.exit("a fault made on purpose")
else: print(f"net: turns ... | wrong ...\nb            1.31 1.15 1.07 | {os.environ['FAKE']} +- 0.7 (8 15 24) | 14 13 14 14 14 | 10413\nv3           1.31 1.15 1.07 | 15.4 +- 0.7 (8 15 24) | 14 13 14 14 14 | 10413")
PY
one() { # the made-up share, the answer that must come, waits, a question at gate P
  local M=$T/m$1 H=$T/h$1 m; mkdir -p $M/b $M/gate; ( cd $M; say() { echo "$(date -u +%T) $*" >> log; }; eval "$(sed -n '/^answer()/,/^ *say "ASKS/p' $S/fullrun/run.sh)"; RW=${3:-12}
    printf 'bignet 1\n' > b/net.txt; head -c 300000 /dev/urandom > b/net.nwc; echo "asks: a" > gate/P1.txt; [ -z "${4:-}" ] || answer P1 "gate P asks: a"; : > b/ready; answer R "gate R is read at home"; say "FULLDONE exit 0" ) & m=$!
  [ -z "${4:-}" ] || ( sleep 12; echo w > $M/P1.yes ) &
  FAKE=$1 HOME_ENV=/dev/null HOLD=$T/hold.py LADDER=none V=none LOCK= PYTHON=$P Q=2 H=$H R="sh $T/r.sh" D=$M timeout 150 sh fullrun/home.sh > $T/h$1.log 2>&1; wait $m
  local got=none; [ ! -e $M/R.yes ] || got=yes; [ ! -e $M/R.no ] || got=no; [ $got = $2 ] || fail "gate R, $1 %: $got, not $2"; cmp -s $M/b/net.nwc $H/b/net.nwc || fail "gate R, $1 %: the net at home is another"
  grep -q HOMEDONE $T/h$1.log || fail "home.sh, $1 %: $(tail -1 $T/h$1.log)"; [ $2 != none ] && [ -z "${4:-}" ] || grep -q "DECIDE BY HAND" $T/h$1.log || fail "home.sh, $1 %: nobody was asked"; }
one 25.0 yes & one 30.1 no & one 27.1 none 4 & one broken none 4 & one 18.0 yes 12 P1 & wait
for f in 25.0 30.1 27.1 broken 18.0; do [ -e $T/h$f.log ] || fail "home.sh, $f"; done
[ ! -e $T/bad ] || exit 1; echo "tests/fullrun.sh: ok"
