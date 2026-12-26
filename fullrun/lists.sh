#!/bin/bash
# lists.sh ROLLS OUT     the boxes of the full run (docs/bignet.md), as lists, from whatever rolls folder it is given; nothing is drawn, no card is needed. Run it again and lists that are there stay
#   ROLLS: a folder for each roll with its B.scr in it, as tools/rolls.sh makes them. With a rolls.tsv only those that end in "good" there count
#   Dials, as variables: PRESSED (.92) the share of the training boxes that are strongly pressed; of the rest every other one is pressed a little, the others not at all. HARD (.7,1) what strongly means: a box's `press`, from, to
#     SHARE (.63) the share seen as a scan of 8 to 9.4 um sees them; BOXES (630) boxes to train on, shared out evenly among the rolls, BOX (1088) their side
#     HELD: the rolls only judged by, by name; else those in ROLLS/held.txt; else those of 203 216 222 226 239 that are there. GB (42) strongly pressed places of each, GBOX (576) their side, in both kinds of look; FB (4) whole boxes of each
#   Writes OUT/rolls.train, rolls.held; boxes/ROLL/p/list.txt, gate/ROLL-0, -1, -big/p/list.txt, each with styles beside it; jobs: a line for each piece of drawing: list, from, how many, scroll, boxes at once
[ -n "${BASH_VERSION:-}" ] || exec bash "$0" "$@"
set -u; [ $# = 2 ] || { sed -n 2,8p "$0"; exit 2; }; S=$(cd "$(dirname "$0")/.." && pwd); R=${1%/} O=${2%/}; mkdir -p "$O/boxes" "$O/gate" || exit 1; P=${PYTHON:-python3}; X=; [ -e "$S/out/boxes.exe" ] && X=.exe; W=${NICE-nice -n 5}
PRESSED=${PRESSED:-.92} HARD=${HARD:-.7,1} SHARE=${SHARE:-.63} BOXES=${BOXES:-630} BOX=${BOX:-1088} GB=${GB:-42} GBOX=${GBOX:-576} FB=${FB:-4}
[ -e "$S/out/boxes$X" ] || { echo "lists.sh: no out/boxes: sh build.sh boxes"; exit 1; }
all=$(for d in "$R"/*/B.scr; do [ -s "$d" ] || continue; n=$(basename "$(dirname "$d")"); [ ! -s "$R/rolls.tsv" ] || awk -F'\t' -v n="$n" '$1 == n && $NF == "good" { ok = 1 } END { exit !ok }' "$R/rolls.tsv" && echo "$n"; done)
held=${HELD:-$(cat "$R/held.txt" 2> /dev/null || echo 203 216 222 226 239)}; for n in $all; do case " $(echo $held) " in *" $n "*) echo "$n" >&3 ;; *) echo "$n" ;; esac; done > "$O/rolls.train" 3> "$O/rolls.held"
T=$(wc -l < "$O/rolls.train") H=$(wc -l < "$O/rolls.held"); [ $T -ge 1 ] && [ $H -ge 1 ] || { echo "lists.sh: $T rolls to train on and $H to judge by in $R: both are needed"; exit 1; }
[ -z "${HELD:-}" ] || for n in $HELD; do grep -qx "$n" "$O/rolls.held" || { echo "lists.sh: HELD names $n, which is not in $R"; exit 1; }; done
NB=$(((BOXES + T - 1) / T)); num() { case $1 in *[!0-9]*) echo $(($(printf %s "$1" | cksum | cut -d' ' -f1) % 1000000)) ;; *) echo "$1" ;; esac; }   # (a roll's seed: its number, or one made of its name)
one() { # folder, roll, places, side, seed, share of coarser looks, presslist's
  local d=$O/$1 r=$2 n=$3 s=$4 e=$5 h=$6; shift 6; [ -s "$d/p/list.txt" ] && return 0; mkdir -p "$d"
  $W "$S/out/boxes$X" "$R/$r/B.scr" "$d/b" --n $n --um 2.4 --side $s --seed $e > "$d/places.txt" && $W $P "$S/tools/looks24.py" "$d/places.txt" "$d/k" --seed $e --share $h > /dev/null && $W $P "$S/tools/presslist.py" "$d/k/list.txt" "$d/p" --seed $e "$@" > /dev/null || { echo "lists.sh: $d failed"; exit 1; }; }
while read -r r; do one "boxes/$r" "$r" $NB $BOX $(($(num "$r") + 1000)) $SHARE --share $PRESSED --press $HARD; done < "$O/rolls.train"
while read -r r; do for k in 0 1; do one "gate/$r-$k" "$r" $GB $GBOX $(($(num "$r") + 2000)) $k --share 1 --press .5,1; done; one "gate/$r-big" "$r" $FB $BOX $(($(num "$r") + 3000)) $SHARE --share .5; done < "$O/rolls.held"
{ while read -r r; do for k in 0 1; do echo "gate/$r-$k 1 $GB $R/$r/B.scr 6"; done; echo "gate/$r-big 1 $FB $R/$r/B.scr 1"; done < "$O/rolls.held"
  for a in $(seq 1 3 $NB); do while read -r r; do echo "boxes/$r $a 3 $R/$r/B.scr 1"; done < "$O/rolls.train"; done; } > "$O/jobs"   # (the gate's first; then every roll gives three before any gives more)
tsv() { while read -r r; do cat "$O/boxes/$r/$1"; done < "$O/rolls.train"; }
echo "$T rolls to train on, $NB boxes each; judged by: $(echo $(cat "$O/rolls.held")), $GB places each in both kinds of look and $FB whole boxes"
echo "$(tsv p/press.tsv | awk -F'\t' -v h="$HARD" 'BEGIN { split(h, a, ",") } $1 != "box" { n++; if ($2 >= a[1] - .0005) s++; else if ($2 > 0) w++ } END { printf "%d boxes: %d strongly pressed (%.2f), %d a little, %d not", n, s, s / n, w, n - s - w }'); $(tsv k/looks.tsv | awk '$1 != "box" { n++; c += $NF == "coarse" } END { printf "%d as a coarser scan (%.2f)", c, c / n }')"
