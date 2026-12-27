#!/bin/sh
# judge.sh OUT REAL MADE [AGAINST]   fresh critics on a folder of real boxes and one of drawn or painted ones (docs/critic.md, part B): four, each tested on scrolls and rolls it never saw. The answer: OUT/score.txt
#   REAL: boxes STYLE_rN (realbox.py painter --best 10-12 REAL), never any that a painter was trained or tuned on. MADE: boxes STYLE_sROLL_N, or STYLE_rN: real boxes painted anew, each in the same part as its original. AGAINST: an earlier OUT with boxes of the same names; the difference is told too
# Wants MCCDIR, NWC (built), PY, a card with 1.7 GB free; STEPS (7000: at 3000 the critics of painted boxes were still learning, .805 that became .975), THREADS (8), MORE (further words for critic train). Stopped, the same call goes on with the part that was not done.
set -e
[ $# -ge 3 ] || { sed -n '2,4p' "$0"; exit 2; }
o=$1 r=$2 m=$3 g=${4:-}; h=$(dirname "$0")/..; C="${PY:=python3} $h/tools/critic.py"
c=$h/out/critic; [ -e "$c" ] || c=$h/out/critic.exe; [ -e "$c" ] || (cd "$h" && sh build.sh critic)
[ -e "$c" ] || c=$h/out/critic
mkdir -p "$o"; if [ ! -e "$o/list" ]; then
  set -- "$m"/*_s[0-9]*_[0-9]*; [ -e "$1" ] || set -- "$m"/*_r[0-9]*; [ -e "$1" ] || { echo "no boxes in $m"; exit 1; }
  $C deal "$o/list" --real "$r"/*_r[0-9]* --made "$@" --both 1
fi
for k in 0 1 2 3; do
  [ -e "$o/$k/done" ] && continue
  mkdir -p "$o/$k"; "$c" train "$o/list" ${MORE:-} --out "$o/$k" --fold $k --levels 3 --steps "${STEPS:-7000}" --greys "$h/data/levels-old.tsv" --threads "${THREADS:-8}" > "$o/log$k" 2>&1 || { tail -5 "$o/log$k"; exit 1; }
  : > "$o/$k/done"
done
{
  echo "real $r, made $m: $(grep -c '^0' "$o/list") and $(grep -c '^1' "$o/list") boxes; .5: not to be told apart, 1: always"
  echo "solid places (over 95 % papyrus):"; $C score "$o" --share .95,1.01
  echo "layered places (30 to 95 %):"; $C score "$o" --share .3,.95
  echo "all places:"; $C score "$o"
  if [ -n "$g" ]; then echo "less than $g, solid:"; $C pair "$o" "$g" --share .95,1.01 --by scroll; echo "layered (30 to 95 %):"; $C pair "$o" "$g" --share .3,.95 --by scroll; echo "all:"; $C pair "$o" "$g" --by scroll; fi
  grep -h '^AUC' "$o"/log[0-3]
  # how far each critic still rose in its last sixth, by its own training patches: over .02 it was not done, and its score is only the least that can be told
  for k in 0 1 2 3; do awk -F'\t' -v k=$k '/^[0-9]/ { s[n] = $1; a[n++] = $3 } END { e = s[n - 1]; for (i = 0; s[i] < e * 5 / 6 - 1; i++); d = a[n - 1] - a[i]; printf "part %d rose by %.3f from step %d to %d%s\n", k, d, s[i], e, d > .02 ? ": NOT DONE LEARNING" : "" }' "$o/$k/loss.tsv"; done
} > "$o/score.txt"
cat "$o/score.txt"
