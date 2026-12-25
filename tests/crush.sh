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
