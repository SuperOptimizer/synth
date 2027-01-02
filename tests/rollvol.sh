#!/bin/sh
# rollvol.sh: a perfect spiral, wound either way and drawn in boxes side by side, read back as the winding net would read it: turns, middle line, picture; and a strip of ink laid on it (rollink), read by geometry alone as a reader at its middle would see it. CPU alone. PY: a python (3.14, or with zstandard) with numpy
set -e
cd "$(dirname "$0")/.."
: "${MCCDIR:?the folder of mcc}"
PY=${PY:-python3} O=${O:-out/trv}
case $(uname -s) in Linux) H=linux-x64 X= ;; *) H=windows-x64 X=.exe ;; esac
mkdir -p "$O"; [ -n "$NOBUILD" ] || sh build.sh render rollvol rollink
"$MCCDIR/mcc$X" -std=c23 -Wall -Wextra -O2 -march=native -ffp-contract=off -D_GNU_SOURCE -Iinclude -isystem "$MCCDIR/$H/ext/include" -o "$O/mkscr$X" tests/mkscr.c -lm
for hand in 1 -1; do
  d=$O/h$hand; mkdir -p "$d"; "$O/mkscr$X" spiral "$d/S.scr" hand=$hand turns=4 high=2
  "out/rollvol$X" grid "$d/S.scr" 9.6 128 > "$d/grid.txt"; sed "s#^#$d/#" "$d/grid.txt" > "$d/list.txt"; sed "s# .*##" "$d/list.txt" > "$d/boxes.txt"
  MCUDA_BACKEND=cpu MCUDA_THREADS=${THREADS:-6} "out/render$X" "$d/S.scr" --um 9.6 --list "$d/list.txt" --labels 1 > "$d/log" || { tail -5 "$d/log"; exit 1; }
  "out/rollvol$X" "$d/S.scr" "$d/V" "$d/boxes.txt" --name spiral
  "$PY" tests/rollvol_check.py "$d/V" "$d/boxes.txt" $hand
  "$PY" tests/rollink_check.py make "$d/strip" 35.1 1.87
  "out/rollink$X" "$d/strip" "$d/S.scr" "$d/boxes.txt"
  "$PY" tests/rollink_check.py read "$d/strip" "$d/S.scr" "$d/boxes.txt" $hand
  "$PY" tools/rollflat.py check "$d/S.scr" "$d/boxes.txt" --strip "$d/strip" --of pen --win 128 --least .95
  W=128x160; "$PY" tools/rollflat.py cut "$d/S.scr" "$d/boxes.txt" "$d/was.raw" --win $W --most 4; "$PY" tests/rollput_check.py change "$d/was.raw" "$d/made.raw" $W
  "$PY" tools/rollflat.py put "$d/S.scr" "$d/boxes.txt" "$d/was.raw" "$d/made.raw" "$d/was.tsv" --win $W; awk '{ p = NF > 1 ? $2 : $1; print $1, p ".ink" }' "$d/boxes.txt" > "$d/inked.txt"
  "$PY" tools/rollflat.py cut "$d/S.scr" "$d/inked.txt" "$d/back.raw" --win $W --most 4; "$PY" tests/rollput_check.py back "$d/was.raw" "$d/made.raw" "$d/back.raw" $W
done
