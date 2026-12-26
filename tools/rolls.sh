#!/bin/sh
# rolls.sh DIR SEED..: rolled, crushed, pressed flat and broken-up scrolls for a training set, one after another; what each is made with is drawn by its seed (tools/rolls.py). DIR/SEED/B.scr is the scroll, DIR/rolls.tsv has a line for each.
#   One that crosses itself, or has an edge over 5 % longer than it came, is thrown out: its B.scr is not made, and its line says so. Made ones are left alone, a crush that was stopped goes on. GPU: a command that waits for the card
#   TURN: seconds after which a press gives the card back and asks for it again
set -u; cd "$(dirname "$0")/.."; D=$1; shift; PY=${PYTHON:-python3}; mkdir -p "$D"; [ -s "$D/rolls.tsv" ] || $PY tools/rolls.py head > "$D/rolls.tsv"
press() {   # press SAID crush's words..: goes on from $p/ck when there is one
  said=$1; shift
  while :; do
    r=; [ ! -s "$p/ck" ] || r="--resume $p/ck"
    ${GPU:-} out/crush "$@" --ckpt "$p/ck" --every 40 ${TURN:+--seconds $TURN} $r >> "$said" 2>&1; e=$?
    [ $e = 3 ] || { [ $e != 0 ] || [ ! -e "$p/ck" ] || rm "$p/ck"; return $e; }
  done
}
for s; do
  p=$D/$s; mkdir -p "$p"; ! grep -q "^$s	" "$D/rolls.tsv" || continue
  $PY tools/rolls.py words "$s" > "$p/words.txt"; w=$(sed -n 1p "$p/words.txt"); c=$(sed -n 2p "$p/words.txt")
  [ -s "$p/R.scr" ] || { out/roll "$p/part.scr" --seed "$s" $w > "$p/roll.txt" 2>&1 && mv "$p/part.scr" "$p/R.scr"; } || { echo "$s: not rolled"; continue; }
  if [ ! -s "$p/C.scr" ]; then
    press "$p/crush.txt" "$p/R.scr" "$p/part.scr" --seed "$s" $c && mv "$p/part.scr" "$p/C.scr" || { echo "$s: not crushed: $(tail -1 "$p/crush.txt")"; continue; }
  fi
  if [ ! -s "$p/P.scr" ]; then   # pressed on between plates (tools/rolls.py, flat); C.scr is the roll before that
    m=$($PY tools/rolls.py press "$s" "$p/C.scr"); echo "$m" > "$p/pressed.txt"
    press "$p/press.txt" "$p/C.scr" "$p/part.scr" --seed "$s" $c --again "$p/R.scr" $m && mv "$p/part.scr" "$p/P.scr" || { echo "$s: not pressed: $(tail -1 "$p/press.txt")"; continue; }
  fi
  out/cross "$p/P.scr" > "$p/cross.txt" 2>&1; l=$($PY tools/rolls.py line "$D" "$s") || { echo "$s: not measured"; continue; }
  case $l in *good) out/breakup "$p/P.scr" "$p/part.scr" --seed "$s" > "$p/breakup.txt" 2>&1 && out/cross "$p/part.scr" > "$p/crossB.txt" 2>&1 && mv "$p/part.scr" "$p/B.scr" || { echo "$s: not broken up, or it crosses itself then"; continue; };; esac
  [ ! -e "$p/ck" ] || rm "$p/ck"; echo "$l" >> "$D/rolls.tsv"; echo "$l"
done
