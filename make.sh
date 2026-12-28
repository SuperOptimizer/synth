#!/bin/sh
# make.sh OUT SEED: one whole scroll and its boxes: roll, crush, cross, breakup, cross, render, and paint if there is a net. The same command again goes on where it stopped; what is there is kept.
#   OUT/S.scr rolled, C.scr crushed, B.scr broken: the scroll; OUT/simple-UM/NNN: rendered boxes; OUT/painted-UM/NNN: painted ones that moved no sheet; OUT/boxes.txt: every good box, a line each, as `cube train` takes them
# Environment (defaults: full size)
#   ROLL "--radius 24 --mm-high 200", CRUSH "", BREAK "", RENDER "--fray 1": more words for these programs
#   PAD 1.6: rolled and crushed as sheets so many times as thick as their papyrus (1: at its bare thickness)
#   UMS "9.6 2.4", BOXES 24 of each, SIDE 256: the boxes; STYLE: a file of styles/ for both sizes, or none (the renderer's defaults), or nothing: one drawn by the seed, never of a scroll of the ladder
#   NET: a trained painter.net (docs/painter.md), PSTYLE: its style (else drawn by the seed); painted boxes only at the net's own voxel size, PUMS "9.6"
#   GPU: words before every program on the GPU (a lock); STINT: crush saves and lets go of the GPU every so many seconds (0: never); MCCDIR, and NWC for NET, as for build.sh; NOBUILD=1; PYTHON: with numpy and scipy (NET only)
set -eu
[ $# = 2 ] || { sed -n '2,10s/^# \{0,1\}//p' "$0" >&2; exit 2; }
mkdir -p "$1"; O=$(cd "$1" && pwd) SEED=$2; [ -z "${NET:-}" ] || NET=$(cd "$(dirname "$NET")" && pwd)/$(basename "$NET"); [ -z "${STYLE:-}" ] || [ "$STYLE" = none ] || STYLE=$(cd "$(dirname "$STYLE")" && pwd)/$(basename "$STYLE")
cd "$(dirname "$0")"
case $(uname -s) in Linux) ;; *) O=$(cygpath -m "$O"); [ -z "${NET:-}" ] || NET=$(cygpath -m "$NET"); [ -z "${STYLE:-}" ] || [ "$STYLE" = none ] || STYLE=$(cygpath -m "$STYLE") ;; esac
: "${ROLL=--radius 24 --mm-high 200}" "${CRUSH:=}" "${PAD:=1.6}" "${BREAK:=}" "${RENDER=--fray 1}" "${UMS:=9.6 2.4}" "${PUMS:=9.6}" "${BOXES:=24}" "${SIDE:=256}" "${STYLE:=}" "${NET:=}" "${PSTYLE:=}" "${GPU:=}" "${STINT:=0}" "${PYTHON:=python3}"
say() { echo "make: $(date +%H:%M:%S) $*"; }
end() { say "$1 failed:"; tail -5 "$2"; exit 1; }
said="seed $SEED roll $ROLL crush $CRUSH break $BREAK pad $PAD"   # a folder belongs to one scroll
[ ! -e "$O/what.txt" ] || [ "$(cat "$O/what.txt")" = "$said" ] || { say "$O holds another scroll: $(cat "$O/what.txt")"; exit 2; }
echo "$said" > "$O/what.txt"
[ -n "${NOBUILD:-}" ] || sh build.sh roll crush cross breakup boxes render ${NET:+paint}
sound() { [ -e "$O/$1.ok" ] || { out/cross "$O/$1.scr" > "$O/$1.cross" 2>&1 || end "cross: $1.scr crosses itself, or" "$O/$1.cross"; grep -E '^(crossings|nearest)' "$O/$1.cross"; : > "$O/$1.ok"; }; }
# shellcheck disable=SC2086
if [ ! -e "$O/S.scr" ]; then say roll; out/roll "$O/part.scr" --seed "$SEED" --pad "$PAD" $ROLL > "$O/roll.txt" 2>&1 || end roll "$O/roll.txt"; mv "$O/part.scr" "$O/S.scr"; grep -E '^(points|length|turns|pitch)' "$O/roll.txt" | tr '\n' ' '; echo; fi
if [ ! -e "$O/C.scr" ]; then
  say crush; [ "$STINT" = 0 ] && t="" || t="--seconds $STINT"
  while :; do
    [ -e "$O/ck" ] && r="--resume $O/ck" || r=""
    # shellcheck disable=SC2086
    $GPU out/crush "$O/S.scr" "$O/part.scr" --seed "$SEED" --ckpt "$O/ck" --every 20 $t $r --pad "$PAD" $CRUSH >> "$O/crush.txt" 2>&1 && break
    e=$?; [ $e = 3 ] || end "crush (exit $e)" "$O/crush.txt"; say "$(grep '^step' "$O/crush.txt" | tail -1 | cut -c1-90)"
  done
  mv "$O/part.scr" "$O/C.scr"; rm -f "$O/ck"; tail -1 "$O/crush.txt"
fi
sound C
# shellcheck disable=SC2086
if [ ! -e "$O/B.scr" ]; then say breakup; out/breakup "$O/C.scr" "$O/part.scr" --seed "$SEED" $BREAK > "$O/breakup.txt" 2>&1 || end breakup "$O/breakup.txt"; mv "$O/part.scr" "$O/B.scr"; fi
sound B
pick() { awk -v s="$SEED" -v k="$1" '{ l[NR] = $0 } END { x = (s * 7919 + k * 104729 + 12345) % 233280; for (i = 0; i < 5; i++) x = (x * 9301 + 49297) % 233280; print l[1 + int(x / 233280 * NR)] }'; }
for um in $UMS; do
  d=$O/simple-$um; mkdir -p "$d"; fine=$(awk -v u="$um" 'BEGIN { print u < 3.5 }')
  case $STYLE in none) y= ;; "") y=$(awk -v f="$fine" 'FILENAME ~ /real.tsv$/ { if ($0 !~ /^#/) { split($0, w, "\t"); if (w[6] ~ /ladder|out|sealed|judge|nolook/) bar[w[1]] = 1 }; next } $1 == "um" && ($2 < 3.5) == f { s = FILENAME; sub(/.*\//, "", s); sub(/_.*/, "", s); if (!(s in bar)) print FILENAME }' data/real.tsv styles/*.txt | pick 1) ;; *) y=$STYLE ;; esac
  if [ ! -e "$d/done" ]; then
    out/boxes "$O/B.scr" "$d" --n "$BOXES" --um "$um" --side "$SIDE" --seed "$SEED" > "$d/list.txt"; : > "$d/todo.txt"
    while read -r p r; do [ -e "$p/box.txt" ] || echo "$p $r" >> "$d/todo.txt"; done < "$d/list.txt"
    say "render: $(wc -l < "$d/todo.txt") boxes at $um um${y:+, $y}"
    # shellcheck disable=SC2086
    $GPU out/render "$O/B.scr" --list "$d/todo.txt" --um "$um" --labels 1 $RENDER ${y:+--style "$y"} > "$d/log.txt" 2>&1 || end render "$d/log.txt"
    : > "$d/done"
  fi
  case " $PUMS " in *" $um "*) ;; *) continue ;; esac
  [ -n "$NET" ] || continue
  q=$O/painted-$um; mkdir -p "$q"; [ ! -e "$q/done" ] || continue
  p=${PSTYLE:-$(out/paint styles "$NET" | cut -f1 | tr -d '\r' | pick 2)}; : > "$q/todo.txt"; pairs=
  while read -r b _; do k=$q/${b##*/}; [ -e "$k/box.txt" ] || echo "$b $k $p $((SEED + 1))" >> "$q/todo.txt"; grep -q '^checked' "$k/box.txt" 2>/dev/null || pairs="$pairs $b $k"; done < "$d/list.txt"
  say "paint: $(wc -l < "$q/todo.txt") boxes, $p"
  # shellcheck disable=SC2086
  [ ! -s "$q/todo.txt" ] || $GPU out/paint many "$q/todo.txt" --net "$NET" --whole 1 > "$q/log.txt" 2>&1 || end paint "$q/log.txt"
  # shellcheck disable=SC2086
  [ -z "$pairs" ] || "$PYTHON" tools/paintcheck.py check $pairs > "$q/check.txt" 2>&1 || say "$(grep -c '^FAIL' "$q/check.txt") painted boxes moved a sheet: left out"
  : > "$q/done"
done
for b in "$O"/simple-*/*/box.txt; do [ ! -e "$b" ] || echo "${b%/box.txt}"; done > "$O/boxes.txt"
for b in "$O"/painted-*/*/box.txt; do [ ! -e "$b" ] || ! grep -q '^checked ok' "$b" || echo "${b%/box.txt}"; done >> "$O/boxes.txt"
say "done: $(wc -l < "$O/boxes.txt") boxes in $O/boxes.txt"
