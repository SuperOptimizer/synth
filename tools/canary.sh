#!/bin/sh
# canary.sh OUT NEW: does a net that saw nothing but our synthetic scrolls find its way in real ones? One command: trains the cube net on what the generator makes, the same net for as many steps on
#   PAINTED boxes and on the OLD generator's scrolls, and scores them beside WSM v3 on the real ladder. The figure that counts is the last table's.
#   NEW: what to train on, as `cube train` takes it: a list of box folders and of "scr FILE.scr um options" lines. The ladder: docs/ladder.md.
# Environment: NWC, MCCDIR (build.sh); MAX: a checkout of max with out/wsm, out/uw, out/synscroll built; V3: its data/wsm3-enc.pt.zst; PYTHON (numpy, scipy)
#   STEPS 60000, SIDE 192, BATCH 2, W 32, WORKERS 12, LR 4e-4, SEEDS "1": the net and the run, the same for both arms; OLD: a list of boxes of the old generator (else made: OLDSCROLLS "ordinary:4001 ..", JOBS, J)
#   VAL: a list of synthetic boxes neither arm trained on; GPU: a prefix for every program on the GPU (a lock); LADDER: the folder of the real boxes (OUT/ladder: fetched, 1.1 GB), RUNGS: only these
#   MINUTES: the training in pieces of so long (a shared machine); ARMS "new old", or "new painted old" with PAINTED: a second list, as NEW, of painted boxes; DRY=1: only say what would run
# A rerun goes on where it stopped: a trained arm, a box's tiles that are there are kept.
set -eu
[ $# -ge 2 ] || { sed -n '2,13s/^# \{0,1\}//p' "$0" >&2; exit 2; }
OUT=$1 NEW=$2
H=$(cd "$(dirname "$0")/.." && pwd); cd "$H"
: "${NWC:?a built nwc}" "${MCCDIR:?the folder of mcc}" "${PYTHON:=python3}" "${STEPS:=60000}" "${SIDE:=192}" "${BATCH:=2}" "${W:=32}" "${WORKERS:=12}" "${LR:=4e-4}" "${SEEDS:=1}" "${PAINTED:=}" "${ARMS:=new ${PAINTED:+painted }old}" "${JOBS:=4}" "${J:=12}" "${GPU:=}" "${MINUTES:=0}"
: "${OLDSCROLLS:=ordinary:4001 packed:4002 lobed:4003 crumpled:4004 square:4005 torn:4006 ragged:4007 folded:4008}" "${OLDVAL:=ordinary:4101 lobed:4102}" "${MAX:=}" "${V3:=}" "${VAL:=}" "${OLD:=}" "${DRY:=}" "${RUNGS:=}" "${LADDER:=$OUT/ladder}"
export NWC_TUNE="${NWC_TUNE:-0}" NWC_SEARCH="${NWC_SEARCH:-0}"
X=; [ -e out/cube.exe ] && X=.exe
say() { echo "canary: $*"; }
run() { if [ -n "$DRY" ]; then echo "+ $*"; else "$@"; fi; }
mkdir -p "$OUT"
[ -n "${NOBUILD:-}" ] || run sh build.sh cube oldsyn
# --- the old generator's boxes: scrolls of 256 slices with thick sheets (max tools/syngen.py's settings for seeds from 4000 on), 24 boxes of 256^3 each, the scroll itself not kept
old() {   # LIST KIND:SEED..
  l=$1; shift; : > "$l.tmp"
  for k; do
    d=$OUT/old/${k%:*}-${k#*:}
    if [ ! -e "$d.ok" ]; then
      a=$("$PYTHON" -c 'import sys, random; s = open(sys.argv[1]).read(); g = {"random": random}; exec(s[s.index("def cfg"):s.index("def one")], g); k, d = sys.argv[2].split(":"); print(*g["cfg"](k, int(d)))' "$MAX/tools/syngen.py" "$k" | tr -d '\r')
      mkdir -p "$OUT/old"
      # shellcheck disable=SC2086
      run env SYNSCROLL="$MAX/out/synscroll$X" sh "$MAX/tools/synscroll/make.sh" "${k%:*}" "${k#*:}" "$d" --nz 256 -j "$J" $a > "$d.log" 2>&1
      run "out/oldsyn$X" "$d" "$d-b" --n 256 --count 24 --seed "${k#*:}" >> "$d.log" 2>&1
      if [ -z "$DRY" ]; then for f in ct.u8 W.f32 u.f32 v.f32 depth.f32 s.i32 turn.i32 hinge.f32 flags.u8 dmg.u8 mid.f32 meta.txt; do rm -f "$d/$f"; done; rmdir "$d" 2>/dev/null || :; : > "$d.ok"; fi
    fi
    for b in "$d"-b-*; do [ ! -d "$b" ] || echo "$b" >> "$l.tmp"; done
  done
  mv "$l.tmp" "$l"
}
case " $ARMS " in *" old "*) if [ -z "$OLD" ]; then [ -n "$MAX" ] || { say "MAX or OLD is needed for the old generator's arm"; exit 2; }; say "the old generator's scrolls: $OLDSCROLLS"
  OLD=$OUT/old.txt; n=0
  if [ -z "$DRY" ]; then for k in $OLDSCROLLS $OLDVAL; do ( old "$OUT/one-$k.txt" "$k" ) & n=$((n + 1)); [ $((n % JOBS)) != 0 ] || wait; done; wait; for k in $OLDSCROLLS $OLDVAL; do [ -s "$OUT/one-$k.txt" ] || { say "$k was not made: see $OUT/old"; exit 1; }; done; fi
  # shellcheck disable=SC2086
  old "$OLD" $OLDSCROLLS; [ -n "$VAL" ] || { VAL=$OUT/val.txt; old "$VAL" $OLDVAL; }
fi ;; esac
# --- the arms: the same net, steps and seeds
for s in $SEEDS; do for a in $ARMS; do
  case $a in new) l=$NEW ;; painted) l=${PAINTED:?a list of painted boxes} ;; old) l=$OLD ;; *) say "no arm $a"; exit 2 ;; esac
  D=$OUT/$a-$s; mkdir -p "$D"
  while [ ! -e "$D/done" ]; do
    say "training $a, seed $s, to step $STEPS"
    # shellcheck disable=SC2086
    run $GPU "out/cube$X" train "$l" "$D" --steps "$STEPS" --side "$SIDE" --batch "$BATCH" --w "$W" --lr "$LR" --workers "$WORKERS" --seed "$s" --minutes "$MINUTES" ${VAL:+--val "$VAL" --val-every 5000 --val-n 24} >> "$D/log" 2>&1 || { tail -5 "$D/log"; say "training $a failed"; exit 1; }
    [ -n "$DRY" ] && break; [ "$MINUTES" = 0 ] || tail -1 "$D/log"
    if grep -q "^step $STEPS " "$D/log"; then : > "$D/done"; fi
  done
done; done
# --- the ladder: fetched and prepared by the real side's tools, which refuse every scan that may not be read
[ -e tools/ladder.py ] || { say "no tools/ladder.py: the arms are trained, nothing real is scored"; exit 0; }
[ -n "${NOBUILD:-}" ] || run sh build.sh ctbox
# shellcheck disable=SC2086
{ run "$PYTHON" tools/realbox.py ladder "$LADDER" $RUNGS; run "$PYTHON" tools/ladder.py prep "$LADDER" $RUNGS; }
L=; [ -z "$V3" ] || L="v3=$OUT/tiles/v3"
for s in $SEEDS; do for a in $ARMS; do L="$L $a-$s=$OUT/tiles/$a-$s"; done; done
grep -v '^#' data/ladder.tsv | tr -d '\r' | sed 1d | while IFS='	' read -r name _ _ _ _ _ _ _ nz ny nx _; do
  case " $RUNGS " in "  "|*" $name "*) ;; *) continue ;; esac
  ct=$LADDER/$name/ct.u8
  tiles() { w=$1; shift; mkdir -p "$OUT/tiles/$w"; say "$w on $name"; run "$@" "$ct" "$nz" "$ny" "$nx" "$OUT/tiles/$w/$name" > "$OUT/tiles/$w/$name.log" 2>&1 < /dev/null || { tail -3 "$OUT/tiles/$w/$name.log"; exit 1; }; }
  # shellcheck disable=SC2086
  [ -z "$V3" ] || tiles v3 $GPU env NWC_PREC_SET="$MAX/data/wsm-dec8.set" "$MAX/out/wsm$X" tiles "$V3"
  # shellcheck disable=SC2086
  for s in $SEEDS; do for a in $ARMS; do tiles "$a-$s" $GPU "out/cube$X" tiles "$OUT/$a-$s/net.nwc"; done; done
done
# shellcheck disable=SC2086
run "$PYTHON" tools/ladder.py score "$LADDER" $L ${RUNGS:+--only "$(echo $RUNGS | tr ' ' ,)"} --json "$OUT/canary.json" | tee "$OUT/canary.txt"
case " $ARMS " in *" old "*" "*|*" "*" old "*)   # every arm against the old generator's of the first seed: the same tiles
  s=${SEEDS%% *}; L="old-$s=$OUT/tiles/old-$s"; for s in $SEEDS; do for a in $ARMS; do [ "$a-$s" = "old-${SEEDS%% *}" ] || L="$L $a-$s=$OUT/tiles/$a-$s"; done; done; [ -z "$V3" ] || L="$L v3=$OUT/tiles/v3"
  # shellcheck disable=SC2086
  run "$PYTHON" tools/ladder.py score "$LADDER" $L ${RUNGS:+--only "$(echo $RUNGS | tr ' ' ,)"} --json "$OUT/arms.json" | tee -a "$OUT/canary.txt" ;;
esac
say "the table and the verdicts: $OUT/canary.txt"
