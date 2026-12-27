#!/bin/sh
# tunejudge.sh W [STAGE..]   a painter judged by fresh critics as it is, tuned against a critic, judged again (docs/critic.md, part B). All in W; what is done stays, the same call goes on. Stages, in this order if none is named:
#   paint0   set B painted by NET as it is          judge0  fresh critics on it: W/judge0/score.txt
#   teacher  set A painted by NET, and a critic trained on that and on the painter's own real boxes: it begins as the teacher
#   tune     NET tuned on set A, beside the teacher: W/tune/painter.net
#   paint1   set B painted by the tuned net         judge1  fresh critics on it, and the difference to judge0: W/judge1/score.txt
#   drawn    fresh critics on set B as it is drawn (against the same real boxes, so partly the reconstruction is judged where the look is an old scan's)
# Wants: NET; A, B: folders of tools/judgeset.sh; REAL: the painter's boxes, ranks 1 to 9; JREAL: ranks 10 to 12, which nothing trains on; MCCDIR, NWC (built), NWC_MCC, NWC_CACHE, PY.
# Settings: S K N (R in use: 6 3 .015; S 0: no R), WALK (16) and ORDER (2): steps from noise, the same for the untuned net, in the tuning and for the tuned one; THROUGH (8: so many of them, the last, have the gradient), TUNE (2500 steps), TEACH (7000), PUSH (.5), BATCH (2), PATCH (96), THREADS (16), PAINT (further words for paint, both nets), TUNEX (for tune); STEPS and MORE as for judge.sh. The first mention of a word counts, so these go before the script's own
set -e
[ $# -ge 1 ] || { sed -n '2,10p' "$0"; exit 2; }
W=$1; shift; h=$(cd "$(dirname "$0")/.." && pwd); : "${NET:?}" "${A:?}" "${B:?}" "${REAL:?}" "${JREAL:?}" "${PY:=python3}" "${S:=6}" "${K:=3}" "${N:=.015}" "${WALK:=16}" "${ORDER:=2}" "${THREADS:=16}"; export PY THREADS
[ $# -gt 0 ] || set -- paint0 judge0 teacher tune paint1 judge1
mkdir -p "$W"; for p in paint critic; do [ -e "$h/out/$p" ] || [ -e "$h/out/$p.exe" ] || (cd "$h" && sh build.sh $p); done
x=; [ -e "$h/out/paint" ] || x=.exe
say() { echo "$(date -u +%H:%M:%S) $*" | tee -a "$W/log"; }
jobs() {   # SET OUT: a line a box, IN OUT STYLE SEED; the drawing's look in the scan's newest reconstruction (data/painter.tsv), and so named
  "$PY" - "$h" "$1" "$2" <<'X'
import glob, os, re, sys, zlib
h, s, o = sys.argv[1:]; L = [l.rstrip("\n").split("\t") for l in open(h + "/data/painter.tsv", encoding="utf-8") if l.strip() and l[0] != "#"]; st = {}
for l in L[1:]:
    r = dict(zip(L[0], l))
    if int(r["rank"]) > 9 and 8 <= float(r["um"]) <= 10.5: st[r["style"]] = (r["scroll"], r["level"])
for d in sorted(glob.glob(s + "/*_s*_*")):
    m = re.fullmatch(r"(.+)_(s\d+_\d+)", os.path.basename(d))
    if not m or not os.path.exists(d + "/ph.f32"): continue
    k = m[1]
    if k not in st:
        q = [n for n, v in st.items() if v == (k.split("_")[0], k.split("_L")[-1])]
        if len(q) != 1: print("no one style for the look, left out:", k, q, file=sys.stderr); continue   # (PHerc0172, 7.9 um: no painter has it)
        k = q[0]
    print(d, f"{o}/{k}_{m[2]}", k, 1 + zlib.crc32(m[2].encode()))
X
}
paint() {   # SET OUT NET STEPS
  mkdir -p "$2"; jobs "$1" "$2" > "$2.jobs"; n=$(wc -l < "$2.jobs"); while read -r a b c; do [ -e "$b/box.txt" ] || echo "$a $b $c"; done < "$2.jobs" > "$2.todo"
  if [ -s "$2.todo" ]; then
    # shellcheck disable=SC2086
    "$h/out/paint$x" many "$2.todo" ${PAINT:-} --net "$3" --steps "$4" --order "$ORDER" --rs "$S" --rk "$K" --rn "$N" --whole 1 --labels 0 --threads "$THREADS" > "$2.log" 2>&1 || { tail -5 "$2.log"; exit 1; }
  fi; say "$2: $n boxes; $(tail -2 "$2.log" | head -1)"
}
for s; do say "$s"; case $s in
  paint0) paint "$B" "$W/B0" "$NET" "$WALK";;
  judge0) sh "$h/tools/judge.sh" "$W/judge0" "$JREAL" "$W/B0";;
  drawn) sh "$h/tools/judge.sh" "$W/drawn" "$JREAL" "$B";;
  teacher) paint "$A" "$W/A0" "$NET" "$WALK"; mkdir -p "$W/teacher"
    { ls -d "$REAL"/*_r[1-4] | awk '{ n = $0; sub(/.*\//, "", n); sub(/_r[0-9]+$/, "", n); print "0\t0\t" n "\t" $0 }'; ls -d "$W/A0"/*_s*_* | awk '{ n = $0; sub(/.*\//, "", n); sub(/_s[0-9]+_[0-9]+$/, "", n); print "1\t0\t" n "\t" $0 }'; } > "$W/teacher/all"
    awk -F'\t' 'FILENAME == ARGV[1] { sub(/\r$/, ""); if ($0 !~ /^#/) no[$0]; next } FNR == 1 { pass++ } { b = $4; sub(/.*\//, "", b); if (b in no) next } pass == 1 { if ($1 == 1) m[$3]; else r[$3]; next } ($3 in m) && ($3 in r)' \
      "$h/data/critic-leave.txt" "$W/teacher/all" "$W/teacher/all" > "$W/teacher/list"   # looks that both sides have; no box with the holder in it
    # shellcheck disable=SC2086
    [ -e "$W/teacher/critic.net" ] || "$h/out/critic$x" train "$W/teacher/list" ${MORE:-} --out "$W/teacher" --fold 9 --levels 3 --steps "${TEACH:-7000}" --threads "$THREADS" > "$W/teacher/log" 2>&1 || { tail -5 "$W/teacher/log"; exit 1; }
    say "$(tail -1 "$W/teacher/log")";;
  tune) jobs "$A" x | awk '{ print $1, $3 }' > "$W/drawnA"
    # shellcheck disable=SC2086
    "$h/out/paint$x" tune ${TUNEX:-} --net "$NET" --critic "$W/teacher/critic.net" --drawn "$W/drawnA" --list "$h/data/painter.tsv" --data "$REAL" --out "$W/tune" --rs "$S" --rk "$K" --rn "$N" --walk "$WALK" --order "$ORDER" --through "${THROUGH:-8}" --batch "${BATCH:-2}" --patch "${PATCH:-96}" \
      --steps "${TUNE:-2500}" --alone 100 --push "${PUSH:-.5}" --save 500 --threads "$THREADS" > "$W/tune.log" 2>&1 || { tail -5 "$W/tune.log"; exit 1; }
    say "step critic auc pull lock1 lock2 lock3 anchor weight grad ms waited"; tail -4 "$W/tune.log" | tee -a "$W/log";;
  paint1) paint "$B" "$W/B1" "$W/tune/painter.net" "$WALK";;
  judge1) sh "$h/tools/judge.sh" "$W/judge1" "$JREAL" "$W/B1" "$W/judge0";;
  *) echo "no such stage: $s"; exit 2;;
esac; done; say done
