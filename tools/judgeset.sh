#!/bin/sh
# judgeset.sh A|A2|B|T|U|H OUTDIR [ROLL..]: the drawn boxes the second painter is tuned on (A: 136 of 192^3, 14 rolls; A2: 68 on 2 of these rolls, each look on both) or judged on (B: 68 of 320^3, 8 other rolls), and those that two unrolling nets learn from, painted and unpainted (T: 192 of 256^3, clear of B's boxes), the same at places by chance (U: 192 of 256^3 on T's rolls, clear of B's; H: 256^3 on rolls no net learns from), at 9.6 um, from nothing but this repo: data/judgeset.tsv says which boxes lie where and whose look they have
#   A look of a scroll marked `out` in data/real.tsv is laid in B and H only, which nothing learns from; the other boxes stay as they were
#   ROLLS (OUTDIR/rolls): a roll's folder there with B.scr is taken as it is, else tools/rolls.sh makes it from its seed (rolled, crushed, pressed, broken up). ROLL..: only the boxes of these rolls, in this order
#   Drawn: render --fray 1, tools/presslist.py with its defaults, the layers' slant on (askew ASKEW, 1.5 mm, 100, spread 1), a look's press_slits times SLITS: 60 and 1, for U and H 110 and .5 (docs/runs-december.md, "The second drawing of set U"). OUTDIR/BOX: ct.u8, ph.f32, see.u8, box.txt. ALL=1 keeps the other labels too
#   PYTHON, GPU, TURN: as for rolls.sh. LISTS=1 only lays out what would be drawn. Needs out/{roll,crush,cross,breakup,render}
set -eu; cd "$(dirname "$0")/.."; S=$1 O=$2; shift 2; PY=${PYTHON:-python3}; R=${ROLLS:-$O/rolls}; T=data/judgeset.tsv; mkdir -p "$O/l"
case $S in A) seed=71;; B) seed=72;; A2) seed=73;; T) seed=74;; U) seed=75;; H) seed=76;; *) echo "judgeset.sh A|A2|B|T|U|H OUTDIR [ROLL..]"; exit 2;; esac
case $S in U|H) A=${ASKEW:-110} F=${SLITS:-.5};; *) A=${ASKEW:-60} F=${SLITS:-1};; esac
[ $# -gt 0 ] || set -- $(awk -v s="$S" '$1 == s && !($2 in d) { d[$2]; print $2 }' $T)
for r; do
  [ -n "${LISTS:-}" ] || [ -s "$R/$r/B.scr" ] || { sh tools/rolls.sh "$R" "$r"; [ -s "$R/$r/B.scr" ] || { echo "roll $r was not made: its boxes are missing"; continue; }; }
  : > "$O/l/$r.l"
  for w in 0 1; do
    awk -v s="$S" -v r="$r" -v w=$w -v o="$O" '$1 == s && $2 == r && $3 == w { print o "/" $4, $5, $6 "," $6 "," $6, "styles/" $7 ".txt" }' $T > "$O/l/$r.$w"; [ -s "$O/l/$r.$w" ] || continue
    [ $w = 0 ] && k= || k="--share 1 --press 1,1 --gap 88,90"
    $PY tools/presslist.py "$O/l/$r.$w" "$O/l/p$r.$w" --seed $((seed * 1000 + r)) --askew "$A,1.5,100,1" --slits "$F" $k > /dev/null
    tr -d '\r' < "$O/l/p$r.$w/list.txt" | awk -v o="$O" -v s="$S" 'FILENAME != "-" { split($0, f, "\t"); if (s !~ /^[BH]$/ && f[6] ~ /(^|,)out(,|$)/) out[f[1]] = 1; next } { n = split($1, a, "/"); split(a[n], k, "_"); if (k[1] in out) next; $1 = o "/" a[n]; print }' data/real.tsv - >> "$O/l/$r.l"
  done
  [ -z "${LISTS:-}" ] || continue
  ${GPU:-} out/render "$R/$r/B.scr" --list "$O/l/$r.l" --um 9.6 --fray 1 --labels 1 > "$O/l/$r.log" 2>&1 || { tail -n 1 "$O/l/$r.log"; exit 1; }
  while read -r d x; do [ -s "$d/ph.f32" ] || { echo "$d is not whole"; exit 1; }; [ -n "${ALL:-}" ] || rm -f "$d/T.f32" "$d/w.f32" "$d/uv.f32" "$d/n.i8" "$d/m.u8"; done < "$O/l/$r.l"; echo "$S roll $r: $(wc -l < "$O/l/$r.l") boxes"
done
