#!/bin/sh
# text.sh: a text as a page of pen strokes, its tables, its measures, closed ground; with NWC also the ink net's program on the CPU (no judge of how good a net is). MCCDIR. No real map.
set -e
cd "$(dirname "$0")/.."; here=$(pwd -W 2>/dev/null || pwd)
case $(uname -s) in Linux) X= H=linux-x64 ;; *) X=.exe H=windows-x64 ;; esac
R=$here/out O=$here/${O:-out/tt} bad=0; rm -rf "$O"; mkdir -p "$O/free"
for p in script strip inkmap; do [ -e "out/$p$X" ] || sh build.sh $p; done
[ -e "out/textcheck$X" ] && [ "out/textcheck$X" -nt tests/textcheck.c ] || "$MCCDIR/mcc$X" -std=c23 -Wall -Wextra -O2 -D_GNU_SOURCE -isystem "$MCCDIR/$H/ext/include" -o "out/textcheck$X" tests/textcheck.c -L"$MCCDIR/$H/ext/lib" -lz -lm
S=$R/script$X P=$R/strip$X M=$R/inkmap$X K=$R/textcheck$X
ok() { name=$1; shift; if note=$("$@" 2>&1); then echo "ok   $name: $note"; else echo "FAIL $name: $note"; bad=1; fi; }
mkstrip() { sh tools/text/strip.sh "$O/t.txt" "$@" --verse 1 --plain 1 >/dev/null 2>&1; }
i=0; while [ $i -lt 30 ]; do echo "Ἄνδρα μοι ἔννεπε, Μοῦσα, πολύτροπον, ὃς μάλα πολλὰ"; echo "πλάγχθη, ἐπεὶ Τροίης ἱερὸν πτολίεθρον ἔπερσε·"; i=$((i + 1)); done > "$O/t.txt"
"$S" say "$O/t.txt" > "$O/said"; "$S" lay "$O/t.txt" "$O/lay" --verse 1 --style plain --seed 5 >/dev/null
ok "capitals, no accents, lunate sigma, and the table of letters is the text" "$K" said "$O/said" "$O/lay/letters.tsv" "ΑΝΔΡΑΜΟΙΕΝΝΕΠΕΜΟΥϹΑΠΟΛΥΤΡΟΠΟΝΟϹΜΑΛΑΠΟΛΛΑ"
"$S" draw "$O/lay" "$O/whole" --um 37.448 --org 0,0 --n 1200,1600 >/dev/null; "$S" draw "$O/lay" "$O/part" --um 37.448 --org 300,410 --n 700,900 >/dev/null
ok "a part of a strip is the strip's part" "$K" part "$O/whole" 1200 1600 "$O/part" 300 410 700 900
ok "every letter stands in its box" "$K" boxes "$O/whole" 1200 1600 "$O/lay/letters.tsv"
mkstrip "$O/a" --seed 5 --wear .2; mkstrip "$O/b" --seed 5 --wear .2; mkstrip "$O/c" --seed 5 --wear .6
ok "the same seed, the same strip" cmp "$O/a.ink" "$O/b.ink"; ok "wear leaves the writing alone" cmp "$O/a.pen" "$O/c.pen"; ok "more wear, less ink" "$K" fewer "$O/c.ink" "$O/a.ink" .8
"$K" sine "$O/s" 300 400; "$P" place "$O/s" 300 400 0 200 "$O/s2" 600 800 0; "$P" place "$O/s" 300 400 200 400 "$O/s2" 600 800 400; ok "twice as fine is the same picture, in two parts too" "$K" sined "$O/s2" 600 800
known() {   # line height slant pen: with the pen the letter is taller
  mkstrip "$O/known" --seed 4 --wear .2 --line "$1" --height "$2" --slant "$3" --pen "$4"
  # shellcheck disable=SC2046
  "$P" map "$O/known.ink" $(sed -n 's/^n //p' "$O/known.txt") "$O/known-000.png"; "$M" measure known "$O/known-000.png" | awk -F'\t' -v l="$1" -v h="$2" -v s="$3" -v p="$4" '{printf "line %s of %s, height with the pen %s of %s, slant %s of %s, stroke %s of %s", $4, l, $7, h, $8, s, $9, p; a = $4 - l; b = $7 - h; c = $8 - s; d = $9 - p; exit !(a < .1 && a > -.1 && b > -.05 && b < .45 && c < 3 && c > -3 && d < .1 && d > -.1)} END {if (!NR) exit 1}'
}
ok "measures come back" known 5 2 2 .34; ok "measures come back" known 6.2 2.5 -6 .4
printf 'known\tlearn\t0\t-\t-\t.01\n' > "$O/s.tsv"; nolist() { [ -z "$(sh tools/text/measure.sh "$O" "$O/s.tsv" "$O/free" 2>"$O/said")" ] && grep "left out" "$O/said"; }; ok "no list of closed ground, no measure" nolist
"$K" ground "$O/free"; for i in 0 1; do "$M" open "$O/free/x-00$i.png" "$O/free/x" "$O/free/x-001.png" "$O/open$i"; done; ok "closed ground is as if never read" "$K" closed "$O/open0" "$O/open1"
"$K" seam "$O/seam" "$O/true"; "$M" unseam "$O/seam" 600 700 "$O/mended"; ok "seams go, strokes stay" "$K" seamed "$O/mended" "$O/true"
if [ -n "${NWC:-}" ]; then
  [ -e "out/ink2d$X" ] || sh build.sh ink2d
  N=$R/ink2d$X D=$O/set; mkdir -p "$D"; echo "# name hand ny nx use" > "$D/pieces.tsv"
  for k in 0 1 2 3; do
    h=a u=learn; [ $k -lt 2 ] || h=b; [ $((k % 2)) -eq 0 ] || u=judge
    "$S" lay "$O/t.txt" "$O/lay" --seed $k --hand $((11 + k / 2)) >/dev/null; "$S" draw "$O/lay" "$O/p" --um 37.448 --org 600,300 --n 512,768 --pen .6 >/dev/null; "$K" tone "$O/p" 512 768 $k "$D/$h$k.u8"; "$N" thin "$D/$h$k.u8" 512 768 "$D/$h$k.ln" >/dev/null; "$K" wins 512 768 "$D/$h$k.win"; printf '%s\t%s\t512\t768\t%s\n' $h$k $h $u >> "$D/pieces.tsv"
  done
  ok "bare lines lie in the middle of strokes" "$K" lines "$D/b3.u8" "$D/b3.ln" 512 768
  "$N" train --set "$D" --out "$O/net" --steps 4 --batch 2 --width 16 --letters 0 --save 2 --say 2 --threads 2 >/dev/null 2>"$O/err" || cat "$O/err"; ok "a tiny net is taught and kept" ls "$O/net/ink2d.net"
  head -c $((384 * 768)) "$D/b3.ln" > "$O/q"; "$P" cut "$O/q" 384 768 0 640 "$O/q0"; "$P" cut "$O/q" 384 768 192 640 "$O/q1"
  ink() { l=$1 w=$2 ox=$3 o=$4; shift 4; "$N" draw "$O/$l" 384 "$w" "$O/$o" --net "$O/net/ink2d.net" --set "$D" --style a:1,b:1 --steps 3 --seed 9 --org "0,$ox" --batch 2 --threads 2 "$@" >/dev/null 2>"$O/err" || cat "$O/err"; }
  ink q0 640 0 w; ink q0 640 0 w2; ink q1 448 192 c; ink q0 640 0 l0 --loose 0; ink q0 640 0 l9 --loose 1e9
  ok "the same seed draws the same" cmp "$O/w" "$O/w2"; ok "a part is drawn as the whole, but for its edge" "$K" part "$O/w" 384 640 "$O/c" 0 192 384 448 300
  ok "let go never, the lines count for all" cmp "$O/w" "$O/l0"; gone() { ! cmp -s "$O/w" "$O/l9"; }; ok "let go at once, they count for nothing" gone
  "$N" train --set "$D" --out "$O/more" --from "$O/net/ink2d.net" --axial 1 --strip 7 --lr 0 --steps 1 --batch 2 --letters 0 --threads 2 >/dev/null 2>"$O/err" || cat "$O/err"
  "$N" draw "$O/q0" 384 640 "$O/x1" --net "$O/more/ink2d.net" --set "$D" --style a:1,b:1 --steps 3 --seed 9 --batch 2 --threads 2 >/dev/null 2>"$O/err" || cat "$O/err"; ok "new branches leave an old net as it was" cmp "$O/w" "$O/x1"
  "$N" train --set "$D" --out "$O/big" --from "$O/more/ink2d.net" --window 256x512 --shift 1.4 --weight 1 --steps 2 --batch 1 --letters 0 --threads 2 >/dev/null 2>"$O/err" || cat "$O/err"
  for i in 3 4; do "$N" draw "$O/q0" 384 640 "$O/x$i" --net "$O/big/ink2d.net" --set "$D" --style a:1 --steps 3 --seed 9 --window 512x512 --threads 2 >/dev/null 2>"$O/err" || cat "$O/err"; done; ok "taught on a larger window, drawn on a larger one still" cmp "$O/x3" "$O/x4"
else echo "ink2d: left out, NWC (a built nwc) is not given"; fi
[ -n "${KEEP:-}" ] || rm -rf "$O"
exit $bad
