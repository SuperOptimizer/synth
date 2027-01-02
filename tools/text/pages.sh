#!/bin/sh
# pages.sh TEXTS HANDS SET N [SEED [J]]: N made pages in many hands as a set for src/ink2d.c, with every letter's place known: to teach a reader of letters, and to test it.
# TEXTS: a folder of texts (texts.sh); HANDS: a folder of scribes' letters, NAME.txt. The pages of J of the hands (by lot) are marked judge, every eighth page: no page to learn from is written by them. Every fifth page is in our own letters.
# Sizes, gaps, slants and pens are drawn wider than any scroll's own. SET/NAME.u8 the whole strokes, 37.448 um a pixel (1 none .. 255 ink), .ln bare lines, .let the letters (class y0 x0 y1 x1 sure), .win
set -e
here=$(cd "$(dirname "$0")/../.." && (pwd -W 2>/dev/null || pwd)); case $(uname -s) in Linux) X= ;; *) X=.exe ;; esac; B=${OUTDIR:-$here/out}
texts=$1 hands=$2 out=$3 n=$4 seed=${5:-1} J=${6:-0}; mkdir -p "$out"; echo "# name hand ny nx use" > "$out/pieces.tsv"
ls "$hands" | grep '^[^-]*\.txt$' | awk -v s="$seed" 'BEGIN {srand(s)} {print rand() "\t" $0}' | sort -n | cut -f2 > "$out/hands.lot"; ls "$texts"/*.txt > "$out/texts.lot"; nh=$(wc -l < "$out/hands.lot") nt=$(wc -l < "$out/texts.lot")
i=0; while [ $i -lt "$n" ]; do
  # shellcheck disable=SC2046
  set -- $(awk -v i=$i -v s="$seed" -v nh="$nh" -v nt="$nt" -v J="$J" 'function u(a, b) {return a + (b - a) * rand()} function g() {return sqrt(-2 * log(1 - rand())) * cos(6.2831853 * rand())}
    BEGIN {srand(s * 100003 + i); rand(); judge = J && i % 8 == 0; h = judge ? 1 + int(i / 8) % J : i % 5 == 1 ? 0 : 1 + J + int(rand() * (nh - J)); t = u(1.5, 3.3); printf "%s %d %d %.4f ", judge ? "judge" : "learn", h, 1 + int(rand() * nt), rand()
    printf "--height %.3f --width %.4f --gap %.3f --line %.3f --col %.2f --cgap %.2f --rows %d --slant %.2f --lean %.3f --pen %.3f --contrast %.3f --nib %.1f --bob %.3f --tilt %.2f --top 5 --foot 5 --margin 5", t, u(.8, 1.2), t * u(.02, .16), t * u(1.6, 3), t * u(22, 34), u(6, 14), int(u(8, 16)), 4 * g(), u(0, 3), u(.24, .55), u(0, .5), u(0, 90), u(.02, .12), .5 * g()
    if (h) printf " --shape .01 --wobble .008"; else printf " --shape %.3f --wobble %.3f", u(.02, .06), u(.01, .03)}')
  use=$1 h=$2 t=$(sed -n "$3p" "$out/texts.lot") at=$4; shift 4; nm=$(printf 'p%04d' $i) hand=own own=; if [ "$h" -gt 0 ]; then f=$(sed -n "${h}p" "$out/hands.lot"); hand=${f%.txt}; own="--letters $hands/$f"; fi
  v=0; case $t in *odyssey*) v=1 ;; esac; k=$(wc -l < "$t"); k=$(awk -v k="$k" -v a="$at" 'BEGIN {print 1 + int(a * (k > 31 ? k - 30 : 1))}'); sed -n "$k,$((k + 59))p" "$t" > "$out/$nm.txt"; d=$out/$nm.d
  # shellcheck disable=SC2086
  (cd "$here"; "$B/script$X" lay "$out/$nm.txt" "$d" --seed $((seed * 1000 + i)) --verse $v $own "$@" > /dev/null)
  # shellcheck disable=SC2046
  set -- $("$B/strip$X" plan "$d"); H=$((2 * $1)) W=$((2 * ($2 < 5000 ? $2 : 5000)))
  "$B/script$X" draw "$d" "$out/$nm.pen" --um 18.724 --org 0,0 --n $H,$W --threads 1 > /dev/null; "$B/strip$X" pen "$out/$nm.pen"; "$B/strip$X" letters "$d" 0 $((W / 50)) "$out/$nm.letters"
  # shellcheck disable=SC2046
  set -- $("$B/strip$X" page "$out/$nm.pen" $H $W "$out/$nm.letters" "$out/$nm.u8" "$out/$nm.let" --win "$out/$nm.win"); "$B/ink2d$X" thin "$out/$nm.u8" "$1" "$2" "$out/$nm.ln" --threads 1 > /dev/null
  [ ! -s "$out/$nm.win" ] || printf '%s\t%s\t%s\t%s\t%s\n' "$nm" "$hand" "$1" "$2" "$use" >> "$out/pieces.tsv"
  rm -f "$out/$nm.txt" "$out/$nm.pen" "$out/$nm.letters" "$d/letters.tsv" "$d/strip.txt" "$d/strokes.f32"; rmdir "$d"; i=$((i + 1))
done
rm "$out/hands.lot" "$out/texts.lot"; echo "$(grep -vc '^#' "$out/pieces.tsv") pages"
