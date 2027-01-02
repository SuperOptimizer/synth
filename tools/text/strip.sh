#!/bin/sh
# strip.sh TEXT OUT --style NAME[:W],.. [--seed N] [--verse 1] [--net FILE --set DIR | --plain 1] [--hands TSV] [--letters DIR] [--wear 0..1 --grain 0..1 --loose S] [--steps 16] [--cols A,B] [--height, --gap, .. as src/script.c]
# A text as an ink strip, for the next stage (docs/interfaces.md): OUT.ink (u8 [H][W], 18.724 um a pixel, 1 + 254 p, worn, in the look of the style's ink maps), OUT.pen (the same strokes whole), OUT.letters (which letter stands where), OUT.txt.
# --style: hands of the table of measures (--hands), which are also hands of the set (--set) that the net takes its look from; several with weights: a blend. --look NAME: the net's look from another hand. --letters: a folder of scribes' letters, those the table names in its
# column `letters`; without, ours. --plain 1: no net, the worn strokes alone. --wear, --grain: src/strip.c. --loose S: the net holds to our strokes only while the noise is over S times the picture; .pen is then only near what .ink shows.
# What is not said comes from the table. OUTDIR: where the programs are (out). Run it anywhere; paths with spaces are not for it.
set -e
here=$(cd "$(dirname "$0")/../.." && (pwd -W 2>/dev/null || pwd)); case $(uname -s) in Linux) X= ;; *) X=.exe ;; esac; B=${OUTDIR:-$here/out}
text=$1 out=$2; shift 2; rest= draw=
style=plain seed=1 plain= hands=$here/data/text/hands.tsv letters=- wear= grain= loose= steps=16 cols= look= level=.86 th=4 net= set=
while [ $# -gt 1 ]; do
  case $1 in
    --style) style=$2 ;; --seed) seed=$2 rest="$rest --seed $2" ;; --plain) plain=1 ;; --hands) hands=$2 ;; --letters) letters=$2 ;; --wear) wear=$2 ;; --grain) grain=$2 ;; --loose) loose=$2 ;; --steps) steps=$2 ;;
    --cols) cols="--cols $2" ;; --look) look=$2 ;; --level) level=$2 ;; --threads) th=$2 ;; --net) net=$2 ;; --set) set=$2 ;; --ground|--guide) draw="$draw $1 $2" ;; *) rest="$rest $1 $2" ;;
  esac; shift 2
done
[ $# -eq 0 ] || { echo "strip.sh: a word without its value: $1" >&2; exit 1; }
[ -n "$plain" ] || [ -n "$net$set" ] || { echo "strip.sh: --net and --set, or --plain 1" >&2; exit 1; }
look=${look:-$style} d=$out.lay
drop() { rm -f "$d/letters.tsv" "$d/strip.txt" "$d/strokes.f32" "$out.scribe" "$out.ln" "$out.str" "$out.a" "$out.b" "$out.c"; [ ! -d "$d" ] || rmdir "$d"; }
trap drop EXIT
mkdir -p "$d"
# shellcheck disable=SC2046,SC2086
set -- $("$B/strip$X" hand "$hands" "$letters" "$style" "$out.scribe"); own=; [ "$1" = 0 ] || own="--letters $out.scribe"; wear=${wear:-$2} grain=${grain:-$3} loose=${loose:-$4}
# the letters, the strokes and the bare lines; script wants its own folder for data/text
(cd "$here"; "$B/script$X" lay "$text" "$d" --style "$style" --hands "$hands" $own $rest >&2)
# shellcheck disable=SC2046,SC2086
set -- $("$B/strip$X" plan "$d" $cols); h=$1 w=$2 ox=$3 x0=$4 mm=$5; H=$((2 * h)) W=$((2 * w))
"$B/script$X" draw "$d" "$out.pen" --um 18.724 --org "0,$((2 * ox))" --n "$H,$W" --threads "$th" >/dev/null; "$B/strip$X" pen "$out.pen"
"$B/script$X" draw "$d" "$out.ln" --um 37.448 --what lines --org "0,$ox" --n "$h,$w" --threads "$th" >/dev/null
rm -f "$out.ink"
# shellcheck disable=SC2086
"$B/strip$X" wear "$out.ln" "$h" "$w" "$out.str" --wear "$wear" --grain "$grain" --seed "$seed" --level "$level" ${plain:+--plain "$out.pen,$out.ink"}
if [ -z "$plain" ]; then   # the net draws 30 cm at a time; neighbours share 1024 pixels (four windows of a wider net) and are cut in the middle, where both are the same
  C=8192 V=1024 a=0; set -- $(head -c 200 "$net" | tr -d "\000" | sed -n "s/^window [0-9]* //p") 256; [ "$1" -le 256 ] || { V=$((4 * $1)) C=$((V + 8192)); }   # a net with a wide window: what the edge does reaches further
  while :; do
    b=$((a + C)) last=; [ $((a + C)) -lt $w ] || { b=$w; last=1; }
    l=$((a ? V / 2 : 0)) r=$((b - a - V / 2)); [ -z "$last" ] || r=$((b - a))
    "$B/strip$X" cut "$out.ln" "$h" "$w" "$a" "$b" "$out.a"; "$B/strip$X" cut "$out.str" "$h" "$w" "$a" "$b" "$out.b"
    # shellcheck disable=SC2086
    "$B/ink2d$X" draw "$out.a" "$h" "$((b - a))" "$out.c" --net "$net" --set "$set" --style "$look" --strength "$out.b" --seed "$seed" --steps "$steps" --org "0,$((ox + a))" --threads "$th" --loose "$loose" $draw >&2
    "$B/strip$X" place "$out.c" "$h" "$((b - a))" "$l" "$r" "$out.ink" "$H" "$W" "$((2 * (a + l)))"
    [ -z "$last" ] || break; a=$((a + C - V))
  done
fi
"$B/strip$X" letters "$d" "$x0" "$mm" "$out.letters"
cat > "$out.txt" <<END
made-up writing: no real scroll says this
um 18.724
n $H $W
hand $style
like $look
text $(basename "$text")
seed $seed
wear $wear
grain $grain
loose $loose
net $(basename "${net:--}")
END
echo "$out $H $W"
