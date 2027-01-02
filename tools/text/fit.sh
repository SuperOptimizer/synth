#!/bin/sh
# fit.sh MEASURED.tsv OUT.tsv --net FILE --set DIR --text FILE --work DIR [--only A,B] [--look HAND] [--letters DIR --scribes TSV] [--first 14 --more 8 --share .4]
# The dials that write like a scroll, out of what measure.sh found in its ink maps (src/inkmap.c, aim): pages are drawn and measured with the same tool until eight measures agree. OUT: lines as in data/text/hands.tsv; `miss`, in %, says how near the best page is; not_measured: what stands for a measure the scroll does not give.
# --letters, --scribes: write with a scribe's letters; SCROLL<tab>NAME a line, NAME.txt in DIR.
set -e
here=$(cd "$(dirname "$0")/../.." && (pwd -W 2>/dev/null || pwd)); case $(uname -s) in Linux) X= ;; *) X=.exe ;; esac; B=${OUTDIR:-$here/out}
m=$1 out=$2; shift 2; net= set= text= work= only= look= letters=- scribes= dials=
while [ $# -gt 1 ]; do case $1 in --net) net=$2 ;; --set) set=$2 ;; --text) text=$2 ;; --work) work=$2 ;; --only) only=,$2, ;; --look) look=$2 ;; --letters) letters=$2 ;; --scribes) scribes=$2 ;; --first|--more|--share) dials="$dials $1 $2" ;; *) echo "fit.sh: $1?" >&2; exit 1 ;; esac; shift 2; done
H=$(printf 'name\theight\twidth\tgap\tline\tcol\tcgap\trows\tslant\tlean\tpen\tcontrast\tnib\tshape\twobble\tbob\ttilt\thand\tfeet\twear\tgrain\tletters\tmiss\tnot_measured'); mkdir -p "$work"; echo "$H" > "$out"
grep -v '^#' "$m" | cut -f1 | while read -r s; do
  [ -z "$only" ] || case $only in *",$s,"*) ;; *) continue ;; esac
  w=$work/$s sc=-; rm -f "$w.pages"; [ -z "$scribes" ] || sc=$(awk -v s="$s" '$1 == s {print $2}' "$scribes")
  while :; do
    # shellcheck disable=SC2086
    r=$("$B/inkmap$X" aim "$m" "$s" "$w.pages" --scribe "${sc:--}" $dials) || break
    case $r in done*) echo "${r#done }" >> "$out"; break ;; esac
    { echo "$H"; echo "$r"; } > "$w.tsv"
    sh "$here/tools/text/strip.sh" "$text" "$w" --style "$s" --hands "$w.tsv" --letters "$letters" --look "${look:-$s}" --net "$net" --set "$set" --rows 11 --cols 1,1 --col 60 --seed 11 --steps 10 > "$w.log" 2>&1 < /dev/null || { cat "$w.log" >&2; exit 1; }
    # shellcheck disable=SC2046
    "$B/strip$X" map "$w.ink" $(sed -n 's/^n //p' "$w.txt") "$w-000.png"; printf '%s\t%s\n' "$r" "$("$B/inkmap$X" measure "$s" "$w-000.png" 2>/dev/null)" >> "$w.pages"; rm -f "$w.ink" "$w.pen" "$w.letters" "$w.txt"
  done
done
