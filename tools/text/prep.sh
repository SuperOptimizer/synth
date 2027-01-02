#!/bin/sh
# prep.sh MAPS OUT SCROLLS.tsv FREE|- [SCROLL..]: ink maps of real strips (MAPS/SCROLL-KKK.png, 37.448 um a pixel, u8, 0 not read, else 1 + 254 p) as a set for src/ink2d.c: pieces with their bare lines and the windows worth learning from (src/inkmap.c, piece).
# SCROLLS.tsv: data/text/scrolls.tsv, its head says what the columns mean. FREE: the folder with the lists of closed ground; a scroll that is learnt from does not go in without its list.
set -e
case $(uname -s) in Linux) X= ;; *) X=.exe ;; esac; B=${OUTDIR:-$(dirname "$0")/../../out}; maps=$1 out=$2 tab=$3 free=$4; shift 4; mkdir -p "$out"
echo "# name hand ny nx use windows weight top left line_mm" > "$out/pieces.tsv"
tr -d '\r' < "$tab" | grep -v '^#' | while read -r s use up judge only least; do
  case $use in learn|open|sample) ;; *) continue ;; esac
  [ $# -eq 0 ] || case " $* " in *" $s "*) ;; *) continue ;; esac
  f=; for last in "$maps/$s"-[0-9][0-9][0-9].png; do :; done
  if [ "$use" = learn ]; then [ -e "$free/$s.npy" ] || { echo "$s: left out, no list of its closed ground" >&2; continue; }; f="--free $free/$s --last $last"; fi
  for m in "$maps/$s"-[0-9][0-9][0-9].png; do
    k=${m%.png}; k=${k##*-}; [ "$only" = - ] || case ",$only," in *",$k,"*) ;; *) continue ;; esac
    u=learn; [ "$use" != sample ] || u=judge; case ",$judge," in *",$k,"*) u=judge ;; esac
    # shellcheck disable=SC2086
    r=$("$B/inkmap$X" piece "$m" "$out" "$s-$k" "$s" $u --up "$up" --least "$least" --loose "$([ "$use" = open ] && echo 1 || echo 0)" $f); [ -n "$r" ] || continue
    echo "$r" >> "$out/pieces.tsv"; echo "$r" | { read -r n h y x rest; "$B/ink2d$X" thin "$out/$n.u8" "$y" "$x" "$out/$n.ln" > /dev/null; }
  done
done
grep -v '^#' "$out/pieces.tsv" | awk '{n[$2 " " $5]++; w[$2 " " $5] += $6} END {for (k in n) print k ":", n[k], "pieces,", w[k], "windows"}' | sort
