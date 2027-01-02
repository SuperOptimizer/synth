#!/bin/sh
# judgeset.sh MAPS SET OUT [hand|critic] [HANDS]: made maps (MAPS/HAND-KKK.png) among the real pieces of SET, for ink2d judge train|score. A made map gets the holes of a real piece, by lot.
# hand: every piece keeps its hand's name and the made ones (NAME-m) are all to judge: does a classifier of real hands take a page in the style of X for X? critic: pieces are `real` or `made`, the made ones with an even KKK to learn from. HANDS, A,B: only real pieces of these.
set -e
case $(uname -s) in Linux) X= ;; *) X=.exe ;; esac; B=${OUTDIR:-$(dirname "$0")/../../out}; maps=$1 set=$(cd "$2" && pwd) out=$3 how=${4:-hand} hands=${5:+,$5,}; rm -rf "$out"; mkdir -p "$out"
grep -v '^#' "$set/pieces.tsv" | awk -v how="$how" -v hands="$hands" 'hands == "" || index(hands, "," $2 ",") {print $1 "\t" (how == "hand" ? $2 : "real") "\t" $3 "\t" $4 "\t" $5}' > "$out/t"; n=$(wc -l < "$out/t")
while read -r p rest; do for e in u8 ln win; do ln -s "$set/$p.$e" "$out/$p.$e"; done; done < "$out/t"
i=0; for m in "$maps"/*-[0-9][0-9][0-9].png; do
  nm=${m##*/}; nm=${nm%.png} k=${m%.png}; k=${k##*-}; i=$((i + 1)); set -- $(sed -n "$((1 + i * 7919 % n))p" "$out/t")
  if [ "$how" = hand ]; then h=${nm%-*} u=judge; else h=made u=judge; case $k in *[02468]) u=learn ;; esac; fi
  "$B/inkmap$X" made "$m" "$set/$1.u8" "$3" "$4" "$out" "$nm-m" "$h" $u >> "$out/made"
done
{ echo "# name hand ny nx use"; cat "$out/t" "$out/made"; } > "$out/pieces.tsv"; echo "$n real, $(wc -l < "$out/made") made"; rm "$out/t" "$out/made"
