#!/bin/sh
# measure.sh MAPS SCROLLS.tsv FREE|- [SCROLL..]: a line of measures for each scroll of the table (src/inkmap.c), to stdout. MAPS/SCROLL-KKK.png; SCROLLS.tsv: data/text/scrolls.tsv; FREE: the folder with the lists of closed ground.
# A scroll that is learnt from is not measured without its list.
set -e
case $(uname -s) in Linux) X= ;; *) X=.exe ;; esac; B=${OUTDIR:-$(dirname "$0")/../../out}; maps=$1 tab=$2 free=$3; shift 3; head=1
tr -d '\r' < "$tab" | grep -v '^#' | while read -r s use up rest; do
  case $use in learn|open|sample) ;; *) continue ;; esac
  [ $# -eq 0 ] || case " $* " in *" $s "*) ;; *) continue ;; esac
  f=; if [ "$use" = learn ]; then [ -e "$free/$s.npy" ] || { echo "$s: left out, no list of its closed ground" >&2; continue; }; f="--free $free/$s"; fi
  # shellcheck disable=SC2086
  "$B/inkmap$X" measure "$s" --head "$head" --up "$up" $f "$maps/$s"-[0-9][0-9][0-9].png; head=0
done
