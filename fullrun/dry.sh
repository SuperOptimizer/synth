#!/bin/bash
# dry.sh ROLLS DIR     the full run small, to try it: DIR is its folder, ROLLS holds at least three rolls (HELD of them only judged by). Some 5 minutes of a laptop's card; hold the card's lock around it. Whatever gate P says, arm w goes on, and gate R is answered with yes
# Built before: sh build.sh boxes render bignet boxpack
[ $# = 2 ] || { sed -n 2,3p "$0"; exit 2; }; set -e; S=$(cd "$(dirname "$0")/.." && pwd); mkdir -p "$2"; own() { cygpath -m "$1" 2> /dev/null || echo "$1"; }; D=$(cd "$2" && own "$(pwd)"); R=$(cd "$1" && own "$(pwd)")
[ -e "$D/synth" ] || { mkdir "$D/synth" "$D/synth/out"; cp -r "$S/tools" "$S/styles" "$S/data" "$S/fullrun" "$S/src" "$D/synth/"; for t in boxes render bignet boxpack; do cp "$S"/out/$t$([ ! -e "$S/out/$t.exe" ] || echo .exe) "$D/synth/out/"; done; git -C "$S" log -1 --format=%h > "$D/synth/REV" 2> /dev/null; }
: > "$D/go"; : > "$D/R.yes"; cd "$D"
export B=$D ROLLS=$R BOXES=${BOXES:-9} GB=${GB:-5} GN=${GN:-3} FB=2 BOX=320 GBOX=256 STREAMS=2 S1=128 S2=192 S3=256 B1=2 B2=1 N1=100 N2=150 N3=200 VE=50 NW=4 LA=4 LB=4 LC=4 MID=24 WINO="--mid 24" RAD=32,48 EM=128,192,256 HRS=1500 END_=60 REHEARSAL=w RW=2
[ -z "${NWC_CACHE:-}" ] || export NWC_CACHE_=$NWC_CACHE
bash synth/fullrun/run.sh; [ -z "${LOGSHOW-1}" ] || tail -n 45 log 2> /dev/null | cut -c1-220
