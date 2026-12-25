#!/bin/sh
# render.sh: the renderer against plain scrolls whose labels are known, on the CPU backend; GPU=1: the GPU as well, and its labels against the CPU's (GPULOCK: a file to hold with flock meanwhile). PY: a python with numpy and PIL
set -e
cd "$(dirname "$0")/.."
: "${MCCDIR:?the folder of mcc}"
PY=${PY:-python3} O=${O:-out/rt}
case $(uname -s) in Linux) H=linux-x64 X= ;; *) H=windows-x64 X=.exe ;; esac
mkdir -p "$O"
sh build.sh render
"$MCCDIR/mcc$X" -std=c23 -Wall -Wextra -O2 -march=native -ffp-contract=off -D_GNU_SOURCE -Iinclude -isystem "$MCCDIR/$H/ext/include" -o "$O/mkscr$X" tests/mkscr.c -lm
m="$O/mkscr$X" bad=0
r() { MCUDA_BACKEND=cpu MCUDA_THREADS=${THREADS:-6} "out/render$X" "$@" > "$O/log" || { cat "$O/log"; exit 1; }; }
t() { "$PY" tests/render_check.py "$@" || bad=1; }
"$m" spiral "$O/s.scr" && "$m" fold "$O/f.scr" && "$m" spiral "$O/m.scr" marks=1 thick=.2 && "$m" warp "$O/w.scr"

echo "a perfect spiral at 9.6 um, at 2.4 um and wound the other way"
r "$O/s.scr" "$O/s96" --um 9.6 --org 2,-1,-1.6 --n 16,256,560 --labels 1 --ct 0; t spiral "$O/s96"
r "$O/s.scr" "$O/s24" --um 2.4 --org 2,.4,1.6 --n 32,256,256 --labels 1 --ct 0; t spiral "$O/s24"
"$m" spiral "$O/l.scr" hand=-1
r "$O/l.scr" "$O/l96" --um 9.6 --org 2,-1,-1.6 --n 8,256,560 --labels 1 --ct 0; t spiral "$O/l96" -1

echo "folds, and marked places"
r "$O/f.scr" "$O/f96" --um 9.6 --org 2,-1,-1 --n 16,320,800 --labels 1 --ct 0; t fold "$O/f96"
r "$O/m.scr" "$O/m96" --um 9.6 --org 1.9,-2.6,-2.8 --n 72,560,560 --labels 1 --ct 0; t marks "$O/m96"
"$m" spiral "$O/h.scr" marks=1 thick=.05 pitch=.5 r0=3
r "$O/h.scr" "$O/h96" --um 9.6 --org 2,.8,1.6 --n 32,512,448 --labels 1 --ct 0; t lost "$O/h96"

echo "9.6 um against 2.4 um"
r "$O/s.scr" "$O/s96b" --um 9.6 --org 2.0352,.4224,1.6128 --n 8,64,64 --labels 1 --ct 0
r "$O/s.scr" "$O/s24b" --um 2.4 --org 2.0352,.4224,1.6128 --n 32,256,256 --labels 1 --ct 0; t coarse "$O/s24b" "$O/s96b" 100
r "$O/w.scr" "$O/w96b" --um 9.6 --org 2.0352,-2.6112,-3.0144 --n 8,128,128 --labels 1 --ct 0
r "$O/w.scr" "$O/w24b" --um 2.4 --org 2.0352,-2.6112,-3.0144 --n 32,512,512 --labels 1 --ct 0; t coarse "$O/w24b" "$O/w96b" 98

echo "a box cut from a larger one, whatever the pieces"
r "$O/w.scr" "$O/wa" --um 9.6 --org 2.0352,-2.6112,-3.0144 --n 8,96,96 --labels 1
r "$O/w.scr" "$O/wb" --um 9.6 --org 2.0544,-2.304,-2.6304 --n 4,40,48 --labels 1 --tile 30; t same "$O/wa" "$O/wb" 2 32 40
r "$O/w.scr" "$O/wc" --um 2.4 --org 2.0352,-2.6112,-3.0144 --n 4,64,64 --labels 1
r "$O/w.scr" "$O/wd" --um 2.4 --org 2.04,-2.5728,-2.9856 --n 2,24,40 --labels 1 --tile 22; t same "$O/wc" "$O/wd" 2 16 12
t look "$O/wa"

echo "the turn is not in the grey"
l=
for k in 1 2 3 4 5; do "$m" spiral "$O/q.scr" seed=$k > "$O/log"; r "$O/q.scr" "$O/q$k" --um 9.6 --org 2,-.4,1.2 --n 4,80,192 --labels 1; l="$l $O/q$k"; done
t turns $l

if [ "${GPU:-0}" = 1 ]; then
  echo "the GPU against the CPU"
  g() { if [ -n "${GPULOCK:-}" ]; then flock "$GPULOCK" "$@"; else "$@"; fi; }
  for k in s96:s f96:f m96:m w96b:w w24b:w wa:w wc:w; do
    b=${k%:*} f=$O/${k#*:}.scr
    eval "$(awk '/^um/ { print "um=" $2 } /^org/ { print "org=" $2 "," $3 "," $4 } /^n / { print "n=" $2 "," $3 "," $4 }' "$O/$b/box.txt")"
    MCUDA_BACKEND=gpu g "out/render$X" "$f" "$O/g$b" --um "$um" --org "$org" --n "$n" --labels 1 > "$O/log" || { cat "$O/log"; exit 1; }
    t same "$O/$b" "$O/g$b" 0 0 0 noct
  done
fi
[ $bad = 0 ] && echo "render: ok" || { echo "render: FAILED"; exit 1; }
