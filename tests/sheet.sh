#!/bin/sh
# sheet.sh: the net that draws flat sheets, on the CPU, with stand-in windows made by formula (no real CT, no network, no GPU). Needs MCCDIR, NWC (built), NWC_MCC, NWC_CACHE. About a minute, more the first time.
# It proves the machinery, not the look: that needs a trained net (docs/sheet.md).
set -e
cd "$(dirname "$0")/.."
: "${NWC:?a built nwc}" "${T:=out/tsheet}" "${PY:=python3}"
export NWC_BACKEND=cpu MCUDA_BACKEND=cpu NWC_TUNE=0 NWC_SEARCH=0 NWC_THREADS="${NWC_THREADS:-4}"
case $(uname -s) in Linux) H=linux-x64 X= L=build ;; *) H=windows-x64 X=.exe L=out ;; esac
ok() { n=$((${n:-0} + 1)); echo "ok $n: $1"; }
fail() { echo "FAIL: $1"; exit 1; }
[ -n "$NOBUILD" ] || sh build.sh sheet
mkdir -p "$T"; S=out/sheet$X; B=$T/sheetbank$X
"$MCCDIR/mcc$X" -std=c23 -Wall -Wextra -O2 -D_GNU_SOURCE -I"$NWC/include" -isystem "$MCCDIR/$H/ext/include" -o "$B" tests/sheetbank.c -L"$MCCDIR/$H/ext/lib" -lzstd -lm -lpthread
"$B" "$T/a" 4 1; "$B" "$T/b" 2 2; "$B" "$T/v" 2 3; echo "one scan9um" > "$T/v.sty"
printf 'a train 1 one scan9um\nb train 1 two scan8um\nv val 1 one scan9um\n' > "$T/list.txt"
rm -f "$T"/run/state.nwc "$T"/run/sheet.net

TR="$S train $T/list.txt --data $T --out $T/run --batch 2 --win 64 --width 8 --warm 2 --probe 0 --say 1 --save 3 --threads 4"
$TR --steps 3 > "$T/train.log"; grep -q "going on" "$T/train.log" && fail "a fresh run went on from something"
$TR --steps 6 >> "$T/train.log"; grep -q "going on from step 3" "$T/train.log" || fail "the second run did not go on where the first stopped"
grep -qi nan "$T/run/loss.tsv" && fail "the loss is not a number"
ok "it learns, stops, goes on, and the loss is a number"
$S styles "$T/run/sheet.net" > "$T/styles"; grep -q two "$T/styles" && grep -q scan8um "$T/styles" || fail "the net file has lost a style"; ok "the net's file knows its scrolls and scanners"

printf 'v@0\nv@1\n' > "$T/win"; $S cut "$T/win" "$T/cut.raw" --data "$T" 2> /dev/null
M="$S make $T/run/sheet.net"
echo 'v@0 self own 0 1 0 0 1' > "$T/j0"; $M "$T/j0" "$T/m0.raw" --data "$T" --steps 3 > /dev/null 2>&1
"$B" - "$T/m0.raw" 1 > "$T/m0"; head -c $((256 * 256 * 37 * 2)) "$T/cut.raw" > "$T/cut2.raw"; "$B" - "$T/cut2.raw" 2 > "$T/c0"; [ "$(cut -d' ' -f3 "$T/m0")" = "$(head -1 "$T/c0" | cut -d' ' -f3)" ] || fail "no noise, but another scan"; ok "without noise the scan comes back as it is"
printf 'v@0 v@1 own .5 2:.5 0 0 1\nv@0 v@1 two inf 2 4 0 1\nv@0 blank own 1 1 0 1 1\nv@0 none any:scan9um 1 1 0 0 1\n- v@1 one inf 1 0 0 1\n' > "$T/j1"
$M "$T/j1" "$T/m1.raw" --data "$T" --steps 4 --high 256 --wide 256 > "$T/make.log" 2>&1 || { cat "$T/make.log"; fail "make"; }
"$B" - "$T/m1.raw" 5 > "$T/m1"; cat "$T/m1"; ok "ink of another window, no ink, another look, found noise, and a sheet from nothing are drawn"
$M "$T/j1" "$T/m2.raw" --data "$T" --steps 4 --high 256 --wide 256 > /dev/null 2>&1; cmp "$T/m1.raw" "$T/m2.raw" || fail "the same job, other bytes"; ok "the same job gives the same bytes"
if $S make "$T/run/sheet.net" "$T/win" "$T/x.raw" --data "$T" > /dev/null 2>&1 && [ -s "$T/x.raw" ]; then fail "a list that is no list of jobs was taken"; fi; ok "a list that is no list of jobs makes nothing"
echo 'v@0 v@1+b@0 own 8 2:1 0 0 1' > "$T/j3"; $M "$T/j3" "$T/k.raw" --data "$T" --steps 4 --keep 6 > /dev/null 2>&1 || fail "keep"; echo 'v@0 v@1 own 8 2:1 0 0 1' > "$T/j4"; $M "$T/j4" "$T/k2.raw" --data "$T" --steps 4 --keep 6 > /dev/null 2>&1
"$PY" tests/page_check.py keep "$T/k.raw" "$T/k2.raw" "$T/cut.raw" || fail "what was to stay has not stayed"; ok "with --keep only strokes and decoys are drawn anew, the rest is the scan to the last grain"
echo 'v@0 v@1 own 8 2:1 0 0 1' > "$T/j5"; echo 'v@0 v@1 own 8 2:0 0 0 1' > "$T/j6"; echo 'v@0 v@1 own 8 2:0:2 0 0 1' > "$T/j7"; echo 'v@0 v@1 own 8 2:1:.5 0 0 1' > "$T/j8"; for i in 5 6 7 8; do $M "$T/j$i" "$T/d$i.raw" --data "$T" --steps 4 > /dev/null 2>&1 || fail "dials $i"; done
"$PY" tests/page_check.py near "$T/d6.raw" "$T/d7.raw" "$T/d8.raw" || fail "three dials"; ok "three dials that say the same everywhere draw what two do, others do not"
"$PY" tests/page_check.py strip "$T/strip"
for t in "128 32 a" "384 32 b" "128 32 c"; do set -- $t; $S page "$T/run/sheet.net" "$T/strip" "$T/pg$3" --style one --guide 2 --steps 6 --tile $1 --over $2 --top 1 --left .5 --high 3.6 --wide 3.6 > /dev/null 2>&1 || fail "page"; done
cmp "$T/pga.made.raw" "$T/pgc.made.raw" || fail "the same page, other bytes"; "$PY" tests/page_check.py same "$T/pga.made" "$T/pgb.made" "$T/strip" || fail "a page drawn in tiles is not the page drawn in one"; ok "a page drawn in tiles is the page drawn in one, without seams, and its ink is the strip's"
