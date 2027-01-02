#!/bin/sh
# blocks.sh [bench [GB]]: what src/blocks.h promises, on the CPU or wherever MCUDA_BACKEND points; `bench`: memory and time of a step of teaching at larger and larger windows, on a card. MCCDIR, NWC
set -e
cd "$(dirname "$0")/.."; : "${MCCDIR:?the folder of mcc}" "${NWC:?a built nwc}"
case $(uname -s) in Linux) H=linux-x64 X= L=build ;; *) H=windows-x64 X=.exe L=out ;; esac; mkdir -p out
"$MCCDIR/mcc$X" -std=c23 -Wall -Wextra -O2 -march=x86-64-v3 -ffp-contract=off -D_GNU_SOURCE -I"$NWC/include" -isystem "$MCCDIR/$H/ext/include" -o "out/blocks$X" tests/blocks.c "$NWC/$L/libnwc.a" -L"$MCCDIR/cuda/lib64" -L"$MCCDIR/$H/ext/lib" -lcudart -lzstd -llz4 -lz -lm -lpthread
if [ "${1:-test}" = test ]; then exec "out/blocks$X" test; fi
g=${2:-0}; printf 'net\twindow\tbatch\tbranches\tparameters\tstep\tmemory\tparameters\trecomputed\toffloaded\n'
for a in "0 0" "1 0" "0 1"; do for w in "256 256 16" "512 512 4" "1024 1024 1" "512 1536 1" "512 1536 2"; do out/blocks$X bench 2 $w $a "$g" 2>/dev/null || echo "2D $w $a: failed"; done; done
for a in "0 0" "1 0" "0 1"; do for w in "128 128 4" "256 256 1" "512 512 1"; do out/blocks$X bench 3 $w $a "$g" 2>/dev/null || echo "3D $w $a: failed"; done; done
