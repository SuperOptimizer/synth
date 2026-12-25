#!/bin/sh
# build.sh [PROGRAM..]: out/PROGRAM from src/PROGRAM.c or .cu, with microc's mcc (MCCDIR) and, for the programs with a net, a built nwc (NWC). Linux or Windows (Git Bash)
set -e
: "${MCCDIR:?the folder of mcc (github.com/SuperOptimizer/microc)}"
case $(uname -s) in Linux) H=linux-x64 X= L=build ;; *) H=windows-x64 X=.exe L=out ;; esac
cd "$(dirname "$0")"; mkdir -p out
[ $# -gt 0 ] || set -- $(ls src | sed -n 's/\.cu*$//p' | sort -u)
for p; do
  s=src/$p.c; S=c23 G=-g; [ -e "$s" ] || { s=src/$p.cu; S=gnu23 G=; }; N=""   # cuda_runtime.h uses asm; no -g for .cu: with it mcc 7882bd4's own code for the GPU reads every kernel's parameters as zeros (MCUDA_SASS=driver does not)
  [ -z "${NWC:-}" ] || N="-I$NWC/include $NWC/$L/libnwc.a"
  # shellcheck disable=SC2086
  "$MCCDIR/mcc$X" -std=$S -Wall -Wextra -O2 -march=native -ffp-contract=off $G -D_GNU_SOURCE -Iinclude -isystem "$MCCDIR/$H/ext/include" -o "out/$p$X" "$s" $N \
    -L"$MCCDIR/cuda/lib64" -L"$MCCDIR/$H/ext/lib" -lcudart -lblosc -lzstd -llz4 -lz -lm -lpthread
done
