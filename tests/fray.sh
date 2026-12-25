#!/bin/sh
# tests/fray.sh: the papyrus itself (src/fray.h, render --fray 1), on the CPU: leaves and bends as functions; the drawn leaves of a spiral and of a folded sheet given to cross; the same seed the same bytes, a box cut from a larger one too. MCCDIR as for build.sh; PY: a python with numpy and PIL
set -e
cd "$(dirname "$0")/.."
: "${MCCDIR:?the folder of mcc}"
PY=${PY:-python3} O=${O:-out/frt}
case $(uname -s) in Linux) H=linux-x64 X= ;; *) H=windows-x64 X=.exe ;; esac
mkdir -p "$O"
[ -n "${NOBUILD:-}" ] || sh build.sh render cross
cc() { "$MCCDIR/mcc$X" -std=gnu23 -Wall -Wextra -O2 -march=native -ffp-contract=off -D_GNU_SOURCE -Iinclude -isystem "$MCCDIR/$H/ext/include" "$@"; }
cc -o "$O/fray_check$X" tests/fray_check.cu -L"$MCCDIR/cuda/lib64" -L"$MCCDIR/$H/ext/lib" -lcudart -lm
cc -o "$O/mkscr$X" tests/mkscr.c -lm
export MCUDA_BACKEND=cpu MCUDA_THREADS="${THREADS:-6}"
"$O/fray_check$X"
"$O/mkscr$X" spiral "$O/s.scr" thick=.09; "$O/mkscr$X" fold "$O/f.scr"
r() { "out/render$X" "$@" > "$O/log" || { cat "$O/log"; exit 1; }; }
r "$O/s.scr" "$O/x" --um 9.6 --org 2,.4,1.6 --n 48,64,64 --fray 1 --leaves "$O/sl.scr"; "$PY" tests/leaves_check.py "$O/sl.scr" "out/cross$X"
r "$O/f.scr" "$O/x" --um 9.6 --org 2,-1,-1 --n 32,96,96 --fray 1 --leaves "$O/fl.scr"; "$PY" tests/leaves_check.py "$O/fl.scr" "out/cross$X"
for k in a b; do r "$O/s.scr" "$O/$k" --um 9.6 --org 2.0352,.4224,1.6128 --n 16,64,64 --labels 1 --fray 1; done
r "$O/s.scr" "$O/c" --um 9.6 --org 2.0736,.6144,1.7664 --n 8,32,40 --labels 1 --fray 1 --tile 30
for f in ct.u8 T.f32 m.u8 see.u8 n.i8 w.f32; do cmp "$O/a/$f" "$O/b/$f"; done; echo "same bytes twice: ok"
"$PY" tests/render_check.py same "$O/a" "$O/c" 4 20 16
r "$O/s.scr" "$O/d" --um 9.6 --org 2.0352,.4224,1.6128 --n 16,64,64 --labels 1 --fray 1 --cell 4
"$PY" - "$O/a" "$O/d" <<'P'
import sys, numpy as np
a, d = sys.argv[1:]; assert open(a + "/ct.u8", "rb").read() == open(d + "/ct.u8", "rb").read(), "another CT with --cell 4"; assert "cell 4" in open(d + "/box.txt").read()
p, q = np.fromfile(a + "/ph.f32", "f4").reshape(8, 32, 32), np.fromfile(d + "/ph.f32", "f4").reshape(4, 16, 16); s = np.stack([p[i::2, j::2, k::2] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
e = abs(s.mean(0) - q)[(s.max(0) - s.min(0)) < .2]; assert len(e) > 200 and np.median(e) < .02, (len(e), np.median(e)); print(f"labels of 4 voxels against those of 2: {len(e)} cells, middle difference {np.median(e):.4f} turns: ok")
P
printf 'bundle 0\n' > "$O/plain.txt"; r "$O/s.scr" "$O/e" --um 9.6 --org 2.0352,.4224,1.6128 --n 16,64,64 --labels 1 --fray 1 --style "$O/plain.txt"
for f in T.f32 ph.f32 uv.f32 w.f32 n.i8 see.u8; do cmp "$O/a/$f" "$O/e/$f"; done
"$PY" - "$O/a" "$O/e" <<'P'
import sys, numpy as np
a, e = sys.argv[1:]; m, k = (np.fromfile(d + "/m.u8", "u1") for d in (a, e)); c = np.fromfile(a + "/ct.u8", "u1").reshape(8, 2, 32, 2, 32, 2).mean((1, 3, 5)).ravel(); hole, pap = (m & 129) == 129, (m & 129) == 1
assert ((k & 129) != 129).all() and (np.where(hole, m & 127, m) == k).all(), "ribbons change more of m.u8 than the mark for holes"; assert hole.sum() > 50 and c[hole].mean() < c[pap].mean() - 20, (hole.sum(), c[hole].mean(), c[pap].mean()); print(f"ribbons and pith: labels as without them, {hole.sum()} holes marked, grey {c[hole].mean():.0f} there, {c[pap].mean():.0f} on papyrus: ok")
P
echo "fray: ok"
