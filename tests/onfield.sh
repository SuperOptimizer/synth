#!/bin/sh
# onfield.sh: tools/onfield.py on fields known by formula: every point lies on a whole turn, nothing crosses, sheets come in the order of their turns, what folds back is said to be missing, and render gives the same turns back
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python3} O=${O:-out/tf} X=${X-}; [ -f out/render.exe ] && X=${X:-.exe}
mkdir -p "$O"
"$PY" - "$O" <<'P'
import sys, numpy as np
O = sys.argv[1]; z, y, x = np.meshgrid(*[np.arange(96) * 2 + .5] * 3, indexing="ij"); L = []
for n, T in (("flat", (.6 * x + .8 * y - 90) / 14 + .3), ("lying", -(.95 * z + .3 * y - 90) / 14 - .2), ("bent", (np.hypot(x + 150, y - 60 + 6 * np.sin(z / 25)) - 220) / 15), ("fold", (abs(x - 100) + .2 * y - 60) / 14)):
    np.rint(T * 2048).astype("<i2").tofile(f"{O}/{n}.bin"); L.append(f"{n} {O}/{n}.bin 9.6 {.3 if n == 'flat' else -.2 if n == 'lying' else 0} {-1 if n == 'lying' else 1}\n")
so = np.zeros((96, 96, 96), "u1"); so[:] = 128; so[48:] = 255; so.tofile(O + "/filled.u8"); T = (y - 90) / 32; np.rint(T * 2048).astype("<i2").tofile(O + "/wide.bin"); L.append(f"wide {O}/wide.bin 9.6 0 1 {O}/filled.u8\n")   # turns of .307 mm: half of it papyrus, then all
open(O + "/cubes.tsv", "w", newline="\n").writelines(L)
P
"$PY" -W ignore tools/onfield.py "$O/cubes.tsv" "$O/f.scr" "$O/at.tsv" --ph "$O/ph" > "$O/log"
"out/cross$X" "$O/f.scr" | grep "^crossings 0"
"$PY" -W ignore - "$O" <<'P'
import sys, numpy as np
sys.path.insert(0, "tools"); from onfield import *
O = sys.argv[1]; A = {l.split("\t")[0]: l.split("\t")[1:] for l in open(O + "/at.tsv").read().splitlines()[1:]}
for l in open(O + "/cubes.tsv"):
    n, p, um, mid, sg, *so = l.split(); lost = float(A[n][2])
    if n == "fold": assert lost > .9 and np.isnan(np.fromfile(f"{O}/ph/{n}/ph.f32", "<f4")).mean() > .9, lost; print(f"fold: a sheet that comes back through the whole cube is not cut, {100 * lost:.0f} % said to be missing: ok"); continue
    V = field(p, float(mid), int(sg), 1.); ks, X, t, bad, ph = sheets(V, 9.6, .1, .86, .111, np.fromfile(so[0], "u1").reshape(96, 96, 96) / 255. if so else None); at = nd.map_coordinates(V, (X / 2 - .25 + PAD).reshape(-1, 3).T, order=1, mode="nearest").reshape(bad.shape); ins = ((X > 2) & (X < 190)).all(-1); off = abs(at - ks[:, None, None])[~bad & ins].max(); two = ~bad[1:] & ~bad[:-1]; up = ((X[1:] - X[:-1]) ** 2).sum(-1)[two].min() ** .5
    if so: w = X[..., 0]; a, b = t[~bad & ins & (w < 80)], t[~bad & ins & (w > 112)]; assert abs(a - .154).max() < .006 and abs(b - .295).max() < .006, (a.max(), b.min()); print("wide: half its turn thick where half of it is papyrus, nearly the whole of it where all is: ok")
    assert off < .02, (n, off); assert up > 8, (n, up); assert lost < .01, (n, lost); assert abs(np.isnan(np.fromfile(f"{O}/ph/{n}/ph.f32", "<f4")).mean() - lost) < 1e-3
    print(f"{n}: points within {off:.3f} of a whole turn, next sheet {up:.1f} voxels on at least, {100 * lost:.0f} % missing: ok")
P
awk -v O="$O" 'NR == 2 || NR == 4 {split($2, a, ","); printf "%s/d-%s %.4f,%.4f,%.4f 64,96,96\n", O, $1, a[1] + .6144, a[2] + .4608, a[3] + .4608}' "$O/at.tsv" > "$O/d.l"; printf 'bend 0\nlift 0\ncrumble 0\n' > "$O/st.txt"
"out/render$X" "$O/f.scr" --list "$O/d.l" --um 9.6 --labels 1 --fray 0 --style "$O/st.txt" >> "$O/log" 2>&1 || { tail -3 "$O/log"; exit 1; }
"$PY" - "$O" <<'P'
import sys, numpy as np
O = sys.argv[1]
for n in ("flat", "bent"):
    a = np.fromfile(f"{O}/d-{n}/ph.f32", "<f4").reshape(32, 48, 48); m = np.fromfile(f"{O}/d-{n}/m.u8", "u1").reshape(32, 48, 48) & 1 > 0; p = np.fromfile(f"{O}/ph/{n}/ph.f32", "<f4").reshape(96, 96, 96)[32:64, 24:72, 24:72]; e = (a - p)[m]; e = e - np.round(np.median(e)); assert m.mean() > .5 and np.percentile(abs(e), 99) < .12, (n, m.mean(), np.percentile(abs(e), (50, 99))); print(f"{n}: render's turns and the field's within {np.percentile(abs(e), 99):.3f} at 99 of 100: ok")
P
