"""bigtiles.py BOX TILES HALF: tiles of a net with 4-voxel cells against a cubebox.py box's truth: the share of next sheets right along the axes, 6 cells apart, and how the turns grow; pairs across the line where ph steps are left out; the tables count in half cells"""
import sys, os, numpy as np
b, t = sys.argv[1:3]; L = dict((l.split()[0], l.split()[1:]) for l in open(f"{b}/box.txt")); C = int(L["cell"][0]); n = [int(v) // C for v in L["n"]]
ph = np.fromfile(f"{b}/ph.f32", "f4").reshape(n); T = np.fromfile(f"{b}/T.f32", "f4").reshape(n); ph = np.where(abs(ph) < 1e9, ph, np.nan); m = np.fromfile(f"{b}/m.u8", "u1").reshape(n) & 1 > 0
R = [l.split("\t") for l in open([f"{t}/{f}" for f in os.listdir(t) if f.startswith("tiles-z")][0]) if l[0] != "#"]; ok = al = 0; g = []; cells = 0
for r in R:
    z, y, x = [int(v) // 2 for v in r[4:7]]; d = open(f"{t}/t{int(r[0]):07d}.bin", "rb").read(); q = round((len(d) // 4) ** (1 / 3)); assert len(d) == 4 * q ** 3; p = np.frombuffer(d[:2 * q ** 3], "i2").reshape((q,) * 3) / 2048.
    s = np.s_[z:z + q, y:y + q, x:x + q]; u = ph[s]; A = (T - ph)[s]; w = m[s] & np.isfinite(u); cells += q ** 3; assert u.shape == p.shape, "a tile beyond the box"; D = []
    for a in range(3):
        i = [slice(None)] * 3; j = list(i); i[a] = slice(6, None); j[a] = slice(None, -6); i, j = tuple(i), tuple(j); k = w[i] & w[j] & (abs(A[i] - A[j]) < .5); D.append(np.stack([(p[i] - p[j])[k], (u[i] - u[j])[k]]))
    D = np.concatenate(D, 1); h = np.sign((D[0] * D[1]).sum()); k = abs(D[1]) > .75; al += k.sum(); ok += (abs(h * D[0] - D[1])[k] < .5).sum(); g.append((h * D[0] * D[1]).sum() / (D[1] ** 2).sum())
print(f"{len(R)} tiles of {q}^3 cells: next sheets right {ok / al:.4f} of {al}, turns grow by {np.mean(g):.3f} of the truth's"); sys.exit(not (ok / al > float(sys.argv[3]) and al > 500))
