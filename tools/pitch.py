"""pitch.py SCROLL.scr[@PAD]..    how far apart a scroll's turns lie, across the sheet, and how thick its papyrus is: um at 10/50/90 % of 12,000 places
PAD: crush --pad, or roll --pad for a scroll not crushed: then "touching" is where two sheets lie closer than their padded thickness and 12 um. Real scans: 132 to 165 in the middle where sheets touch, 157 over all places (docs/design.md).
The distance is the one to the plane of the next turn's nearest point, so a turn that lies askew counts as near as it is. Needs numpy and scipy."""
import sys, numpy as np
from scipy.spatial import cKDTree
def pitch(f, pad=1., places=12000):
    b = np.fromfile(f, "u1"); nu, nv = (int(k) for k in np.frombuffer(b, "<i8", 2, 16)); n = nu * nv; X = np.frombuffer(b, "<f4", 3 * n, 256).reshape(nu, nv, 3).astype("f8"); T, t = np.frombuffer(b, "<f4", n, 256 + 16 * n), np.frombuffer(b, "<f4", n, 256 + 12 * n)
    N = np.cross(np.gradient(X, axis=0), np.gradient(X, axis=1)).reshape(-1, 3); N /= np.linalg.norm(N, axis=1)[:, None] + 1e-12; P = X.reshape(-1, 3); i = np.random.default_rng(1).choice(n, min(places, n), replace=False); i = i[np.isfinite(T[i])]
    d, k = cKDTree(P).query(P[i], 80, distance_upper_bound=.7, workers=4); k = np.minimum(k, n - 1); ok = np.isfinite(d) & (abs(T[k] - T[i][:, None] - 1) < .12); g = ok.any(1); q = k[np.arange(len(i)), np.where(ok, d, 9).argmin(1)]
    D = abs(((P[q] - P[i]) * N[q]).sum(1))[g] * 1000; w = .5 * (t[i] + t[q])[g] * 1000; return D, w, D < w * pad + 12, g.mean()
if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1][:1] == "-": sys.exit(__doc__)
    pc = lambda v: "/".join(f"{x:.0f}" for x in np.percentile(v, [10, 50, 90])) if len(v) > 30 else "-"
    for a in sys.argv[1:]: f, _, p = a.partition("@"); D, w, s, g = pitch(f, float(p or 1)); print(f"{f}: turns {pc(D)} apart; papyrus {pc(w)}; touching {s.mean():.2f} of the places, there {pc(D[s])}; elsewhere {pc(D[~s])}; {1 - g:.2f} have no next turn within .7 mm", flush=True)
