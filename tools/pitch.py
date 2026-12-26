"""pitch.py SCROLL.scr[@PAD]..    how far apart a scroll's turns lie, across the sheet, and how thick its papyrus is: um at 10/50/90 % of 12,000 places
PAD: crush --pad, or roll --pad for a scroll not crushed: then "touching" is where two sheets lie closer than their padded thickness and 12 um. Real scans: 132 to 165 in the middle where sheets touch, 157 over all places (docs/design.md).
The distance is the one to the plane of the next turn's nearest point, so a turn that lies askew counts as near as it is.
Second line, how evenly: from each place outwards over up to 12 turns. "one over the one before": a distance over the last, 10/50/90 %; "halves": the turns' mean distance over .92 mm against that over the next .92 mm, the larger
over the smaller, 50/90 %; "packs": how alike distances 1, 2, 4 turns apart are (correlation of their logarithms). Real scans, by a net's turns: .55/.94/1.54 and 1.21/1.74, both upper bounds. Needs numpy and scipy."""
import sys, numpy as np
from scipy.spatial import cKDTree
def load(f):
    b = np.fromfile(f, "u1"); nu, nv = (int(k) for k in np.frombuffer(b, "<i8", 2, 16)); n = nu * nv; X = np.frombuffer(b, "<f4", 3 * n, 256).reshape(nu, nv, 3).astype("f8"); T, t = np.frombuffer(b, "<f4", n, 256 + 16 * n), np.frombuffer(b, "<f4", n, 256 + 12 * n)
    N = np.cross(np.gradient(X, axis=0), np.gradient(X, axis=1)).reshape(-1, 3); N /= np.linalg.norm(N, axis=1)[:, None] + 1e-12; P = X.reshape(-1, 3); return P, N, T, t, cKDTree(P)
def out(S, i):   # from the points i to the next turn: distance in mm (nan: none), the point there
    P, N, T, _, K = S; n = len(P); d, k = K.query(P[i], 80, distance_upper_bound=.7, workers=4); k = np.minimum(k, n - 1); ok = np.isfinite(d) & (abs(T[k] - T[i][:, None] - 1) < .12); g = ok.any(1); q = k[np.arange(len(i)), np.where(ok, d, 9).argmin(1)]
    return np.where(g, abs(((P[q] - P[i]) * N[q]).sum(1)), np.nan), q
def pitch(f, pad=1., places=12000, turns=12):
    S = load(f); P, N, T, t, _ = S; i = np.random.default_rng(1).choice(len(P), min(places, len(P)), replace=False); i = i[np.isfinite(T[i])]; D0, q = out(S, i); g = np.isfinite(D0); w = .5 * (t[i] + t[q])[g] * 1000; D = D0[g] * 1000
    C = np.full((min(len(i), 6000), turns), np.nan); at = i[:len(C)]; live = np.ones(len(C), bool)
    for k in range(turns): d, nx = out(S, at[live]); C[np.flatnonzero(live), k] = d; j = np.flatnonzero(live); at[j] = nx; live[j[~np.isfinite(d)]] = False
    r = (C[:, 1:] / np.maximum(C[:, :-1], 1e-3)).ravel(); r = r[np.isfinite(r)]; Z = np.cumsum(C, 1); H = []
    for c, z in zip(C, Z):
        a, b = c[z <= .92], c[(z > .92) & (z <= 1.84)]
        if np.isfinite(z).any() and np.nanmax(z) > 1.7 and len(a) > 1 and len(b) > 1: H.append(max(a.mean() / b.mean(), b.mean() / a.mean()))
    L = np.log(np.maximum(C, 1e-3)); co = [np.corrcoef(*(lambda a, b: (a[np.isfinite(a + b)], b[np.isfinite(a + b)]))(L[:, k:].ravel(), L[:, :-k].ravel()))[0, 1] for k in (1, 2, 4)]
    return D, w, D < w * pad + 12, g.mean(), r, np.array(H), co
if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1][:1] == "-": sys.exit(__doc__)
    pc = lambda v, q=(10, 50, 90), s="{:.0f}": "/".join(s.format(x) for x in np.percentile(v, q)) if len(v) > 30 else "-"
    for a in sys.argv[1:]:
        f, _, p = a.partition("@"); D, w, s, g, r, H, co = pitch(f, float(p or 1)); print(f"{f}: turns {pc(D)} apart; papyrus {pc(w)}; touching {s.mean():.2f} of the places, there {pc(D[s])}; elsewhere {pc(D[~s])}; {1 - g:.2f} have no next turn within .7 mm")
        print(f"    one over the one before {pc(r, s='{:.2f}')}; halves {pc(H, (50, 90), '{:.2f}')}; packs {'/'.join(f'{x:.2f}' for x in co)}", flush=True)
