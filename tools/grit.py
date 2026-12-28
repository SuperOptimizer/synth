"""grit.py NAME=LIST ..     the bright grains in papyrus, on drawn boxes and boxes of real scans alike: how many, how large, how bright, how round. LIST: a file of box folders

A grain is a place at least BRIGHT (1.6) times as bright as papyrus (air 0, papyrus 1) and brighter than all within 30 um; it reaches as far as it stays over half way from papyrus to its own top, in one piece. In a box's papyrus (what lies over half way from air, closed over 60 um), a cubic mm of it:
  number   all of them; large: 45 um and more across (of a ball of the same volume)
  across   their middle size, and that of the largest tenth, um
  top      how bright, middle and largest tenth
  long     longest over shortest way through it (from its second moments): 1 a ball
  ragged   1 less the share of the ellipsoid of the same moments that it fills; rough: spread of its outline's distance from the middle, over that distance, both with the ellipsoid taken out
  share    of the papyrus that lies in grains, 1/1000
Means over a scan, then over scrolls or looks; +-: their scatter over the root of their number. Lists that share scrolls are compared scroll by scroll. A voxel of 8 to 10 um cannot tell the shape of grains under some 40 um: long and rough are of the large ones only."""
import sys, os, numpy as np
from multiprocessing import Pool
from scipy import ndimage as nd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import stripes as S
BRIGHT, LARGE = float(os.environ.get("BRIGHT", 1.6)), 45.
def one(a):
    d, air, pap = a; t, um, v = S.load(d); v = v.astype("f4"); x = (v - air) / (pap - air); x[v == 0] = 0; r = max(1, int(round(30 / um)))
    body = nd.binary_closing(np.pad(x > .5, r), iterations=r)[r:-r, r:-r, r:-r]; mm3 = body.sum() * (um / 1e3) ** 3
    if mm3 < .3: return S.key(d, t), None
    top = (nd.maximum_filter(x, 2 * r + 1) == x) & (x >= BRIGHT) & body; P = np.argwhere(top); P = P[np.argsort(-x[tuple(P.T)])]; W = int(round(110 / um)); taken = np.zeros(x.shape, bool); R = []; lost = 0
    for p in P:
        if taken[tuple(p)]: continue
        q = tuple(slice(max(c - W, 0), c + W + 1) for c in p); o = np.array([s.start for s in q]); w = x[q]; h = .5 * (1 + x[tuple(p)]); l, _ = nd.label(w > h); m = l == l[tuple(p - o)]; taken[q] |= m
        if any((m.any(tuple(j for j in range(3) if j != i))[[0, -1]]).any() for i in range(3)): lost += 1; continue   # runs out of the window or the box: a fibre or a sheet's bright face, no grain
        n = m.sum(); D = um * (6 * n / np.pi) ** (1 / 3); c = np.argwhere(m).astype("f8"); mid = c.mean(0); C = np.cov(c.T) + np.eye(3) / 12 if n > 1 else np.eye(3) / 12; e, E = np.linalg.eigh(C); ax = np.sqrt(5 * e)
        fill = n / (4 / 3 * np.pi * ax.prod()); rim = c[~nd.binary_erosion(np.pad(m, 1))[1:-1, 1:-1, 1:-1][m]] - mid; u = np.sqrt((((rim @ E) / ax) ** 2).sum(1)); R.append((D, x[tuple(p)], ax[2] / ax[0], 1 - fill, u.std() / u.mean() if len(u) > 3 else np.nan, n))
    return S.key(d, t), (mm3, lost, np.array(R).reshape(-1, 6), body.sum())
NAMES = ("number", "large", "across", "tenth", "top", "tenth", "long", "ragged", "rough", "share", "no grain")
def figures(L):
    mm3 = sum(a[0] for a in L); R = np.concatenate([a[2] for a in L]); b = R[R[:, 0] >= LARGE] if len(R) else R; f = lambda a, k, *q: np.percentile(a[:, k], q[0]) if len(a) > 4 else np.nan
    return (len(R) / mm3, len(b) / mm3, f(R, 0, 50), f(R, 0, 90), f(R, 1, 50), f(R, 1, 90), f(b, 2, 50), f(b, 3, 50), np.nanmedian(b[:, 4]) if len(b) > 4 else np.nan, 1e3 * R[:, 5].sum() / sum(a[3] for a in L), sum(a[1] for a in L) / mm3)
def table(L, P):
    E = P.map(S.ends, L); air, top = {}, {}
    for k, a, p in E: air[k], top[k] = min(a, air.get(k, 255.)), max(p, top.get(k, 0.))
    Q = [(d, air[k], p) for d, (k, a, p) in zip(L, E) if p - air[k] >= .6 * (top[k] - air[k])]; D = {}
    for k, r in P.map(one, Q, chunksize=1):
        if r: D.setdefault(k[0], []).append(r)
    return {k: (np.array(figures(r)), len(r)) for k, r in D.items()}
def main():
    A = {}
    with Pool(int(os.environ.get("NP", 3))) as P:
        for a in sys.argv[1:]: n, f = a.split("=", 1); A[n] = table(S.read(f), P)
    print("%-28s %5s " % ("", "boxes") + " ".join(f"{x:>9s}" for x in NAMES)); M = {}; first = next(iter(A))
    for n, T in A.items():
        if os.environ.get("EACH"):
            for s, (m, c) in sorted(T.items()): print("  %-26s %5d " % (s[:26], c) + " ".join("%9.3f" % x for x in m))
        X = np.array([m for m, _ in T.values()]); print("%-28s %5d " % (f"{n}: {len(X)} scrolls/looks", sum(c for _, c in T.values())) + " ".join("%9.3f" % x for x in np.nanmean(X, 0))); print("%-28s %5s " % ("  +-", "") + " ".join("%9.3f" % x for x in np.nanstd(X, 0, ddof=1) / np.sqrt(np.isfinite(X).sum(0))))
        c = [s for s in T if s in A[first]]
        if n != first and len(c) > 2: Y = np.array([T[s][0] - A[first][s][0] for s in c]); e = np.nanstd(Y, 0, ddof=1) / np.sqrt(np.isfinite(Y).sum(0)); print("%-28s %5s " % (f"  scroll by scroll, {len(c)}", "") + " ".join("%+9.3f" % x for x in np.nanmean(Y, 0))); print("%-28s %5s " % ("  in errors", "") + " ".join("%+9.1f" % x for x in np.nanmean(Y, 0) / e))
if __name__ == "__main__": main()
