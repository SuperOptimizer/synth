"""fibreway.py traced DIR [RUNG..]      can the way a layer's fibres run be read at the ladder's voxel (8.6 to 9.4 um)? DIR: its boxes (tools/ladder.py prep, and dirs.npz, which `score` leaves there). At the traced fibres: the share of
                                     places where the grey changes less along the trace than across it, 8 voxels under the trace to 8 over it along the sheets' normal. Chance: .5; on the layer that lies crosswise it falls below
fibreway.py same LABEL BOX..         with no label, the same measure for real and drawn boxes; those finer than 4 um are averaged 4 x 4 x 4. On bright ridges across the sheets, from random papyrus:
    same     how the fibres' way goes with that 16 voxels (150 um) further along the same sheet: 0 chance, 1 always
    next     with that of the next ridge, 4 to 13 voxels off: -1 if ridges were layers and always read rightly. In practice near 0: a layer often shows as two ridges
    strong   how strong it is, 0 .. 1, the middle
The way is that in which the grey changes least within the sheet, over a patch of 9 x 9 voxels, as a vector of twice its angle: it does not matter how the fibres lie to the scroll's axes.
Going across the pile the layers run round, along, round, along: this is the one cue for the turns that is left where the line inside a sheet looks like the line between two sheets. docs/ladder.md has what was found."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measure as M
from multiprocessing import Pool
from scipy import ndimage as nd
PATCH = (-4, -2, 0, 2, 4)
class Slopes:   # the products of the grey's slopes, smoothed a little; along(p, a): the slope's square along a
    def __init__(s, v):
        G = np.gradient(nd.gaussian_filter(v, .8)); s.J = {(i, j): nd.gaussian_filter(G[i] * G[j], .8) for i in range(3) for j in range(i, 3)}
    def along(s, p, a): return sum((1 if i == j else 2) * M.samp(x, p) * a[..., i] * a[..., j] for (i, j), x in s.J.items())
def traced(d, r):
    import ladder as L
    rng = np.random.default_rng(2); n = tuple(int(r[c]) for c in ("nz", "ny", "nx")); org = np.array([int(r[c]) for c in "zyx"]); v = np.fromfile(d + "/ct.u8", np.uint8).reshape(n).astype("f4"); F = np.load(d + "/fib.npz"); P = (F["pts"] - org).astype("f8"); fid = np.repeat(np.arange(len(F["off"]) - 1), np.diff(F["off"])); fam = F["fam"][fid] == "H"
    T = np.zeros_like(P); s = (fid[2:] == fid[1:-1]) & (fid[1:-1] == fid[:-2]); T[1:-1][s] = (P[2:] - P[:-2])[s]; ln = np.linalg.norm(T, axis=1); i = np.flatnonzero(((P > 30) & (P < np.array(n) - 31)).all(1) & (ln > 0)); i = np.concatenate([rng.permutation(i[fam[i] == k])[:12000] for k in (True, False)])
    p, H, u = P[i], fam[i], T[i] / ln[i][:, None]; N = L.ctdirs(d, n)(p); u -= (u * N).sum(1)[:, None] * N; u /= np.linalg.norm(u, axis=1)[:, None]; w = np.cross(N, u); J = Slopes(v); R = []
    for t in range(-8, 9):
        A = B = 0
        for y in PATCH:
            for x in PATCH: q = p + t * N + y * u + x * w; A = A + J.along(q, u); B = B + J.along(q, w)
        R.append(A < B)
    R = np.array(R); print(f"{r['name']}: right at the trace {R[8].mean():.2f} (H {R[8][H].mean():.2f}, V {R[8][~H].mean():.2f}); by voxels along the normal, -8 .. 8: " + " ".join(f"{x:.2f}" for x in R.mean(1)), flush=True)
def one(d):
    v, um = M.boxof(d); v = np.asarray(v).astype("f4"); v = M.down(v, 4) if um < 4 else v; rng = np.random.default_rng(3); n = np.array(v.shape); g = v[v > 0]
    if len(g) < 1e5: return None
    T = M.otsu(np.bincount(np.clip(g, 0, 255).astype(np.uint8), minlength=256)); q = rng.uniform(30, n - 31, (30000, 3)); q = q[M.samp(nd.gaussian_filter(v, .8), q) > T][:6000]; N, w = M.Dirs(v)(q); q, N = q[w > .5], N[w > .5]
    if len(q) < 300: return None
    J = Slopes(v); a, h = map(np.asarray, M.tang(N)); face = lambda p, i: np.mean([M.samp(v, p + (y * a[i] + x * h[i])[:, None]) for y in (-3, 0, 3) for x in (-3, 0, 3)], 0)
    t = np.arange(-20, 20.1, .5); L = nd.gaussian_filter1d(face(q[:, None] + t[None, :, None] * N[:, None], slice(None)), 1.2, axis=1); mx = (L[:, 1:-1] > L[:, :-2]) & (L[:, 1:-1] >= L[:, 2:]) & (L[:, 1:-1] > T); t1 = t[1:-1]; near = mx & (np.abs(t1) <= 4); i = np.flatnonzero(near.any(1)); f = np.where(near, np.abs(t1), 99).argmin(1)[i]; p = q[i] + t1[f][:, None] * N[i]
    def way(p):
        A = B = C = 0
        for y in PATCH:
            for x in PATCH: z = p + y * a[i] + x * h[i]; A = A + J.along(z, a[i]); B = B + J.along(z, h[i]); C = C + J.along(z, (a[i] + h[i]) / 2 ** .5)
        return np.stack([A - B, 2 * C - A - B], 1) / (A + B + 1e-9)[:, None]
    def go(x, y): x, y = x - x.mean(0), y - y.mean(0); return (x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum())
    th = rng.uniform(0, 2 * np.pi, len(i)); s = p + 16 * (np.cos(th)[:, None] * a[i] + np.sin(th)[:, None] * h[i]); u = np.arange(-3, 3.1, .5); l = face(s[:, None] + u[None, :, None] * N[i][:, None], i); s += u[l.argmax(1)][:, None] * N[i]; ok = l.max(1) > T
    off = t1[None] - t1[f][:, None]; m = mx[i] & (off >= 4) & (off <= 13); has = m.any(1); o = way(p); return go(o[ok], way(s)[ok]), go(o[has], way(q[i] + t1[m.argmax(1)][:, None] * N[i])[has]), np.median(np.linalg.norm(o, axis=1)), len(i)
def main():
    a = sys.argv[1:]
    if len(a) > 1 and a[0] == "traced":
        import ladder as L
        for r in L.rows():
            if r["name"] in a[2:] or len(a) == 2: traced(f"{a[1]}/{r['name']}", r)
    elif len(a) > 2 and a[0] == "same":
        with Pool(int(os.environ.get("NP", 8))) as p: X = np.array([x for x in p.imap(one, a[2:]) if x])
        if not len(X): sys.exit("no box with papyrus enough")
        q = np.percentile(X, [10, 50, 90], 0); print(f"{a[1]:18s} {len(X):3d} boxes: " + "  ".join(f"{k} {q[1][j]:+.2f} ({q[0][j]:+.2f} .. {q[2][j]:+.2f})" for j, k in enumerate(("same", "next", "strong"))) + f"  {X[:, 3].sum():.0f} places")
    else: sys.exit(__doc__)
if __name__ == "__main__": main()
