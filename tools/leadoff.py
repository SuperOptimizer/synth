"""leadoff.py [--procs 4] [--n 400] [--turns DIR] NAME=GLOB ..     how far a sheet's layers lead off the sheet, by one rule in real and drawn boxes: ways of 120 voxels laid along the sheet by its turn, from places at random in the papyrus, either way within the sheet; beside each the way the picture's own grain runs
Turns: BOX/turn.i8 (tools/turnjoin.py; or DIR/BOX's, for another picture of the same place), else the labels ph.f32 and see.u8. Grain: the normal of the grey's structure tensor smoothed by 10 voxels. Lead: the grain's rise over the sheet, summed along the way, in turns.
Solid: 95 % and more papyrus within .43 mm (by the greys' own two levels, over all boxes of a scan and group). Printed: share of ways whose grain leads off by over half a turn, all, solid, loose, +- one error by boxes; the slope over the whole way, um a mm, middle and 90th percentile, solid."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import boxes
import os, sys, glob, re
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, critic as C
from measure import Dirs
from scipy.ndimage import gaussian_filter, map_coordinates, uniform_filter
ST, NS = 6., 20
def scan(d): return re.sub(r"(_s\d+)?_r?\d+$", "", os.path.basename(os.path.normpath(d)))
def turns(d, T, n):
    f = [x + "/turn.i8" for x in ((T + "/" + os.path.basename(os.path.normpath(d)),) if T else ()) + (d,) if os.path.exists(x + "/turn.i8")]; h = tuple(x // 2 for x in n)
    if f: q = np.fromfile(f[0], "i1").reshape((3,) + h).astype("f4") / 127; return q[0] + 1j * q[1], q[2]
    p = np.fromfile(d + "/ph.f32", "<f4").reshape(h); return np.exp(2j * np.pi * np.nan_to_num(p)).astype("c8"), np.fromfile(d + "/see.u8", "u1").reshape(h) / np.float32(255) * np.isfinite(p)
def box(d): t = boxes.head(d); n = tuple(int(x) for x in t["n"][:3]); return np.fromfile(d + "/ct.u8", "u1").reshape(n).astype("f4"), n, float(t["um"][0])
def hist(d): v = box(d)[0]; return np.bincount(np.rint(gaussian_filter(v, 1.5)[v > 0]).astype(int), minlength=256)
def one(a):
    d, T, m, lev, e = a; v, n, um = box(d); u, sure = turns(d, T, n); w = np.min(n); g = []
    for x in range(3): y = np.gradient(u, axis=x); g.append(gaussian_filter(((y * u.conj()).imag / (2 * np.pi) / 2).astype("f4"), 1.))   # turns a voxel of the box
    pap = gaussian_filter(v, 1.5) > sum(lev) / 2; so = uniform_filter(pap.astype("f4"), 2 * int(216 / um) + 1); D = Dirs(v); s = np.sqrt(100 - 2.5 ** 2) / 2; J = {k: gaussian_filter(x, s) for k, x in D.J.items()}; at = lambda f, x, o=1: map_coordinates(f, (x / 2 - .25).T, order=o, mode="nearest")
    def grad(x): q = np.stack([at(f, x) for f in g], 1); k = np.linalg.norm(q, axis=1); return q / np.maximum(k, 1e-6)[:, None], k
    def grain(x):
        M = np.zeros((len(x), 3, 3), "f4")
        for (i, j), f in J.items(): M[:, i, j] = M[:, j, i] = at(f, x)
        return np.linalg.eigh(M)[1][:, :, 2]
    r = np.random.default_rng(e); x = r.uniform(24, w - 25, (12 * m, 3)) * np.array(n) / w; k = pap[tuple(np.rint(x).astype(int).T)] & (at(sure, x, 0) > .5); x = x[k]; N, q = grad(x); p0 = at(u.real, x) + 1j * at(u.imag, x); o = r.standard_normal(x.shape); ok = np.ones(len(x), bool); h = np.zeros(len(x)); x0 = x.copy(); inp = np.zeros(len(x))
    for _ in range(NS):
        o -= (o * N).sum(1, keepdims=True) * N; o /= np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-6); L = grain(x); h += -ST * (o * L).sum(1) / np.where(np.abs((N * L).sum(1)) < .3, np.nan, (N * L).sum(1)) * q; x = x + ST * o; ok &= ((x >= 20) & (x < np.array(n) - 20)).all(1); x = np.clip(x, 0, np.array(n) - 1.)
        N, q = grad(x)
        for _ in range(2): p = at(u.real, x) + 1j * at(u.imag, x); f = np.angle(p0 * p.conj()) / (2 * np.pi); x = np.clip(x + (np.clip(f / np.maximum(q, 1e-3), -3, 3))[:, None] * N, 0, np.array(n) - 1.); N, q = grad(x)
        ok &= (at(sure, x) > .3) & (np.abs(f) < .1) & (q > 1 / 60) & (q < 1 / 5); inp += pap[tuple(np.rint(x).astype(int).T)]
    ok &= np.isfinite(h) & (inp >= .8 * NS); return np.stack([np.abs(h), so[tuple(np.rint(x0).astype(int).T)], np.abs(h) / np.maximum(q, 1e-3)], 1)[ok][:m]
if __name__ == "__main__":
    from multiprocessing import Pool
    A = sys.argv[1:]; opt = lambda k, d: (A.pop(A.index(k) + 1), A.remove(k))[0] if k in A else d; np_, m, T = int(opt("--procs", 4)), int(opt("--n", 400)), opt("--turns", None)
    if not A or "=" not in A[0]: sys.exit(__doc__)
    J, W = [], []
    for a in A:
        k, g = a.split("=", 1); D = sorted(d for x in g.split(",") for d in glob.glob(x) if os.path.exists(d + "/ct.u8")); J += list(enumerate(D)); W += [k] * len(D)
    with Pool(np_) as p:
        H = {}
        for (_, d), k, h in zip(J, W, p.map(hist, [d for _, d in J], 1)): H[k, scan(d)] = H.get((k, scan(d)), 0) + h
        R = p.map(one, [(d, T, m, C.levels(H[k, scan(d)]), i) for (i, d), k in zip(J, W)], 1)
    print("ways that lead off by over half a turn, %       all             solid           loose        | slope, um a mm, solid: middle, 90th | boxes, ways")
    for k in dict.fromkeys(W):
        X = [x for w, x in zip(W, R) if w == k and len(x) >= 20]; f = lambda c: [100 * (x[c(x), 0] > .5).mean() for x in X if c(x).sum() >= 20]; o = []
        for c in (lambda x: x[:, 1] >= 0, lambda x: x[:, 1] >= .95, lambda x: x[:, 1] < .95): y = np.array(f(c)); o.append(f"{y.mean():5.1f} +- {y.std() / max(len(y) - 1, 1) ** .5:4.1f}" if len(y) else "      -      ")
        Z = np.concatenate(X); s = Z[Z[:, 1] >= .95, 2] / (ST * NS) * 1000 if (Z[:, 1] >= .95).sum() > 20 else np.array([np.nan]); print(f"{k:40s} " + "   ".join(o) + f"   | {np.median(s):4.0f} {np.percentile(s, 90):4.0f}   | {len(X)}, {len(Z)}")
