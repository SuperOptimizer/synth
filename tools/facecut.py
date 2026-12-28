"""facecut.py NAME=LIST ..     the mean grey across a sheet, from face to face, on drawn boxes and boxes of real scans alike: nothing but the greys is asked, no label. LIST: a file of box folders

From points in papyrus a line runs straight across the layers (largest way of the structure tensor over 70 um), its greys the mean of five lines a voxel or so apart. Walking outwards, a face is where the grey falls under half way from air to papyrus and stays there for 25 um or more: a thinner dark line inside a sheet is no face. Two kinds of place:
  loose    a sheet with a face on both sides and 40 um or more of air beyond each, 60 to 190 um thick: its greys from face (0) to face (1), both ways round
  packed   a face on one side and none within 220 um on the other: the greys by the depth under the face, um
Air 0 and papyrus 1 as in stripes.py. For loose sheets also:
  faces    mean grey at .12 to .28 of the way in from either face;  middle  at .42 to .58;  hollow  faces less middle
  split    share of sheets whose middle is darker than their faces by .2 or more;  spread  of hollow from place to place;  thick  um
Means over a scan, then scrolls or looks; +-: their scatter over the root of their number; lists that share scrolls are compared scroll by scroll. DUMP=FILE.npz keeps every place."""
import sys, os, numpy as np
from multiprocessing import Pool
from scipy.ndimage import gaussian_filter as G, map_coordinates
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import stripes as S
STEP, REACH, X, DEP = 4., 220., np.linspace(0, 1, 21), np.arange(0, 201, 10.); POINTS = int(os.environ.get("POINTS", 40000))
def faces(p):   # of lines (n, 2k + 1) through the middle: distance to the face either way, um (nan: none), and how long the dark lasts there
    k = p.shape[1] // 2; need = int(np.ceil(25 / STEP)); R = []
    for q in (p[:, k:], p[:, k::-1]):
        low = q < .5; c = np.cumsum(np.pad(low, ((0, 0), (1, 0))), 1); run = c[:, need:] - c[:, :-need] == need; has = run.any(1); i = np.where(has, run.argmax(1), 1); i = np.maximum(i, 1); r = np.arange(len(q)); a, b = q[r, i - 1], q[r, i]
        at = (i - 1 + np.clip((a - .5) / np.maximum(a - b, 1e-3), 0, 1)) * STEP; up = np.where(np.arange(q.shape[1])[None] > i[:, None], ~low, False); end = np.where(up.any(1), up.argmax(1), q.shape[1]); R.append((np.where(has, at, np.nan), np.where(has, (end - i) * STEP, 0)))
    return R
def one(a):
    d, air, pap = a; t, um, v = S.load(d); v = v.astype("f4"); ok = v > 0; x = (v - air) / (pap - air); m = (G(x, 1.5) > .5) & ok; g = np.gradient(G(x, 1.)); W = 70 / S.FW / um; e = int(np.ceil((REACH + 15) / um)); rng = np.random.default_rng(1)
    J = [G(g[i] * g[j], W) for i, j in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))]; del g; c = np.zeros(v.shape, bool); c[e:-e, e:-e, e:-e] = True; P = np.argwhere(m & c)
    if len(P) < 2000: return S.key(d, t), None
    P = P[rng.choice(len(P), min(POINTS, len(P)), replace=False)]; T = np.stack([j[tuple(P.T)] for j in J], -1)[:, [[0, 1, 2], [1, 3, 4], [2, 4, 5]]].astype("f8"); w, E = np.linalg.eigh(T); keep = w[:, 2] > .6 * w.sum(1); P, E = P[keep], E[keep]; del J   # where the layers have a way at all
    s = np.arange(-REACH, REACH + .1, STEP) / um; r = 1.2; L = 0
    for u, k in ((0, 0), (r, 0), (-r, 0), (r, 1), (-r, 1)): q = P[:, None] + u * E[:, None, :, k] + s[None, :, None] * E[:, None, :, 2]; L = L + map_coordinates(x, np.moveaxis(q, -1, 0).reshape(3, -1), order=1, mode="nearest").reshape(len(P), -1)
    L = (L / 5).astype("f4"); (f1, a1), (f0, a0) = faces(L); k = L.shape[1] // 2; at = lambda i, um_: (lambda z, j: L[i[:, None], j] * (1 - z) + L[i[:, None], np.minimum(j + 1, L.shape[1] - 1)] * z)((um_ / STEP + k) % 1, np.floor(um_ / STEP + k).astype(int).clip(0, L.shape[1] - 1))
    th = f0 + f1; i = np.flatnonzero((a0 >= 40) & (a1 >= 40) & (th >= 60) & (th <= 190)); A = at(i, -f0[i, None] + X[None] * th[i, None]) if len(i) else np.zeros((0, len(X)), "f4")
    B = [at(j, sg * (f[j, None] - DEP[None])) for f, o, sg in ((f1, f0, 1), (f0, f1, -1)) for j in [np.flatnonzero(np.isfinite(f) & ~np.isfinite(o) & (f <= REACH - 200 + 180))] if len(j)]; B = np.concatenate(B) if B else np.zeros((0, len(DEP)), "f4")
    B = B[(B[:, 2:] > -9).all(1)]
    return S.key(d, t), (A.astype("f4"), th[i].astype("f4"), B.astype("f4"))
def measure(A, th): f = (A[:, 2:6].mean(1) + A[:, 15:19].mean(1)) / 2; m = A[:, 8:13].mean(1); return f, m, f - m
def table(L, P):
    E = P.map(S.ends, L); air, top = {}, {}
    for k, a, p in E: air[k], top[k] = min(a, air.get(k, 255.)), max(p, top.get(k, 0.))
    D = {}
    for k, r in P.imap(one, [(d, air[k], p) for d, (k, a, p) in zip(L, E) if p - air[k] >= .6 * (top[k] - air[k])]):
        if r: D.setdefault(k[0], []).append(r)
    return {k: tuple(np.concatenate([r[i] for r in R]) for i in range(3)) for k, R in D.items()}
def main():
    T = {}
    with Pool(int(os.environ.get("NP", 1))) as P:
        for a in sys.argv[1:]: n, f = a.split("=", 1); T[n] = table(S.read(f), P)
    if os.environ.get("DUMP"): np.savez(os.environ["DUMP"], **{f"{n}|{s}|{k}": x for n, t in T.items() for s, r in t.items() for k, x in zip(("loose", "thick", "packed"), r)})
    first = next(iter(T)); F = {}; N = ("faces", "middle", "hollow", "split", "spread", "thick")
    for n, t in T.items():
        for s, (A, th, B) in t.items():
            if len(A) >= 200: f, m, h = measure(A, th); p = (A.mean(0) + A.mean(0)[::-1]) / 2; F.setdefault("loose", {}).setdefault(n, {})[s] = np.r_[f.mean(), m.mean(), h.mean(), (h > .2).mean(), h.std(), np.median(th), p[:11]]
            if len(B) >= 200: F.setdefault("packed", {}).setdefault(n, {})[s] = B.mean(0)
    for kind, H, w in (("loose", N + tuple("%.2f" % x for x in X[:11]), 7), ("packed", tuple("%.0f um" % x for x in DEP), 7)):
        print(f"\n{kind}\n%-30s" % "" + " ".join(f"{x:>{w}s}" for x in H))
        for n, t in F.get(kind, {}).items():
            if os.environ.get("EACH"):
                for s, x in sorted(t.items()): print("  %-28s" % f"{s} {len(T[n][s][0 if kind == 'loose' else 2])}" + " ".join(f"{y:{w}.3f}" for y in x))
            M = np.array(list(t.values())); print("%-30s" % f"{n}: {len(t)} scrolls/looks" + " ".join(f"{y:{w}.3f}" for y in M.mean(0)))
            c = [s for s in t if s in F[kind].get(first, {})]
            if n != first and len(c) > 2: Y = np.array([t[s] - F[kind][first][s] for s in c]); print("%-30s" % f"  scroll by scroll, {len(c)}" + " ".join(f"{y:+{w}.3f}" for y in Y.mean(0))); print("%-30s" % "  in errors" + " ".join(f"{y:+{w}.1f}" for y in Y.mean(0) / (Y.std(0, ddof=1) / len(c) ** .5)))
if __name__ == "__main__": main()
