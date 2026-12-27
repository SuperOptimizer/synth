"""surfs.py: surfaces that somebody has laid along the sheets of a scroll, as grids of points [h][w][z y x], made ready for src/meshbox.c. No scroll is named here; which surfaces, which scan and which ground is forbidden is the business of the program that calls it.
turns(P, axis, n): the turn of every point as a whole number a sheet: the angle round the axis, followed along the surface, less the angle of the place itself, over 2 pi. One more on the next sheet outwards, if the surface runs round the axis"""
import struct, numpy as np
def normals(P):
    u = np.empty_like(P); v = np.empty_like(P); u[:, 1:-1] = P[:, 2:] - P[:, :-2]; u[:, 0] = P[:, 1] - P[:, 0]; u[:, -1] = P[:, -1] - P[:, -2]; v[1:-1] = P[2:] - P[:-2]; v[0] = P[1] - P[0]; v[-1] = P[-1] - P[-2]
    n = np.cross(u, v); return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
def radial(P, axis): return P[..., 1:] - axis(P[..., 0].reshape(-1)).reshape(*P.shape[:2], 2)
def outward(P, axis):
    """+1 if d/dw x d/dh points away from the axis on most of the surface, else -1"""
    n = normals(P); return 1. if np.nanmean(np.sign((n[..., 1:] * radial(P, axis)).sum(-1))) >= 0 else -1.
def follow(th, labels=False):
    """angles [h][w], NaN: no point -> the same, followed along the surface without jumps, rows first, then from row to row by what most of their common points say; pieces that do not hang together begin each where it is. labels: also which piece each point belongs to (-1: no point)"""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import breadth_first_order, connected_components
    h, w = th.shape; ok = np.isfinite(th); st = np.concatenate([np.ones((h, 1), bool), ~ok[:, :-1]], 1) & ok; lab = np.where(ok, np.cumsum(st.reshape(-1)).reshape(h, w) - 1, -1); nr = int(st.sum())   # st: a run of a row begins
    if not nr: return (th, lab) if labels else th
    j = np.where(ok[:, 1:] & ok[:, :-1], np.round(np.nan_to_num(np.diff(th, axis=1)) / (2 * np.pi)), 0); c = -np.concatenate([np.zeros((h, 1)), np.cumsum(j, 1)], 1); first = np.zeros(nr); first[lab[st]] = c[st]; f = np.where(ok, th + 2 * np.pi * (c - first[np.maximum(lab, 0)]), np.nan)
    v = ok[1:] & ok[:-1]; a, b = lab[:-1][v], lab[1:][v]; k = np.round((f[1:] - f[:-1])[v] / (2 * np.pi)).astype(int)   # run b is k turns ahead of run a
    if not len(a): return (f, lab) if labels else f
    key = a.astype(np.int64) * nr + b; o = np.lexsort((k, key)); key, k = key[o], k[o]; g = np.flatnonzero(np.r_[True, (key[1:] != key[:-1]) | (k[1:] != k[:-1])]); cnt = np.diff(np.r_[g, len(key)]); ks, kk = key[g], k[g]; o = np.lexsort((-cnt, ks)); ks, kk = ks[o], kk[o]; u = np.r_[True, ks[1:] != ks[:-1]]; A, B, kk = ks[u] // nr, ks[u] % nr, kk[u]
    i = np.r_[A, B], np.r_[B, A]; G = coo_matrix((np.ones(2 * len(A)), i), (nr, nr)).tocsr(); K = coo_matrix((np.r_[kk, -kk] + 1000., i), (nr, nr)).tocsr(); nc, cc = connected_components(G, False); off = np.zeros(nr); done = np.zeros(nc, bool)
    for r in np.argsort(-np.bincount(lab[ok], minlength=nr)):   # each piece from its longest run
        if done[cc[r]]: continue
        done[cc[r]] = True; q, p = breadth_first_order(G, r, False)
        if len(q) > 1:
            for x, y in zip(q[1:], np.asarray(K[p[q[1:]], q[1:]]).reshape(-1) - 1000): off[x] = off[p[x]] + y
    f = np.where(ok, f - 2 * np.pi * off[np.maximum(lab, 0)], np.nan); return (f, np.where(ok, cc[np.maximum(lab, 0)], -1)) if labels else f
def angles(P, axis): r = radial(P, axis); return np.arctan2(r[..., 0], r[..., 1])
def whole(F, P, axis, n, sense=1):
    """F: followed angles; the turn of each point in a box of n voxels a side. The place's own angle is counted from the box's middle on, so that its jump lies on the far side of the axis"""
    a = axis(np.array([n / 2.]))[0]; b0 = np.arctan2(n / 2 - a[0], n / 2 - a[1]); rel = (angles(P, axis) - b0 + np.pi) % (2 * np.pi) - np.pi; return np.round((F - rel - b0) / (2 * np.pi)) * sense
def sense(F, P, axis):   # +1: the angle grows outwards along the surface
    r = np.hypot(*np.moveaxis(radial(P, axis), -1, 0)); ok = np.isfinite(F); return 1 if np.polyfit(F[ok][::17], r[ok][::17], 1)[0] > 0 else -1
def turns(P, axis, n): F = follow(angles(P, axis)); return whole(F, P, axis, n, sense(F, P, axis))
def crop(P, K, W, sg, n, m, t=64):
    """the pieces of t x t points of a surface that reach within m voxels of the box, neighbours along a row in one, as grids for write()"""
    out = []; h, w = P.shape[:2]
    for y in range(0, h - 1, t):
        run = None
        for x in range(0, w - 1, t):
            q = P[y:y + t + 1, x:x + t + 1]; ok = np.isfinite(q[..., 0]); hit = ok.any() and ((q[ok].min(0) < n + m) & (q[ok].max(0) > -m)).all()
            if hit: run = (run[0], x) if run else (x, x)
            if run and (not hit or x + t >= w - 1): s = slice(y, y + t + 1), slice(run[0], run[1] + t + 1); out.append((np.concatenate([P[s], K[s][..., None], W[s][..., None]], -1).astype("<f4"), sg)); run = None
    return out
def write(f, S):
    with open(f, "wb") as o:
        o.write(b"surfs1\0\0" + struct.pack("<q", len(S)))
        for v, sg in S: o.write(struct.pack("<qqd", v.shape[0], v.shape[1], sg)); o.write(np.ascontiguousarray(v, "<f4").tobytes())
