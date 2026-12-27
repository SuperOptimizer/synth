"""score.py tiles BOX [NAME=]TILES..       a net's tiles (cube tiles, wsm tiles) on a box folder with exact turns (docs/interfaces.md), before any sync: pairs of sound papyrus in one tile
score.py field BOX [NAME=]FIELD.f32..   the same for a whole phase field at half resolution (uw sync, uw field): pairs anywhere in the box
score.py nodes BOX UMB NODES..          the unroller's end: the sheet crossings of uw sheets --nodes (or uw join's blocks), each with its whole turn, against the true turn there. UMB: the centre line, "z y x" a line
score.py real FIBRES.npz Z,Y,X [NAME=]TILES..   a real box: pairs of points on one traced fibre in one tile, which lie on one sheet (after max's tools/wsmintile.py); Z,Y,X: where the tiles' box starts in the fibres' voxels
    [--spacing VOXELS] real: the sheets' usual distance there, for plain distance and to see whether a phase was flattened

Exact turns: of two places D mm apart the true difference in turns is known: right when the phase's is within half a turn of it, one sign a tile (tiles) or for the box (field). Beside each net stands plain
distance: the way along the mean of the two TRUE normals over the box's own best spacing, which knows more than any net can and only fails where the spacing changes. `kept`: the phase's own turns over the
true ones: a flattened phase, which scores well on a fibre, does not reach 1. Errors: resampled over tiles (field: over blocks of 64 cells), for a difference to the first one paired."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import boxes
import sys, os, glob, numpy as np
A = sys.argv[1:]; H = 96
def opt(k, d):
    if k not in A: return d
    i = A.index(k); v = A[i + 1]; del A[i:i + 2]; return v
SP = float(opt("--spacing", 17)); MM = (.12, .3, .6, 1.2)
def named(a): return [((n.strip("=") or os.path.basename(p.rstrip("/"))), p) for n, _, p in (v.rpartition("=") for v in a)]
def tsv(d): return np.concatenate([np.loadtxt(f, comments="#", dtype=np.int64, ndmin=2) for f in sorted(glob.glob(d + "/tiles*.tsv"))])
def tile(d, i):
    b = np.fromfile(f"{d}/t{i:07d}.bin", np.uint8); h = round((len(b) / 4) ** (1 / 3)); n = h ** 3; return b[:2 * n].view("<i2").reshape(h, h, h).astype("f4") / 2048, b[2 * n:3 * n].reshape(h, h, h)
class Box:
    def __init__(s, d):
        t = dict((l.split()[0], l.split()[1:]) for l in boxes.lines(d) if l.strip())
        if "scroll" not in t: sys.exit(d + ": not a synthetic box")
        s.n = tuple(int(v) for v in t["n"]); h = tuple(v // 2 for v in s.n); s.um = float(t["um"][0]); g = lambda f, ty, e=(): np.memmap(f"{d}/{f}", ty, "r", shape=h + e)
        s.ph, s.T, s.m, s.nv, s.see = g("ph.f32", "f4"), g("T.f32", "f4"), g("m.u8", "u1"), g("n.i8", "i1", (3,)), g("see.u8", "u1"); s.h = h
    def pairs(s, o, h, k, rng, n):   # n pairs of papyrus k cells apart, both inside the window o .. o + h
        a = np.stack([rng.integers(0, v, n) for v in h], 1); v = rng.normal(size=a.shape); v *= k / np.linalg.norm(v, axis=1, keepdims=True); b = np.rint(a + v).astype(int); i = ((b >= 0) & (b < h)).all(1); a, b = a[i] + o, b[i] + o
        ok = lambda p: (s.m[tuple(p.T)] & (1 | 64 | 128)) == 1; i = ok(a) & ok(b); a, b = a[i], b[i]; dT = s.T[tuple(b.T)] - s.T[tuple(a.T)]; dp = s.ph[tuple(b.T)] - s.ph[tuple(a.T)]; an = dT - dp; dt = dT - (an - np.rint(an))   # (over the winding's start line)
        d = ((b - a) * (s.nv[tuple(a.T)].astype(float) + s.nv[tuple(b.T)]) / 254).sum(1); i = np.isfinite(dt) & (s.see[tuple(a.T)] > 31) & (s.see[tuple(b.T)] > 31); return a[i] - o, b[i] - o, dt[i], d[i]
def table(R, names, what):   # R[k]: rows (n, ok per name.., ) a resampling unit
    rng = np.random.default_rng(1)
    for k, (title, r) in enumerate(R):
        r = np.array(r, float)
        if not len(r) or not r[:, 0].sum(): continue
        B = rng.integers(0, len(r), (300, len(r))); w = r[B].sum(1); q = w[:, 1:] / np.maximum(w[:, :1], 1); a = r[:, 1:].sum(0) / r[:, 0].sum()
        print(f"{title} {int(r[:, 0].sum()):8d} pairs, {what}: " + "; ".join(f"{n} {a[i]:.4f}+-{q[:, i].std():.4f}" + (f" ({a[i] - a[0]:+.4f}+-{(q[:, i] - q[:, 0]).std():.4f})" if i else "") for i, n in enumerate(names)))
def tiles(box, it):
    X = Box(box); T = tsv(it[0][1]); T = [t for t in T if all(os.path.exists(f"{p}/t{t[0]:07d}.bin") for _, p in it)]; R = [[] for _ in MM]; K = np.zeros((len(it), 2)); rng = np.random.default_rng(0); names = [n for n, _ in it] + ["distance"]
    for t in T:
        P = [tile(p, t[0])[0] for _, p in it]; h = np.array(P[0].shape); o = t[4:7] // 2; S = []
        for j, mm in enumerate(MM): S.append(X.pairs(o, h, mm * 1000 / X.um / 2, rng, 20000))
        a, b, dt, d = S[0]; 
        if len(dt) < 200: continue
        dens = (d * dt).sum() / max((d * d).sum(), 1e-9); sg = [1 if ((p[tuple(b.T)] - p[tuple(a.T)]) * dt).sum() >= 0 else -1 for p in P]
        for j, (a, b, dt, d) in enumerate(S):
            e = [s * (p[tuple(b.T)] - p[tuple(a.T)]) for p, s in zip(P, sg)]; far = abs(dt) >= .5; R[j].append([far.sum()] + [(abs(v - dt)[far] < .5).sum() for v in e + [d * dens]])
            if j == 1: K += [[(v * np.sign(dt))[abs(dt) > 1].sum(), abs(dt)[abs(dt) > 1].sum()] for v in e]
    print(f"{len(R[0])} tiles of {box}"); table([(f"{m:4.2f} mm", r) for m, r in zip(MM, R)], names, "on two sheets, right"); print("kept: " + "; ".join(f"{n} {k[0] / max(k[1], 1e-9):.3f}" for (n, _), k in zip(it, K)))
def field(box, it):
    X = Box(box); F = [np.memmap(p, "f4", "r", shape=X.h) for _, p in it]; rng = np.random.default_rng(0); R = []; K = []; names = [n for n, _ in it] + ["distance"]; sg = None; o = np.zeros(3, int); cov = X.m[::4, ::4, ::4] & 1 > 0
    for mm in MM + (2.4,):
        a, b, dt, d = X.pairs(o, np.array(X.h), mm * 1000 / X.um / 2, rng, 3000000); e = [f[tuple(b.T)] - f[tuple(a.T)] for f in F]
        if sg is None: sg = [1 if np.nansum(v * dt) >= 0 else -1 for v in e]; dens = (d * dt).sum() / (d * d).sum()
        e = [s * v for s, v in zip(sg, e)]; far = abs(dt) >= .5; u, i = np.unique((a // 64 @ np.array([10000, 100, 1]))[far], return_inverse=True)
        R.append((f"{mm:4.2f} mm", np.stack([np.bincount(i)] + [np.bincount(i, np.nan_to_num(abs(v - dt)[far], nan=9) < .5) for v in e + [d * dens]], 1)))
        if mm == MM[1]: g = abs(dt) > 1; K = [np.nansum((v * np.sign(dt))[g]) / abs(dt)[g & np.isfinite(v)].sum() for v in e]
    table(R, names, "on two sheets, right"); print("kept: " + "; ".join(f"{n} {k:.3f}, covered {np.isfinite(f[::4, ::4, ::4])[cov].mean():.3f}" for (n, _), k, f in zip(it, K, F)))
def nodes(box, umb, files):
    X = Box(box); U = np.loadtxt(umb, ndmin=2); G = []
    for f in files:
        with open(f, "rb") as h: _, za, nz, nt, sg = h.readline().split(); za, nz, nt, sg = int(za), int(nz), int(nt), int(sg); ray = np.fromfile(h, "<i8", nz * nt + 1); R = np.fromfile(h, "<f4", ray[-1]).astype(float); no = np.fromfile(h, "<i4", ray[-1])
        k = np.repeat(np.arange(nz * nt), np.diff(ray)); z = za + 8. * (k // nt); an = (k % nt) / nt; q = np.stack([z, np.interp(z, U[:, 0], U[:, 1]) + R * np.sin(2 * np.pi * an), np.interp(z, U[:, 0], U[:, 2]) + R * np.cos(2 * np.pi * an)], 1)
        i = np.rint(q / 2 - .25).astype(int); g = ((i >= 0) & (i < X.h)).all(1); i = i[g]; T = X.T[tuple(i.T)]; m = X.m[tuple(i.T)]; e = no[g] + sg * an[g] - np.where(np.isfinite(T), T, np.nan); ok = np.isfinite(e) & ((m & 65) == 1); G.append(e[ok]); print(f"{f}: {g.sum()} crossings, {np.isfinite(e).sum()} where a turn is known, {ok.sum()} on papyrus")
    E = np.concatenate(G); c = np.rint(E); v, n = np.unique(c, return_counts=True); e = E - v[n.argmax()]; print(f"whole turns right: {(abs(e) < .5).mean():.4f} of {len(e)}; one off {((abs(e) >= .5) & (abs(e) < 1.5)).mean():.4f}, more {(abs(e) >= 1.5).mean():.4f}; median error of the right ones {np.median(abs(e[abs(e) < .5])):.4f} turns")
def real(fib, org, it):
    from scipy.ndimage import map_coordinates
    F = np.load(fib); P, O, fam = F["pts"] - np.array([float(v) for v in org.split(",")]), F["off"], F["fam"]; fid = np.repeat(np.arange(len(O) - 1), np.diff(O)); T = tsv(it[0][1]); T = [t for t in T if all(os.path.exists(f"{p}/t{t[0]:07d}.bin") for _, p in it)]
    s = np.argsort(P[:, 0]); qz = P[s, 0]; R = {}; st = [[] for _ in it]
    for t in T:
        V = [tile(p, t[0]) for _, p in it]; S = 2 * V[0][0].shape[0]; o = t[4:7]; a, b = np.searchsorted(qz, [o[0] + 1, o[0] + S - 2]); j = s[a:b]; j = np.sort(j[((P[j, 1:] > o[1:] + 1) & (P[j, 1:] < o[1:] + S - 2)).all(1)])
        if len(j) < 20: continue
        c = ((P[j] - o) / 2 - .25).T; v = [map_coordinates(x, c, order=1, mode="nearest") for x, _ in V]
        for i, (x, w) in enumerate(V): g = np.sqrt(sum(((np.roll(x, -1, k) - np.roll(x, 1, k)) / 4) ** 2 for k in range(3)))[1:-1, 1:-1, 1:-1]; g = g[w[1:-1, 1:-1, 1:-1] > 90]; st[i].append(np.median(g) if len(g) else 0)   # turns a voxel
        for L in (10, 20):   # the fibres' points are 6 voxels apart
            k = np.searchsorted(j, j + L); a = np.nonzero(k < len(j))[0]; a = a[j[k[a]] == j[a] + L]; a = a[fid[j[a]] == fid[j[k[a]]]]
            for f in "HV":
                e = a[fam[fid[j[a]]] == f]
                if len(e): R.setdefault((f, L), []).append([len(e)] + [(abs(x[k[e]] - x[e]) > .5).sum() for x in v])
    print(f"{len(T)} tiles"); table([(f"family {f} {6 * L} voxels", r) for (f, L), r in sorted(R.items())], [n for n, _ in it], "of one sheet, over half a turn apart (less is better)")
    print("turns a voxel on the sheets, middle tile (1 / spacing; near nothing: a flat phase, whose score above says nothing): " + "; ".join(f"{n} {np.median(x):.4f}" for (n, _), x in zip(it, st)))
if __name__ == "__main__":
    if len(A) < 3 or A[0] not in ("tiles", "field", "nodes", "real"): sys.exit(__doc__)
    if A[0] == "real": real(A[1], A[2], named(A[3:]))
    elif A[0] == "nodes": nodes(A[1], A[2], A[3:])
    else: globals()[A[0]](A[1], named(A[2:]))
