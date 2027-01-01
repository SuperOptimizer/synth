"""hold.py: does a net hold one sheet over 1.15 mm on the ladder's three hard boxes? 120 cubes of 128 voxels a box, each about the middle of a traced way, so a net needs to see no more than 1.23 mm (docs/runs-december.md, "The view"; gate R of docs/ladder.md)
hold.py prep LADDER DIR                    DIR/BOX.at, the cubes' middles, for `bignet tiles .. --at DIR/BOX.at --tile 128 --um U`; DIR/BOX.u8, the cubes themselves in one row, for nets of the scan's own voxel:
                                           `cube tiles` or `wsm tiles .. DIR/BOX.u8 15360 128 128 OUT --side 128 --overlap 0 --minfg 0`
hold.py run NET.nwc LADDER DIR OUT [--side 512] [--bignet out/bignet]     a net of `bignet --cell 4` on all of them
hold.py read LADDER DIR [NAME=]OUT ..      the share of ways of 120 voxels along a traced fibre whose ends lie over half a turn apart, each net brought to equal turns (its own middle count from a sheet to the next, 1), the mean of the boxes +- one error
                                           (cubes drawn anew); then by fifths of how grey the fainter seam beside the sheet stays, open to solid. OUT/BOX/t0000000.bin: tile i is cube i
LADDER: realbox.py ladder, ladder.py prep. For scoring only: nothing is fitted to it. WSM v3 has 15.3 +- .6, plain chance about 50"""
import os, subprocess, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ladder as L
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
B, M, EDGE = ("r3-0009B", "r4-0814", "r5-0841"), 120, (.29, .40, .47, .55)   # (the fifths' edges: those of all ways on the three boxes, docs/runs-december.md, "steps")
rows = {r["name"]: r for r in L.rows()}
def base(D, name):
    r = rows[name]; n = tuple(int(r[c]) for c in ("nz", "ny", "nx")); F = np.load(f"{D}/{name}/fib.npz"); O = F["off"]
    return float(r["spacing"]), n, F["pts"] - np.array([int(r[c]) for c in "zyx"]), np.repeat(np.arange(len(O) - 1), np.diff(O)), F["fam"], np.memmap(f"{D}/{name}/ct.u8", "u1", "r", shape=n)
def prep(D, V):
    os.makedirs(V, exist_ok=True)
    for name in B:
        _, n, P, fid, _, ct = base(D, name); a = np.arange(len(P) - 20); a = a[fid[a] == fid[a + 20]]; m = (P[a] + P[a + 20]) / 2; a = a[((m >= 128) & (m <= np.array(n) - 128)).all(1)]
        c = np.round((P[a] + P[a + 20])[np.random.default_rng(1).choice(len(a), M, replace=False)] / 4).astype(int) * 2; np.savetxt(f"{V}/{name}.at", c, "%d")
        with open(f"{V}/{name}.u8", "wb") as w: [w.write(np.ascontiguousarray(ct[z - 64:z + 64, y - 64:y + 64, x - 64:x + 64]).tobytes()) for z, y, x in c]
def ways(D, V, name, nets):   # for each net: (cube, seam's grey, the phase from end to end) of the ways, and |phase| from a fibre to the next sheet's
    sp, n, P, fid, fam, ct = base(D, name); dirs = L.ctdirs(f"{D}/{name}", n); sm = ct[::4, ::4, ::4].astype("f4"); lo, hi = np.percentile(sm[sm > 0], (3, 90)); off = np.arange(-1.1, 1.11, .1) * sp; A = [([], []) for _ in nets]
    for i, c in enumerate(np.loadtxt(f"{V}/{name}.at", int)):
        o = c - 64; j = np.flatnonzero(((P >= o + 2) & (P < o + 125)).all(1)); k = np.searchsorted(j, j + 20); a = np.flatnonzero(k < len(j)); a = a[j[k[a]] == j[a] + 20]; a = j[a[fid[j[a]] == fid[j[k[a]]]]]
        N = dirs(P[j]); q = cKDTree(P[j]).query_pairs(42, output_type="ndarray"); u, v = q.T if len(q) else (np.zeros(0, int),) * 2; e = P[j[v]] - P[j[u]]; s = np.abs((e * N[u]).sum(1))   # two fibres that run the same way, a sheet apart
        g = (np.sqrt(np.maximum((e ** 2).sum(1) - s * s, 0)) < 4) & (fid[j[u]] != fid[j[v]]) & (np.abs((N[u] * N[v]).sum(1)) > .9) & (fam[fid[j[u]]] == fam[fid[j[v]]]) & (s / sp >= .8) & (s / sp < 1.2); u, v = j[u[g]], j[v[g]]
        if len(a) > 40: a = a[np.random.default_rng(i).choice(len(a), 40, replace=False)]
        if len(a):
            f = P[a[:, None] + np.arange(21)].astype(float); Nf = dirs(f.reshape(-1, 3)).reshape(f.shape); g = (map_coordinates(ct, np.clip(f[:, :, None] + off[None, None, :, None] * Nf[:, :, None], 0, np.array(n) - 1).reshape(-1, 3).T, order=1).reshape(len(a), 21, len(off)) - lo) / (hi - lo)
            grey = np.stack([g[:, :, off < -.3 * sp].min(2), g[:, :, off > .3 * sp].min(2)], 2).max(2).mean(1)
        for (_, t), K in zip(nets, A):
            ph = L.phase(f"{t}/{name}", i); at = lambda p: map_coordinates(ph, ((p.astype(float) - o) / 2 - .25).T, order=1, mode="nearest")
            if len(a): K[0].append(np.stack([np.full(len(a), i), grey, at(P[a + 20]) - at(P[a])], 1))
            if len(u): K[1].append(np.abs(at(P[v]) - at(P[u])))
    return [(np.concatenate(w), np.concatenate(x)) for w, x in A]
def read(D, V, nets):
    R = [ways(D, V, name, nets) for name in B]; print("net: turns counted from a sheet to the next, a box | wrong over 120 voxels with equal turns, %, mean of the boxes +- one error (each box) | by fifths of the fainter seam's grey, open to solid | ways")
    for i, (nm, _) in enumerate(nets):
        T, E, W, Q = [], [], [], []
        for r in R:
            w, x = r[i]; t = np.median(x); bad = np.abs(w[:, 2]) / max(t, .05) > .5; g = np.random.default_rng(1); I = [np.flatnonzero(w[:, 0] == k) for k in np.unique(w[:, 0])]
            T.append(t), W.append(bad.mean()), Q.append(np.stack([np.digitize(w[:, 1], EDGE), bad], 1)), E.append(np.std([bad[np.concatenate([I[k] for k in g.integers(0, len(I), len(I))])].mean() for _ in range(500)]))
        Q = np.concatenate(Q); m = 100 * np.mean(W)
        print(f"{nm:12s} " + " ".join(f"{t:.2f}" for t in T) + f" | {m:.1f} +- {100 * np.sqrt(np.square(E).sum()) / 3:.1f} (" + " ".join(f"{100 * w:.0f}" for w in W) + ") | " + " ".join(f"{100 * Q[Q[:, 0] == f, 1].mean():.0f}" for f in range(5)) + f" | {len(Q)}")
if __name__ == "__main__":
    A = sys.argv[1:]; opt = {k: (A.pop(A.index(k) + 1), A.remove(k))[0] if k in A else d for k, d in (("--side", "512"), ("--bignet", "out/bignet"))}
    if A[:1] == ["prep"] and len(A) == 3: prep(*A[1:])
    elif A[:1] == ["read"] and len(A) > 3: read(A[1], A[2], [x.split("=", 1) if "=" in x else (os.path.basename(x.rstrip("/")), x) for x in A[3:]])
    elif A[:1] == ["run"] and len(A) == 5:
        for name in B:
            r = rows[name]; os.makedirs(f"{A[4]}/{name}", exist_ok=True)
            subprocess.run([opt["--bignet"], "tiles", A[1], f"{A[2]}/{name}/ct.u8", r["nz"], r["ny"], r["nx"], f"{A[4]}/{name}", "--side", opt["--side"], "--um", r["um"], "--at", f"{A[3]}/{name}.at", "--tile", "128", "--minfg", "0"], check=True)
    else: sys.exit(__doc__)
