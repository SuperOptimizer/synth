"""weave.py --real DIR.. --made DIR.. [--at .95]      do fibres show in the plane of the sheet? How alike the picture stays some way on, in every direction in that plane, in solid places of real boxes and of ours, by the picture alone
A walk of 48 um a step stays in its layer; 0 degrees: along the scroll's axis, 90: round it. The picture less its wide blur (38 um), all places of a box with that share of papyrus within .43 mm taken together, middle over the boxes.
Straight fibres show as an even fall at 0 and 90 with little left between them; blotches fall alike in every direction. Boxes of about 9.6 um; boxes with the holder in them are left out (data/critic-leave.txt)."""
import os, sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
from scipy import ndimage as nd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import critic as C, shapes as S
TH = np.arange(-75, 91, 15); K = 10
def box(q):
    d, lev, at = q; t = {l.split()[0]: l.split()[1:] for l in open(d + "/box.txt") if l.strip()}; n = np.array([int(x) for x in t["n"]]); um = float(t["um"][0]); v = np.array(np.memmap(d + "/ct.u8", "u1", "r", shape=tuple(n))); a_, p_ = lev; g = np.random.default_rng(1)
    R = S.reduced(v, a_, p_, um) > .5; h = int(round(215 / um)); share = nd.uniform_filter(R.astype(np.float32), 2 * h + 1); W = nd.gaussian_filter((v.astype(np.float32) - a_) / (p_ - a_), .4 * 9.6 / um); g1 = [nd.sobel(W, a) for a in range(3)]
    T = np.stack([nd.gaussian_filter(S.half(g1[a] * g1[b]), 3 * 9.6 / um) for a, b in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))]); T = T[:, ::2, ::2, ::2]; N2 = np.array(T.shape[1:]); E3 = np.linalg.eigh(np.stack([T[[0, 3, 4]], T[[3, 1, 5]], T[[4, 5, 2]]]).transpose(2, 3, 4, 0, 1))[1][..., 2]; F = W - nd.gaussian_filter(W, 4 * 9.6 / um)
    def U(X): J = np.clip(np.rint(X).astype(int) // 4, 0, N2 - 1).T; return E3[J[0], J[1], J[2]]
    P = np.argwhere(share[::4, ::4, ::4] >= at) * 4; P = P[((P >= h // 2) & (P < n - h // 2)).all(1)]
    if len(P) < 200: return os.path.basename(d), None
    p0 = P[g.integers(len(P), size=6000)] + g.uniform(0, 4, (6000, 3)); at3 = lambda X: nd.map_coordinates(F, X.T, order=1, mode="nearest"); u0 = U(p0); f0 = at3(p0); z = np.zeros_like(u0); z[:, 0] = 1; z -= (z * u0).sum(1)[:, None] * u0; l = np.linalg.norm(z, axis=1); k = l > .5; p0, u0, f0, z = p0[k], u0[k], f0[k], z[k] / l[k][:, None]; w = np.cross(u0, z); w *= np.sign(np.sum(w * np.array([0, 1, 0]), 1))[:, None] + (np.sum(w * np.array([0, 1, 0]), 1) == 0)[:, None]; M = np.full((len(TH), K), np.nan)
    for i, th in enumerate(np.deg2rad(TH)):
        e = np.cos(th) * z + np.sin(th) * w; p = p0.copy(); ok = np.ones(len(p), bool)
        for j in range(K):
            p = p + e * 48 / um; ok &= ((p >= 0) & (p < n - 1)).all(1); u = U(p); e -= (e * u).sum(1)[:, None] * u; e /= np.maximum(np.linalg.norm(e, axis=1)[:, None], 1e-6)
            if ok.sum() > 300: M[i, j] = np.corrcoef(f0[ok], at3(p)[ok])[0, 1]
    return os.path.basename(d), M
def main():
    a = sys.argv[1:]; at = float(C.arg(a, "--at", .95)); out = C.left_out(); J, W = [], []
    for y, k in enumerate(("--real", "--made")):
        B = {}; [B.setdefault(C.scan(d), []).append(d) for d in C.arg(a, k, [], True) if os.path.basename(d.rstrip("/")) not in out]
        for s, D in B.items():
            H = np.zeros(256)
            for d in D: v = np.fromfile(d + "/ct.u8", "u1"); t = {l.split()[0]: l.split()[1:] for l in open(d + "/box.txt") if l.strip()}; v = v.reshape([int(x) for x in t["n"]]); f = nd.gaussian_filter(v.astype(np.float32), 1.5 * 9.6 / float(t["um"][0])); H += np.bincount(np.rint(f[v > 0]).astype(int), minlength=256)
            J += [(d, C.levels(H), at) for d in D]; W += [y] * len(D)
    with Pool(int(C.arg(a, "--procs", 6))) as p: R = p.map(box, J, 1)
    for y, k in enumerate(("real", "ours")):
        M = [m for (_, m), w in zip(R, W) if w == y and m is not None]; print(f"{k}: {len(M)} boxes with such places")
        if not M: continue
        M = np.nanmedian(np.array(M), 0); print("  um on    " + " ".join(f"{48 * (j + 1):5d}" for j in range(K)))
        for i in np.argsort(abs(TH) * 2 + (TH < 0)) if "--short" not in a else (5, 8, 11): print(f"  {TH[i]:4d} deg " + " ".join(f"{x:5.2f}" for x in M[i]))
if __name__ == "__main__": main()
