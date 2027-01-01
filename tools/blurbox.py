# blurbox.py LIST [K 3] [SEED 1]: beside each box's ct.u8 K copies ct.1.u8 .. smoothed by the picture's own sheet directions (for cube train --blurred K; docs/runs-december.md, "blurred"): across the sheets by sd 0 to 1.5 voxels, then in their plane by sd 0 to 6, both even draws; blur.txt holds the draws
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import boxes
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from measure import Dirs
from scipy.ndimage import map_coordinates
from multiprocessing import Pool
A = sys.argv[1:]; K = int(A[1]) if len(A) > 1 else 3; SEED = int(A[2]) if len(A) > 2 else 1; Q = os.environ.get("MAXS", "1.5 6").split(); MA, MP = map(float, Q)
def across(sd): r = np.arange(-int(np.ceil(3 * sd)), int(np.ceil(3 * sd)) + 1.); w = np.exp(-r ** 2 / 2 / sd ** 2); return r[:, None], w / w.sum()
def lattice(sd): st = max(sd / 2.4, .5); r = np.arange(-int(2.2 * sd // st) * st, 2.2 * sd + .01, st); a, b = np.meshgrid(r, r); k = np.hypot(a, b) <= 2.2 * sd + .01; w = np.exp(-(a ** 2 + b ** 2)[k] / 2 / sd ** 2); return np.stack([a[k], b[k]], 1), w / w.sum()
def smooth(v, p, z, ax, off, w):
    out = np.zeros(len(p), np.float32)
    for a in range(0, len(p), 1 << 18):
        q = p[a:a + (1 << 18)]; s = np.zeros(len(q), np.float32); B = [x[a:a + (1 << 18)] for x in ax]
        for f, c in zip(off, w): s += np.float32(c) * map_coordinates(v, (q + sum(np.float32(g) * b for g, b in zip(f, B))).T, order=1, mode="nearest", output=np.float32)
        out[a:a + (1 << 18)] = s
    return np.where(z, 0, np.maximum(out, 1))
def box(a):
    i, d = a; n = tuple(int(x) for x in next(l for l in boxes.lines(d) if l.startswith("n ")).split()[1:4]); u = np.fromfile(d + "/ct.u8", "u1").reshape(n); rng = np.random.default_rng([SEED, i]); S = rng.uniform(0, 1, (K, 2)) * (MA, MP)
    if os.path.exists(d + "/blur.txt") and all(os.path.exists(f"{d}/ct.{k + 1}.u8") for k in range(K)): return d, S
    v = u.astype(np.float32); D = Dirs(v); p = np.stack(np.meshgrid(*[np.arange(m) for m in n], indexing="ij"), -1).reshape(-1, 3).astype(np.float32); m = np.concatenate([D(p[k:k + (1 << 20)])[0] for k in range(0, len(p), 1 << 20)]).astype(np.float32); e = np.where(np.abs(m[:, :1]) < .7, [[1., 0, 0]], [[0, 1., 0]]).astype(np.float32); t = np.cross(m, e); t /= np.linalg.norm(t, axis=1, keepdims=True); b = np.cross(m, t); z = u.ravel() == 0
    for k, (sa, sp) in enumerate(S):
        w = v
        if sa > .2: w = smooth(w, p, z, [m], *across(sa)).reshape(n)
        if sp > .3: w = smooth(w, p, z, [t, b], *lattice(sp)).reshape(n)
        np.where(u == 0, 0, np.clip(np.rint(w), 1, 255)).astype("u1").tofile(f"{d}/ct.{k + 1}.tmp"); os.replace(f"{d}/ct.{k + 1}.tmp", f"{d}/ct.{k + 1}.u8")
    open(d + "/blur.txt", "w").write("".join(f"{k + 1} across {s[0]:.3f} plane {s[1]:.3f}\n" for k, s in enumerate(S))); return d, S
if __name__ == "__main__":
    L = [l.strip() for l in open(A[0]) if l.strip()]
    with Pool(int(os.environ.get("NP", 20))) as p:
        for j, (d, S) in enumerate(p.imap_unordered(box, list(enumerate(L)))): print(j + 1, d, " ".join(f"{a:.2f}/{b:.2f}" for a, b in S), flush=True)
    print("BLURBOX DONE", len(L))
