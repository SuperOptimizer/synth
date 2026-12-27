"""faint.py: how faint the seam beside a sheet is over ways of 120 voxels (1.15 mm), by the picture alone, the same way on real and drawn boxes
faint.py [--n 300] [--procs 6] GROUP=GLOB[,GLOB..] ..     GLOB of box folders (box.txt, ct.u8), or @FILE with a folder a line; the middle 256^3 of each box
Papyrus and air are read from the picture (critic.levels). A way starts anywhere in papyrus, is laid into the sheets' plane by the picture's own normals every 6 voxels and has to stay in papyrus (4 of 5 points). On either side of it, between .3 and 1.1 sheets away, the darkest point of the profile; the fainter side of the two, averaged over the way: 0 air, 1 papyrus. The five shares are cut at .29 .40 .47 .55, the fifths of the ladder's three hard boxes."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import boxes
import sys, os, glob
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from measure import Dirs; import critic as C
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter, uniform_filter
from multiprocessing import Pool
A = sys.argv[1:]; N, NP = 300, 6
while A[:1] in (["--n"], ["--procs"]):
    if A[0] == "--n": N = int(A[1])
    else: NP = int(A[1])
    A = A[2:]
if not A or "=" not in A[0]: sys.exit(__doc__)
EDGE = (.29, .40, .47, .55); SP = 16.
def one(q):
    g, b = q; t = boxes.head(b); n = [int(x) for x in t["n"]]; um = float(t["um"][0]); v = np.array(np.memmap(b + "/ct.u8", "u1", "r", shape=tuple(n)))
    if min(n) > 256: o = [(m - 256) // 2 for m in n]; v = v[o[0]:o[0] + 256, o[1]:o[1] + 256, o[2]:o[2] + 256]
    f = gaussian_filter(v.astype(np.float32), 1.5 * 9.6 / um); z = uniform_filter((v == 0).astype(np.float32), 9) > .5; a, p = C.levels(np.bincount(np.rint(f[~z]).astype(int), minlength=256)); m = (f > (a + p) / 2) & ~z
    lo = np.median(v[~m & ~z]) if (~m & ~z).sum() > 2000 else np.percentile(v[~z], 1); hi = np.percentile(v[m], 90); D = Dirs(v.astype(np.float32)); dr = lambda x: D(x)[0]; rng = np.random.default_rng(1); S = 256; sh = uniform_filter(m.astype(np.float32), int(round(430 / um)) | 1)
    c = np.argwhere(m[20:-20, 20:-20, 20:-20]) + 20.; c = c[rng.permutation(len(c))[:6 * N]]; u = rng.standard_normal((len(c), 3)); P, NN = [c], [dr(c)]; x = c
    for _ in range(20): k = NN[-1]; u = u - (u * k).sum(1, keepdims=True) * k; u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-6); x = x + 6 * 9.6 / um * u; P.append(x); NN.append(dr(np.clip(x, 0, S - 1)))
    P, NN = np.stack(P, 1), np.stack(NN, 1); ok = ((P >= 18) & (P <= S - 19)).all((1, 2)); i = np.flatnonzero(ok); inm = map_coordinates(m.astype(np.float32), P[i].reshape(-1, 3).T, order=0).reshape(len(i), 21).mean(1); i = i[inm > .8][:N]
    if len(i) < 20: return g, b, np.zeros((0, 2))
    off = np.arange(-1.1, 1.11, .1) * SP * 9.6 / um; w = map_coordinates(v, np.clip(P[i][:, :, None] + off[None, None, :, None] * NN[i][:, :, None], 0, S - 1).reshape(-1, 3).T, order=1).reshape(len(i), 21, len(off)); w = (w - lo) / (hi - lo); o = off * um / 9.6
    side = np.stack([w[:, :, o < -.3 * SP].min(2), w[:, :, o > .3 * SP].min(2)], 2).max(2).mean(1); s = map_coordinates(sh, P[i][:, 10].T, order=1); return g, b, np.stack([side, s], 1)
if __name__ == "__main__":
    J = [(a.split("=")[0], b) for a in A for g in a.split("=", 1)[1].split(",") for b in (open(g[1:]).read().split() if g[0] == "@" else sorted(glob.glob(g)))]; out = C.left_out(); J = [j for j in J if os.path.basename(j[1]) not in out]
    with Pool(NP) as p: R = p.map(one, J, 1)
    for g in dict.fromkeys(j[0] for j in J):
        X = [x for k, b, x in R if k == g and len(x)]; F = np.array([[(np.digitize(x[:, 0], EDGE) == f).mean() for f in range(5)] for x in X]); s = np.array([x[:, 0][x[:, 1] > .95].mean() if (x[:, 1] > .95).sum() > 10 else np.nan for x in X]); al = np.concatenate(X); so = al[al[:, 1] > .95, 0]
        print(f"{g:9s} {len(X)} boxes: share by fifths, %: " + " ".join(f"{100 * x:.0f}" for x in F.mean(0)) + f"; over .47: {100 * F[:, 3:].sum(1).mean():.0f} +- {100 * F[:, 3:].sum(1).std() / len(X) ** .5:.0f}; boxes with none over .47: {(F[:, 3:].sum(1) < .02).sum()}; middle grey {np.median(al[:, 0]):.2f}; in places over 95 % papyrus ({100 * (al[:, 1] > .95).mean():.0f} % of ways) middle " + (f"{np.median(so):.2f}" if len(so) > 30 else "-"))
