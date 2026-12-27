"""shades.py OUT.tsv NAME=BOX,BOX,.. ..   broad shades across solid papyrus, by the picture alone: how strong they are, and how far each goes on along its sheet. shades.py say OUT.tsv ..: the table again
WSM v3 follows real solid ground as well when the picture is smoothed by 14 um across the sheets and by 56 um along them, and no longer at 28 um across: what it holds on to are shades of 30 to 100 um, not thin lines.
A place is solid where papyrus (over half way between air's grey and papyrus's, after a blur of 14 um) fills over .9 (`full`) or .8 to .9 (`near`) of a cube of .43 mm. Greys as shares of papyrus less air, averaged in the sheet over a disc (sigma 56 um):
 30-60, 60-120, 120-240   rms of the profile across the sheets in waves of that many um
 on .15 .. 1.15           the profile, 230 um to either side, less its mean over 290 um and blurred by 14 um, against the one that far along the sheet, mm, both ways: the best correlation over small shifts, 0: as another place of the box, 1: the same
 broad .15 ..             the same of what is left after a blur of 28 um
NAMEs of real scans: one a scan; ours: one a roll. NP: processes"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import boxes
import os, sys, zlib, numpy as np
from scipy import ndimage as nd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import critic as C
FAR, PLACES, KINDS = (.15, .3, .6, 1.15), 160, ("full", "near")
HEAD = ["b30", "b60", "b120"] + [f"on{s}" for s in FAR] + [f"broad{s}" for s in FAR]
def one(a):
    nm, d = a; np.seterr(all="ignore"); t = boxes.head(d); n = tuple(int(x) for x in t["n"]); um = float(t["um"][0]); v = np.fromfile(d + "/ct.u8", "u1").reshape(n); bad = nd.binary_dilation(v == 0, iterations=2) if (v == 0).mean() > 1e-4 else v == 0
    v = v.astype("f4"); f = nd.gaussian_filter(v, 14.4 / um); air, pap = C.levels(np.bincount(np.rint(f[~bad]).astype(int), minlength=256)); share = nd.uniform_filter((f > (air + pap) / 2).astype("f4"), int(430 / um) | 1); v = (v - air) / (pap - air); g = np.gradient(nd.gaussian_filter(v, 14.4 / um)); L = {(i, j): nd.gaussian_filter(nd.uniform_filter(g[i] * g[j], 2)[::2, ::2, ::2], 38 / um) for i in range(3) for j in range(i, 3)}; del g, f
    S = np.array(n); rng = np.random.default_rng([1, zlib.crc32(os.path.basename(d).encode())]); H = 300 / um; T = np.arange(-int(H), int(H) + 1.); r = np.array([-2, -1, 0, 1, 2.]) * 56 / um; W = np.exp(-.5 * (r * um / 56) ** 2); W = W[:, None] * W; W /= W.sum(); most = 9
    def nrm(p):
        q = np.clip((p / 2).round().astype(int), 0, (S + 1) // 2 - 1); A = np.zeros((len(p), 3, 3))
        for (i, j), x in L.items(): A[:, i, j] = A[:, j, i] = x[tuple(q.T)]
        w, E = np.linalg.eigh(A); return E[:, :, 2], (w[:, 2] - w[:, 1]) / (w.sum(1) + 1e-9)
    unit = lambda x: x / (np.linalg.norm(x, axis=1)[:, None] + 1e-9)
    def prof(p, N, z, more=0):
        k = np.arange(T[0] - more, T[-1] + more + 1); u = np.cross(N, z); q = p[:, None, None, None] + k[None, :, None, None, None] * N[:, None, None, None] + r[None, None, :, None, None] * z[:, None, None, None] + r[None, None, None, :, None] * u[:, None, None, None]
        return (nd.map_coordinates(v, q.reshape(-1, 3).T, order=1, cval=np.nan).reshape(q.shape[:-1]) * W).sum((2, 3))
    band = lambda x, a, b: nd.gaussian_filter1d(x, .187 * a / um, axis=1) - nd.gaussian_filter1d(x, .187 * b / um, axis=1)   # waves of a to b um, by half at the ends
    def look(x, blur): x = nd.gaussian_filter1d(x, blur / um, axis=1); return x - nd.uniform_filter1d(x, int(290 / um), axis=1)
    c0 = int(T[-1] - 230 / um); out = []
    def best(a, b, m):   # b is longer by `most` on either side
        a = a[:, c0:-c0]; a = unit(a - a.mean(1)[:, None]); k = a.shape[1]; o = np.full(len(a), -1.)
        for s in range(-m, m + 1): e = b[:, most + c0 + s:][:, :k]; o = np.maximum(o, (a * unit(e - e.mean(1)[:, None])).sum(1))
        return o
    for lo, hi in ((.9, 1.01), (.8, .9)):
        e = int(H) + 4; I = np.stack(np.nonzero((share[e:-e:3, e:-e:3, e:-e:3] >= lo) & (share[e:-e:3, e:-e:3, e:-e:3] < hi) & ~bad[e:-e:3, e:-e:3, e:-e:3]), 1) * 3. + e
        if len(I) < 200: out.append(None); continue
        p = I[rng.choice(len(I), min(len(I), 1500), replace=False)]; N, pl = nrm(p); z = np.zeros_like(N); z[:, 0] = 1; z -= (z * N).sum(1)[:, None] * N; ok = (pl > .1) & (np.linalg.norm(z, axis=1) > .5); p, N, z = p[ok][:PLACES], N[ok][:PLACES], unit(z[ok][:PLACES]); a = prof(p, N, z); ok = np.isfinite(a).all(1); p, N, z, a = p[ok], N[ok], z[ok], a[ok]
        if len(p) < 30: out.append(None); continue
        row = [float(np.sqrt(np.median((band(a, *b)[:, 4:-4] ** 2).mean(1)))) for b in ((30, 60), (60, 120), (120, 240))]; al = {b: look(a, b) for b in (14., 28.)}; got = {}
        for way in (0, 1):
            for sg in (-1, 1):
                q, M, y = p.copy(), N.copy(), z.copy(); went = 0
                for s in FAR:
                    while went < s * 1000 / um - 2:
                        h = min(5., s * 1000 / um - went); w = y if way == 0 else np.cross(M, y); q = q + sg * h * w; went += h; M2, _ = nrm(q); M2 *= np.sign((M2 * M).sum(1))[:, None]; M = M2; y = unit(y - (y * M).sum(1)[:, None] * M)
                    b = prof(q, M, y, most); ok = np.isfinite(b).all(1) & (nd.map_coordinates(share, q.T, order=0, cval=0) >= lo)
                    if ok.sum() < 12: continue
                    m = min(most, int(round((20 + 60 * s) / um))); i = np.flatnonzero(ok); j = rng.permutation(i)
                    for bl in (14., 28.): c = look(b, bl); o = got.setdefault((s, bl), [[], []]); o[0] += list(best(al[bl][i], c[i], m)); o[1] += list(best(al[bl][i], c[j], m))
        for bl in (14., 28.):
            for s in FAR: x = got.get((s, bl)); row.append(float((np.mean(x[0]) - np.mean(x[1])) / (1 - np.mean(x[1]))) if x and len(x[0]) >= 30 else np.nan)
        out.append([len(p)] + row)
    return nm, d, out
def say(F):
    R = {}
    for f in F:
        for l in open(f).read().splitlines()[1:]: l = l.split("\t"); R.setdefault((l[2], l[0]), []).append([float(x) for x in l[4:]])
    print(f"{'':34}{'boxes':>6} " + " ".join(f"{h:>7}" for h in HEAD))
    real = lambda n: n[:5] == "PHerc" or n == "real"
    for k in KINDS:
        M = {n: np.nanmean(np.array(x), 0) for (kk, n), x in R.items() if kk == k}; print(f"{k}: papyrus " + ("over .9" if k == "full" else ".8 to .9"))
        X = np.array([m for n, m in M.items() if real(n)])
        if len(X):
            for w, p in (("a sixth of the real scans below", 16.7), ("real, middle", 50), ("a sixth above", 83.3)): print(f"  {w:32}{sum(len(x) for (kk, n), x in R.items() if kk == k and real(n)):6d} " + " ".join(f"{y:7.3f}" for y in np.nanpercentile(X, p, axis=0)))
        for n, m in M.items():
            if not real(n): print(f"  {n:32}{len(R[k, n]):6d} " + " ".join(f"{y:7.3f}" for y in m))
if __name__ == "__main__":
    if len(sys.argv) < 3: sys.exit(__doc__)
    if sys.argv[1] == "say": say(sys.argv[2:]); sys.exit()
    import warnings; warnings.simplefilter("ignore"); J = [(x.split("=", 1)[0], d) for x in sys.argv[2:] for d in x.split("=", 1)[1].split(",") if d]
    with Pool(int(os.environ.get("NP", "4"))) as P, open(sys.argv[1], "w", newline="\n") as F:
        F.write("\t".join(["scan", "box", "kind", "places"] + HEAD) + "\n")
        for nm, d, o in P.imap_unordered(one, J):
            for k, x in zip(KINDS, o):
                if x: F.write("\t".join([nm, os.path.basename(d), k] + [f"{y:.4g}" for y in x]) + "\n"); F.flush()
    say([sys.argv[1]])
