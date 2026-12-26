"""likeness.py --real DIR.. --made DIR.. [--only SCAN,..]     can drawn boxes be told from real ones, and by what? With a ceiling: how surely real scans are told from each other, by the same test
A box's scan is its folder's name up to _r1, _r2 ..; drawn boxes are named after the scan whose style they have. Judged in pieces of 32^3 by a linear classifier on simple figures (paintcheck.py's), in six views:
    as it is       the picture
    shapes         smoothed by 1.5 voxels, each box brought to air 0 and papyrus 1 by its own two levels and cut hard between them: greys, noise and grain are gone, where papyrus is and where not is left
    grain          pieces of 12^3 all inside papyrus, less their smoothed picture, over papyrus less air: no edges, no gaps
    greys          the same pieces' smoothed picture: slow changes of grey inside papyrus
    clean air      pieces of 12^3 with nothing but air in them: the scanner's noise and dust. Crumbs in the gaps do not count here, a piece with one in it is not taken
    edge           places on the skin of papyrus that has open air .1 mm off: what lies from .03 mm inside to .1 mm outside, on discs of .08 mm along the skin: crumbs, torn skins, fibres that stand off, how sharp the edge is
and in two ways, .5: not told apart, 1: always.
    all            all real against all drawn; a scan's boxes, real and drawn, are left out together, a tenth of the scans at a time. Ceiling: real scrolls parted into two halves by chance, 8 times
    scan by scan   the boxes of one scan against those drawn in its style; one box of each left out in turn. Ceiling: one real scan against another, 60 pairs of different scrolls
Then the figures that tell most, each alone: AUC over .5 means larger in drawn boxes."""
import os, sys, re, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paintcheck as P, measure as M
from critic import left_out
from multiprocessing import Pool
from scipy import ndimage as nd
VIEWS = ("as it is", "shapes", "grain", "greys", "clean air", "edge"); H = np.hanning(14)[1:-1]; H3 = H[:, None, None] * H[None, :, None] * H[None, None]; K = np.sqrt(np.fft.fftfreq(12)[:, None, None] ** 2 + np.fft.fftfreq(12)[None, :, None] ** 2 + np.fft.rfftfreq(12)[None, None] ** 2)
B12 = (0, .13, .22, .31, .41, .6); BIG = ["mean", "log sd", *[f"grey {q} %" for q in (2, 10, 25, 50, 75, 90, 98)], "step z", "step y", "step x", "rest over 5 voxels", *[f"power {a}-{b}" for a, b in zip(P.BND, P.BND[1:])], *[f"power ratio at {b}" for b in P.BND[1:-1]], "skew", "tails"]
SMALL = ["mean", "log sd", *[f"grey {q} %" for q in (2, 10, 50, 90, 98)], "step z", "step y", "step x", *[f"power {a}-{b}" for a, b in zip(B12, B12[1:])], *[f"power ratio at {b}" for b in B12[1:-1]], "skew", "tails"]
DEEP = np.arange(-3, 12); EDGE = [f"{w} {k:+d}" for w in ("mean", "sd", "share of papyrus") for k in DEEP]   # voxels of some 9 um off the skin
def small(v):
    s = v.std() + 1e-4; w = v - v.mean(); F = abs(np.fft.rfftn(w * H3)) ** 2; e = [np.log(F[(K >= a) & (K < b)].mean() + 1e-9) for a, b in zip(B12, B12[1:])]
    return [v.mean(), np.log(s), *(np.percentile(w, [2, 10, 50, 90, 98]) / s), *[np.log(abs(np.diff(v, axis=i)).mean() + 1e-5) for i in range(3)], *e, *[a - b for a, b in zip(e, e[1:])], (w ** 3).mean() / s ** 3, (w ** 4).mean() / s ** 4]
def one(d):
    v, um = M.boxof(d); v = np.asarray(v).astype(np.float32); rng = np.random.default_rng(1); n = np.array(v.shape); T = M.otsu(np.bincount(v[v > 0].ravel()[::7].astype(np.uint8), minlength=256)); w = v[::3, ::3, ::3]; pap, air = np.median(w[w >= T]), np.median(w[(w < T) & (w > 0)]) if ((w < T) & (w > 0)).any() else 0
    s = nd.gaussian_filter(v, 1.5); r = (v - s) / (pap - air); x = np.clip(((s - air) / (pap - air) - .5) * 3 + .5, 0, 1); g = (s - air) / (pap - air); R = {k: [] for k in VIEWS}
    for _ in range(150):
        o = rng.integers(8, n - 40); c = tuple(slice(a, a + 32) for a in o); R["as it is"].append(P.figs(v[c])); y = x[c]; R["shapes"].append(P.figs(y * 100 + 1e-3 * rng.standard_normal(y.shape)) if 0 < y.mean() < 1 else P.figs(100 * y + 1e-3 * rng.standard_normal(y.shape)))
    for lo, hi, names in ((.7, 9, ("grain", "greys")), (-9, .22, ("clean air",))):   # whole pieces inside papyrus, or inside air; masked ground (0) is none
        ok = (nd.uniform_filter(((g > lo) & (g < hi) & (s > 1)).astype(np.float32), 12) > .97); q = np.argwhere(ok[14:-14, 14:-14, 14:-14][::3, ::3, ::3]) * 3 + 14
        for a in q[rng.permutation(len(q))[:150]]:
            c = tuple(slice(k - 6, k + 6) for k in a)
            for nm in names: R[nm].append(small((r if nm != "greys" else g)[c]))
    g1 = nd.gaussian_filter(v, .7); g1 = (g1 - air) / (pap - air); q = np.argwhere((abs(g[16:-16, 16:-16, 16:-16] - .5) < .08) & (s[16:-16, 16:-16, 16:-16] > 1)) + 16; q = q[rng.permutation(len(q))[:3000]].astype(np.float64); f = 9 / (um if um > 5 else 9)   # the skin; at 2.4 um in voxels, not in mm
    if len(q):
        N = -np.stack([(nd.map_coordinates(g, (q + e).T, order=1) - nd.map_coordinates(g, (q - e).T, order=1)) for e in np.eye(3)], 1); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
        far = np.stack([nd.map_coordinates(g, (q + k * f * N).T, order=1) for k in (9, 11, 13)]); q, N = q[far.max(0) < .3], N[far.max(0) < .3]; q, N = q[:150], N[:150]
        if len(q):
            a = np.where(abs(N[:, :1]) < .8, [[1., 0, 0]], [[0, 1., 0]]); U = np.cross(N, a); U /= np.linalg.norm(U, axis=1, keepdims=True); V = np.cross(N, U); k = np.arange(-4, 5); A = np.stack(np.meshgrid(DEEP, k, k, indexing="ij"), -1).reshape(-1, 3) * f
            Z = nd.map_coordinates(g1, (q[:, None] + A[None, :, :1] * N[:, None] + A[None, :, 1:2] * U[:, None] + A[None, :, 2:] * V[:, None]).reshape(-1, 3).T, order=1).reshape(len(q), len(DEEP), -1); R["edge"] = np.concatenate([Z.mean(2), Z.std(2), (Z > .5).mean(2)], 1)
    return d, {k: np.array(a, np.float32) for k, a in R.items()}
def train(X, y):
    m, sd = X.mean(0), X.std(0) + 1e-9; Z = np.c_[np.clip((X - m) / sd, -5, 5), np.ones(len(X))]; w = np.zeros(Z.shape[1]); p = np.where(y, .5 / max(y.mean(), 1e-6), .5 / max((~y).mean(), 1e-6))
    for _ in range(12): q = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30))); w += np.linalg.solve((Z * (p * q * (1 - q))[:, None]).T @ Z + 5 * np.eye(len(w)), Z.T @ (p * (y - q)) - 5 * w)
    return lambda A: np.c_[np.clip((A - m) / sd, -5, 5), np.ones(len(A))] @ w
def told(F, y, fold):   # F: figures a box; y: kind a box; fold: which boxes are left out together
    X = np.concatenate(F); Y = np.concatenate([np.full(len(f), k) for f, k in zip(F, y)]); G = np.concatenate([np.full(len(f), k) for f, k in zip(F, fold)]); s = np.full(len(Y), np.nan)
    for k in np.unique(G):
        te = G == k; tr = ~te
        if len(set(Y[tr])) == 2: s[te] = train(X[tr], Y[tr])(X[te])
    ok = np.isfinite(s); return P.auc(s[ok], Y[ok]) if len(set(Y[ok])) == 2 else np.nan
def main():
    a = sys.argv[1:]; only = P.arg(a, "--only")
    if "--real" not in a or "--made" not in a: sys.exit(__doc__)
    i = a.index("--made"); real, made = a[1:i], a[i + 1:]; scan = lambda d: re.sub(r"_r\d+$", "", os.path.basename(d.rstrip("/"))); scroll = lambda s: re.match(r"[A-Za-z]+\d*[A-Za-z]?", s)[0]
    real = [d for d in real if os.path.basename(d.rstrip("/")) not in left_out()]   # those with the holder in them
    if only: real, made = ([d for d in L if any(o in d for o in only.split(","))] for L in (real, made))
    with Pool(int(os.environ.get("NP", 8))) as p: D = dict(p.imap(one, real + made))
    S = sorted({scan(d) for d in real}); num = {s: k for k, s in enumerate(S)}; rng = np.random.default_rng(4); print(f"{len(real)} real boxes of {len(S)} scans, {len(made)} drawn ones in {len({scan(d) for d in made})} styles")
    for v in VIEWS:
        F = {d: D[d][v] for d in real + made if len(D[d][v]) >= 20}; r, m = [d for d in real if d in F], [d for d in made if d in F]
        if len(r) < 4 or len(m) < 4: print(f"{v:9s} too few pieces"); continue
        every = told([F[d] for d in r + m], np.array([False] * len(r) + [True] * len(m)), [num.get(scan(d), 99) % 10 for d in r + m]); T = []
        for _ in range(8):
            half = dict(zip(sorted({scroll(s) for s in S}), rng.permutation(len({scroll(s) for s in S})) % 2)); y = np.array([bool(half[scroll(scan(d))]) for d in r]); T.append(told([F[d] for d in r], y, [num[scan(d)] % 10 for d in r]))
        B = lambda L, s: [d for d in L if scan(d) == s]; pair = lambda A, C: told([F[d] for d in A + C], np.array([False] * len(A) + [True] * len(C)), list(range(len(A))) + list(range(len(C)))); one_ = {s: pair(B(r, s), B(m, s)) for s in S if len(B(r, s)) > 1 and len(B(m, s)) > 1}; two = []
        for _ in range(400):
            s, t = rng.choice(len(S), 2, replace=False); s, t = S[s], S[t]
            if scroll(s) != scroll(t) and len(B(r, s)) > 1 and len(B(r, t)) > 1: two.append(pair(B(r, s), B(r, t)))
            if len(two) == 60: break
        q = lambda x: "/".join(f"{z:.3f}" for z in np.nanpercentile(x, [10, 50, 90])) if len(x) else "-"
        print(f"{v:9s} all: {every:.3f} (real halves {q(T)});  scan by scan 10/50/90 %: {q(list(one_.values()))} (one real scan against another {q(two)})")
        X, Y = np.concatenate([F[d] for d in r]), np.concatenate([F[d] for d in m]); nm = {len(BIG): BIG, len(SMALL): SMALL, len(EDGE): EDGE}[X.shape[1]]; A = [P.auc(np.r_[X[:, j], Y[:, j]], np.r_[np.zeros(len(X), bool), np.ones(len(Y), bool)]) for j in range(X.shape[1])]; o = np.argsort(-abs(np.array(A) - .5))[:6]
        print("          " + "; ".join(f"{nm[j]} {A[j]:.2f} (real {np.median(X[:, j]):.2f}, drawn {np.median(Y[:, j]):.2f})" for j in o), flush=True)
if __name__ == "__main__": main()
