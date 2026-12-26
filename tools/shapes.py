"""shapes.py: what the shapes at a place of a box are like, measured without a net, real beside ours (docs/critic.md)
shapes.py measure RUN OUT.tsv [--per 40] [--mm .43] [--at .1,1.01]     RUN: a critic's run with maps: `per` places a box, at each the critic's answer and what is measured in a cube of --mm. --at: only places with that share of papyrus. --places FILE: only those of critic.py worst
shapes.py boxes OUT.tsv --real DIR .. --made DIR .. [--per 40] [--mm .43] [--at .95,1.01]     the same with no critic at hand (its answer is then 0 everywhere); one side alone will do: the real one needs measuring only once, weigh REAL.tsv OURS.tsv takes both.
                                                  Air and papyrus are those of the scan's real boxes, for ours too; ours alone: give them, --levels FILE, a line a scan: SCAN AIR PAPYRUS
shapes.py weigh OUT.tsv [OUT2.tsv ..] [--at .95,1.01]                   each measure alone: how well it tells ours from real (AUC, error with scans drawn anew), which way, and how closely the critic's answer follows it; then all together, scrolls kept apart
shapes.py why OUT.tsv PLACES.tsv [PLACESOUT.tsv]        PLACES: from critic.py worst: for each place the measures that stand farthest from what is ordinary for the other kind. PLACESOUT: measured with --places
The first thirteen are read from the picture reduced as the painter's R does it (s 1.5, k 3) and cut at half way: papyrus or air. on_, skew, beat: from the reduced picture less its wide blur; pic_: from the picture itself, for places without air; spread, low, high, fine: its greys, on the box's own scale from air to papyrus; one_way .. fib_4: what is seen from the flat side."""
import os, sys, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")   # one process a box
import numpy as np
from scipy import ndimage as nd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import critic as C
NAMES = {"thick": "sheets' thickness, um", "thick_var": "how much it varies (sd of its logarithm)", "gap": "gaps' width, um", "gap_var": "how much it varies", "pitch": "from sheet to sheet, um", "pitch_var": "how uneven that is",
         "flat": "how parallel all sheets lie, 0..1", "bend": "how much the sheets' direction turns, degrees", "slits": "air in slits under .05 mm wide, share", "holes": "closed holes a mm3", "bridges": "contacts and loops a mm3 (minus the Euler number)",
         "strands": "papyrus thinner than .05 mm, share", "ends": "faces that stand across the sheets: ends, breaks, share",
         "on_1": "reduced: how alike .1 mm on along the sheet, 0..1", "on_2": "the same .2 mm on", "on_4": "the same .4 mm on", "skew": "reduced: lines bright (up) or dark (down)", "beat": "reduced: how regularly it repeats from sheet to sheet",
         "pic_on_1": "picture as it is: how alike .1 mm on", "pic_on_2": "the same .2 mm on", "pic_on_4": "the same .4 mm on", "pic_skew": "picture: lines bright (up) or dark (down)", "pic_beat": "picture: how regularly it repeats",
         "spread": "greys inside the place: from the 10th to the 90th of a hundred, air to papyrus = 1", "low": "the darkest 2nd of a hundred, below the middle grey", "high": "the brightest 2nd, above the middle grey", "fine": "share of the greys' spread that is finer than .04 mm",
         "one_way": "in the sheet's plane: fibres all one way, 0..1", "cross": "in the sheet's plane: two ways at right angles, 0..1", "fib_2": "how alike .2 mm on along the best direction in the plane, over all directions' mean", "fib_4": "the same .4 mm on"}
def reduced(v, air, pap, um):
    a = np.clip((v.astype(np.float32) - air) / (pap - air), -.3, 1.5); a = nd.gaussian_filter(a, .8 * 9.6 / um); a = .5 + .5 / np.tanh(1.5) * np.tanh(3 * (a - .5)); return nd.gaussian_filter(a, 1.5 * 9.6 / um)
def runs_of(b):   # lengths of the whole runs of 1 and 0 along each row, and the distances between middles of neighbouring runs of 1
    P, G, D = [], [], []
    for r in b:
        e = np.flatnonzero(np.diff(r)) + 1
        if len(e) < 2: continue
        l = np.diff(e); on = r[e[:-1]] > 0; P += list(l[on]); G += list(l[~on]); m = ((e[:-1] + e[1:]) / 2)[on]; D += list(np.diff(m))
    return P, G, D
BALL = nd.iterate_structure(nd.generate_binary_structure(3, 1), 2)
def euler(p):   # of the cubes of voxels: corners - edges + faces - cubes
    q = np.pad(p, 1); hi = lambda x, a: np.take(x, range(1, x.shape[a]), a); lo = lambda x, a: np.take(x, range(x.shape[a] - 1), a); j = lambda x, a: hi(x, a) | lo(x, a)
    f = sum(int(j(q, a).sum()) for a in range(3)); e = sum(int(j(j(q, a), b).sum()) for a, b in ((0, 1), (0, 2), (1, 2))); return int(j(j(j(q, 0), 1), 2).sum()) - e + f - int(q.sum())
def lines(F, U, c, h, um, g, n):   # of a picture F with the sheets' normals U: how alike it is .1, .2 and .4 mm on along the sheets; the skew of its lines (up: bright lines, down: dark ones); how strongly it repeats from sheet to sheet
    N3 = np.array(n); at = lambda X: tuple(np.clip(np.rint(X).astype(int), 0, N3 - 1).T); p0 = c + g.uniform(-h, h, (600, 3)); f0 = F[at(p0)]; u = U(p0); d = g.normal(size=p0.shape); d -= (d * u).sum(1)[:, None] * u; d /= np.linalg.norm(d, axis=1)[:, None]; p = p0.copy(); O = []; step = 48 / um; ok = np.ones(len(p), bool)
    for k in range(1, 9):   # a walk of 48 um a step that stays in its layer
        p = p + d * step; ok &= ((p >= 0) & (p < N3)).all(1); u = U(p); d -= (d * u).sum(1)[:, None] * u; d /= np.maximum(np.linalg.norm(d, axis=1)[:, None], 1e-6)
        if k in (2, 4, 8): f = F[at(p)]; O.append(float(np.corrcoef(f0[ok], f[ok])[0, 1]) if ok.sum() > 100 else np.nan)
    z = np.arange(-1.5 * h, 1.5 * h + 1); q = p0[:160]; L = F[at((q[:, None] + z[None, :, None] * U(q)[:, None]).reshape(-1, 3))].reshape(len(q), -1); L = L - L.mean(1)[:, None]; A = np.array([(L[:, :L.shape[1] - k] * L[:, k:]).mean() for k in range(int(400 / um))]); A = A / max(A[0], 1e-9); k = int(np.argmax(A < 0)) if (A < 0).any() else len(A) - 1
    f = f0 - f0.mean(); return O + [float((f ** 3).mean() / max(f.std(), 1e-9) ** 3), float(A[k:].max())]
def greys(a, f): q = np.percentile(a[::2, ::2, ::2], [2, 10, 50, 90, 98]); return [float(q[3] - q[1]), float(q[2] - q[0]), float(q[4] - q[2]), float(f.var() / max(a.var(), 1e-9))]
def weave(F, T2, c, h, um, g, nm, G2):   # the picture in the sheets' plane. T2: structure tensor, G2: gradient, both at half the resolution
    lo = np.maximum((c - h) // 2, 0); w = tuple(slice(a, a + h) for a in lo); m = np.stack([x[w].ravel() for x in T2]); u = np.linalg.eigh(np.stack([m[[0, 3, 4]], m[[3, 1, 5]], m[[4, 5, 2]]]).transpose(2, 0, 1))[1][:, :, 2]; u *= np.where(u @ nm < 0, -1, 1)[:, None]
    e = np.eye(3)[np.argmin(abs(nm))]; frame = lambda u: (lambda a: (a, np.cross(u, a)))((lambda a: a / np.maximum(np.linalg.norm(a, axis=1)[:, None], 1e-6))(e - (u @ e)[:, None] * u))
    a, b = frame(u); q = np.stack([x[w].ravel() for x in G2], 1); v = (q * a).sum(1) + 1j * (q * b).sum(1); p = np.maximum((abs(v) ** 2).sum(), 1e-9); O = [float(abs((v ** 2).sum()) / p), float(abs((v ** 4 / np.maximum(abs(v) ** 2, 1e-9)).sum()) / p)]
    N3 = np.array(F.shape); at = lambda X: tuple(np.clip(np.rint(X).astype(int), 0, N3 - 1).T); X = c + g.uniform(-h, h, (1200, 3)); J = np.clip(np.rint((X - lo * 2) / 2).astype(int), 0, h - 1); k = J[:, 0] * h * h + J[:, 1] * h + J[:, 2]; A, B, f = a[k], b[k], F[at(X)]
    for L in (200, 400):
        R = []
        for t in np.arange(12) * np.pi / 12: Y = X + (np.cos(t) * A + np.sin(t) * B) * L / um; ok = ((Y >= 0) & (Y < N3)).all(1); R.append(np.corrcoef(f[ok], F[at(Y)][ok])[0, 1] if ok.sum() > 200 else np.nan)
        O.append(float(np.max(R) - np.mean(R)))
    return O
def half(a): a = a[:a.shape[0] // 2 * 2, :a.shape[1] // 2 * 2, :a.shape[2] // 2 * 2]; a = a[::2] + a[1::2]; a = a[:, ::2] + a[:, 1::2]; return (a[:, :, ::2] + a[:, :, 1::2]) / 8
def box(q):
    d, per, mm, seed = q; t = {l.split()[0]: l.split()[1:] for l in open(d["box"] + "/box.txt") if l.strip()}; n0 = np.array([int(v) for v in t["n"]]); um = float(t["um"][0]); h = int(round(mm * 500 / um)); g = np.random.default_rng(seed); O = []; np.seterr(all="ignore")
    P = np.argwhere(np.isfinite(d["m"])); c0 = np.rint((d["first"] + d["step"] * P) / um).astype(int); ok = ((c0 >= h) & (c0 + h < n0)).all(1) if len(P) else []; P, c0 = P[ok], c0[ok]
    if not len(P): return O
    side = np.minimum(n0, max(240, int(4.2 * h)) if per else int(3.6 * h)); V0 = np.memmap(d["box"] + "/ct.u8", np.uint8, "r", shape=tuple(n0)); todo = [None] if per else range(len(P))
    for one in todo:   # a piece of the box round one of its places; all the places asked for lie in it
        o0 = np.clip(c0[g.integers(len(c0)) if one is None else one] - side // 2, 0, n0 - side); C1 = c0 - o0; k = np.flatnonzero(((C1 >= h) & (C1 + h < side)).all(1)); k = g.permutation(k)[:per] if one is None else [one]; n = tuple(side); N3 = np.array(n); v = np.array(V0[tuple(slice(a, a + b) for a, b in zip(o0, side))]); a_, p_ = d["grey"]
        R = reduced(v, a_, p_, um); B = R > .5; G = [nd.sobel(R, a) for a in range(3)]; W = nd.gaussian_filter((v.astype(np.float32) - a_) / (p_ - a_), .8 * 9.6 / um); g1 = [nd.sobel(W, a) for a in range(3)]; T = np.stack([nd.gaussian_filter(half(g1[a] * g1[b]), 2 * 9.6 / um) for a, b in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))]); N2 = np.array(T.shape[1:]); G2 = [half(x) for x in g1]
        def U(X): J = np.clip(np.rint(X).astype(int) // 2, 0, N2 - 1).T; m = T[:, J[0], J[1], J[2]]; return np.linalg.eigh(np.stack([m[[0, 3, 4]], m[[3, 1, 5]], m[[4, 5, 2]]]).transpose(2, 0, 1))[1][:, :, 2]
        FW = W - nd.gaussian_filter(W, 4 * 9.6 / um); FR = R - nd.gaussian_filter(R, 6 * 9.6 / um); W2 = W - nd.gaussian_filter(W, 2 * 9.6 / um)
        for i, c in zip(P[k], C1[k]):
            w = tuple(slice(x - h, x + h + 1) for x in c); b = B[w]; g3 = np.stack([x[w].ravel()[::3] for x in G]); l, E = np.linalg.eigh(g3 @ g3.T); nm = E[:, 2]; flat = (l[2] - l[1]) / max(l.sum(), 1e-9); m = np.linalg.norm(g3, axis=0); st = m > np.percentile(m, 60); cosn = abs(nm @ g3[:, st]) / np.maximum(m[st], 1e-9) if st.any() else np.full(1, np.nan); N = []
            for o in np.ndindex(2, 2, 2):   # the sheets' normal in each eighth of the cube
                u = tuple(slice(x * h, x * h + h + 1) for x in o); q3 = np.stack([X[w][u].ravel()[::3] for X in G]); N.append((np.linalg.eigh(q3 @ q3.T)[1][:, 2], (np.array(o) - .5) * h))
            bend = np.degrees(np.arccos(np.clip(np.mean([abs(a @ nm) for a, _ in N]), 0, 1))); rows = []; z = np.arange(-1.5 * h, 1.5 * h + 1)
            for a, o in N:   # lines along each eighth's own normal, half as long again as the cube
                X = (c + o + g.uniform(-h / 2, h / 2, (8, 3)))[:, None] + z[None, :, None] * a; J = np.rint(X).astype(int); inside = ((J >= 0) & (J < N3)).all(2); J = np.clip(J, 0, N3 - 1); r = B[J[..., 0], J[..., 1], J[..., 2]].astype(int); rows += [x[y] for x, y in zip(r, inside) if y.sum() > h]
            pr, gr, dr = runs_of(rows); med = lambda x: float(np.median(x) * um) if len(x) >= 5 else np.nan; var = lambda x: float(np.std(np.log(np.maximum(x, 1)))) if len(x) >= 5 else np.nan
            e = np.pad(b, 3, mode="edge"); cut = (slice(3, -3),) * 3; cl = nd.binary_closing(e, BALL)[cut]; op = nd.binary_opening(e, BALL)[cut]; vol = b.size * um ** 3 / 1e9; la, na = nd.label(~b); out = np.unique(np.concatenate([np.take(la, x, a).ravel() for a in range(3) for x in (0, -1)])); big = np.bincount(la.ravel(), minlength=na + 1) >= 4; big[0] = False; big[out] = False; pap = max(int(b.sum()), 1)
            O.append([d["name"], d["kind"], *(int(x) for x in c + o0), float(d["m"][tuple(i)]), float(d["s"][tuple(i)]), med(pr), var(pr), med(gr), var(gr), med(dr), var(dr), float(flat), float(bend), float((cl & ~b).sum() / pap), int(big.sum()) / vol, -euler(b) / vol, float((b & ~op).sum() / pap), float((cosn < .5).mean()), *lines(FR, U, c, h, um, g, n), *lines(FW, U, c, h, um, g, n), *greys(W[w], W2[w]), *weave(FW, T, c, h, um, g, nm, G2)])
    return O
def load(p): L = [l.rstrip("\n").split("\t") for l in open(p)][1:]; return [l[0] for l in L], np.array([[float(x) for x in l[1:]] for l in L])
EDGE = np.r_[np.arange(0, .951, .05), .97, .99, .999]
def even(y, s):   # weights: both kinds alike at every share of papyrus
    k = np.clip(np.searchsorted(EDGE, s, "right") - 1, 0, len(EDGE) - 1); a, b = (np.bincount(k[y == q], minlength=len(EDGE)) / max((y == q).sum(), 1) for q in (0, 1)); m = np.minimum(a, b); return np.where(y, (m / np.maximum(b, 1e-9))[k], (m / np.maximum(a, 1e-9))[k])
def weigh(ps, at):
    from scipy.special import erfinv
    from scipy.stats import rankdata
    B, X = [], []
    for p in ps: b, x = load(p); B += b; X.append(x)
    X = np.concatenate(X); k = (X[:, 5] >= at[0]) & (X[:, 5] < at[1]); X = X[k]; B = [b for b, q in zip(B, k) if q]; y = X[:, 0] > 0
    sc = np.array([C.scan(b) for b in B]); both = set(sc[y]) & set(sc[~y])
    if both: k = np.isin(sc, list(both)); X, y, B = X[k], y[k], [b for b, q in zip(B, k) if q]
    w = even(y, X[:, 5]); q = C.fold_of(4); sc = [C.scan(b) for b in B]; f = np.array([q(C.scroll(s)) for s in sc]); S = sorted(set(sc)); num = np.array([S.index(s) for s in sc])
    F = X[:, 6:]; F = np.where(np.isfinite(F), F, np.nanmedian(F, 0)); Z = np.sqrt(2) * erfinv(2 * np.stack([(rankdata(c) - .5) / len(F) for c in F.T], 1) - 1); np.seterr(all="ignore"); g = np.random.default_rng(1); K = [np.bincount(g.integers(0, len(S), len(S)), minlength=len(S))[num] for _ in range(100)]
    print(f"{len(X)} places, {len(set(B))} boxes, {len(S)} scans\n{'':11s}{'AUC':>6s}{'+-':>6s}  {'real':>8s}{'ours':>8s}  follows"); O = []
    for j, nm in enumerate(NAMES):
        a = C.auc(F[:, j], y, w); e = np.std([C.auc(F[:, j], y, w * k) for k in K]); m = [np.average(F[y == t, j], weights=w[y == t] + 1e-9) for t in (0, 1)]; c = np.mean([np.corrcoef(rankdata(F[y == t, j]), rankdata(X[y == t, 4]))[0, 1] for t in (0, 1)]); O.append((abs(a - .5), f"{nm:11s}{a:6.3f}{e:6.3f}  {m[0]:8.3g}{m[1]:8.3g}  {c:+.2f}  {NAMES[nm]}"))
    print("\n".join(l for _, l in sorted(O, reverse=True))); print("AUC over .5: ours have more of it. real, ours: means at equal shares of papyrus. follows: how the critic's answer (up: ours) goes with it within one kind")
    QS = [q for q in range(4) if y[f == q].any() and (~y[f == q]).any() and (f != q).any()]
    if len(QS) < 2: return
    def fit(cols):   # each measure and its square, a logistic fit on three parts of the scrolls, read on the fourth
        T = np.concatenate([Z[:, cols], Z[:, cols] ** 2 - 1, np.ones((len(Z), 1))], 1); o = np.zeros(len(Z))
        for q in QS:
            tr = f != q; W = np.zeros(T.shape[1]); t = T[tr]; v = w[tr] / w[tr].mean()
            for _ in range(12): p = 1 / (1 + np.exp(-np.clip(t @ W, -30, 30))); W += np.linalg.solve((t * (v * p * (1 - p))[:, None]).T @ t + 3 * np.eye(len(W)), t.T @ (v * (y[tr] - p)) - 3 * W)
            o[~tr] = T[~tr] @ W
        return float(np.mean([C.auc(o[f == q], y[f == q], w[f == q]) for q in QS]))
    N = list(NAMES); al = list(range(len(N))); full = fit(al); cr = np.mean([C.auc(X[f == q, 4], y[f == q], w[f == q]) for q in QS]); cr = "" if any(not X[y == t, 4].any() for t in (0, 1)) else f"the critic {cr:.3f}, "; print(f"on these places: {cr}all of them together {full:.3f}; each left out:", "  ".join(f"{n} {d:+.3f}" for d, n in sorted((fit([k for k in al if k != j]) - full, n) for j, n in enumerate(N))))
    got, left, s = [], al[:], []
    while left and len(got) < 6: v, j = max((fit(got + [j]), j) for j in left); got.append(j); left.remove(j); s.append(f"{N[j]} {v:.3f}")   # one after another, each time the one that adds most
    print("best one, then what adds most to it:", ", ".join(s))
def why(p, places, own=None):
    B, X = load(p); y = X[:, 0] > 0; F = X[:, 6:]; Q = [np.nanpercentile(F[y == k], [16, 50, 84], axis=0) for k in (0, 1)]; b, x = load(own or p); b = np.array(b); N = list(NAMES)
    for l in [l.rstrip("\n").split("\t") for l in open(places)][1:]:
        m = np.flatnonzero(b == l[2]); d = np.abs(x[m, 1:4] - np.array([float(v) for v in l[3:6]])).max(1) if len(m) else [9]; print(l[0], l[1], l[2], *l[3:6], end=": ")
        if min(d) > 2: print("not measured"); continue
        v = x[m[int(np.argmin(d))], 6:]; o = Q[0] if l[0] == "ours" else Q[1]; z = (v - o[1]) / np.maximum(np.where(v > o[1], o[2] - o[1], o[1] - o[0]), 1e-6); print("; ".join(f"{N[j]} {v[j]:.3g} (ordinary {o[1][j]:.3g})" for j in np.argsort(-np.nan_to_num(abs(z)))[:4]))
def plain(q):   # one scan's boxes of one kind as C.maps gives them, without answers: levels as critic.c finds them, the share of papyrus in a cube of mm at every 8th voxel
    (_, kind), D, mm, lev = q; V, H, R = [], np.zeros(256), {}
    for d in D:
        t = {l.split()[0]: l.split()[1:] for l in open(d + "/box.txt") if l.strip()}; n = [int(v) for v in t["n"]]; um = float(t["um"][0]); v = np.array(np.memmap(d + "/ct.u8", np.uint8, "r", shape=tuple(n))); m = [k // 4 for k in n]
        z = v[:m[0] * 4, :m[1] * 4, :m[2] * 4].reshape(m[0], 4, m[1], 4, m[2], 4).max((1, 3, 5)) == 0; z = nd.binary_dilation(z, np.ones((3, 3, 3))).repeat(4, 0).repeat(4, 1).repeat(4, 2); z = np.pad(z, [(0, a - b) for a, b in zip(n, z.shape)], mode="edge")
        f = nd.gaussian_filter(v.astype(np.float32), 1.5 * 9.6 / um); H += np.bincount(np.rint(f[~z]).astype(int), minlength=256); V.append((d, f, z, um))
    air, pap = lev or C.levels(H)
    for d, f, z, um in V:
        h = int(round(mm * 500 / um)); at = tuple(slice(h, -h, 8) for _ in range(3)); s = nd.uniform_filter((f > (air + pap) / 2).astype(np.float32), 2 * h + 1)[at]; bad = nd.uniform_filter(z.astype(np.float32), 2 * h + 1)[at] > 1e-6
        R[os.path.basename(d.rstrip("/"))] = dict(m=np.where(bad, np.nan, 0.), s=s, kind=kind, box=d, step=8 * um, first=h * um, sees=mm * 1e3, grey=[air, pap])
    return R
def main():
    a = sys.argv[1:]
    if a[:1] in (["measure"], ["boxes"]):
        from multiprocessing import Pool
        out = C.left_out(); D = {}
        if a[0] == "boxes":
            B = {}; [B.setdefault((C.scan(d), y), []).append(d) for y, k in enumerate(("--real", "--made")) for d in C.arg(a, k, [], True) if os.path.basename(d.rstrip("/")) not in out]
            with Pool(int(C.arg(a, "--procs", 6))) as p: T = [n for n, y in B if not y and (n, 1) in B]; T = dict(zip(T, p.map(C.of_real, [B[n, 0] for n in T], 1))); T.update({l.split()[0]: [float(x) for x in l.split()[1:3]] for l in (open(C.arg(a, "--levels")) if "--levels" in a else [])}); [D.update(x) for x in p.imap(plain, [(k, d, float(C.arg(a, "--mm", .43)), T.get(k[0])) for k, d in sorted(B.items()) if (k[0], 1 - k[1]) in B or len({y for _, y in B}) == 1], 1)]
            a.insert(1, "")
        else: D = C.maps(a[1].rstrip("/") + "/maps")
        per = int(C.arg(a, "--per", 40)); mm = float(C.arg(a, "--mm", .43)); at = {}; lo, hi = (float(x) for x in C.arg(a, "--at", ".1,1.01").split(","))
        if "--places" in a: [at.setdefault(l.split("\t")[2], []).append([int(x) for x in l.split("\t")[3:6]]) for l in open(C.arg(a, "--places")).read().splitlines()[1:]]
        J = [(dict(d, name=k), 0 if at else per, mm, i) for i, (k, d) in enumerate(sorted(D.items())) if k not in out and (not at or k in at)]
        for d, *_ in J if at else []:
            keep = np.zeros(d["m"].shape, bool); um = float(next(l for l in open(d["box"] + "/box.txt") if l.startswith("um ")).split()[1])
            for c in at[d["name"]]: keep[tuple(int(round((x * um - d["first"]) / d["step"])) for x in c)] = True
            d["m"] = np.where(keep, d["m"], np.nan)
        for d, *_ in [] if at else J: d["m"] = np.where((d["s"] >= lo) & (d["s"] < hi), d["m"], np.nan)
        J = [j for j in J if np.isfinite(j[0]["m"]).any()]; R = []; t0 = time.time()
        with Pool(int(C.arg(a, "--procs", 6))) as p:
            for i, b in enumerate(p.imap(box, J, 1)):
                R += b
                if i % 20 == 19: print(f"  {i + 1} of {len(J)} boxes, {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
        open(a[2], "w", newline="\n").write("\t".join(["box", "kind", "z", "y", "x", "logit", "papyrus", *NAMES]) + "\n" + "".join("\t".join(f"{x:.5g}" if isinstance(x, float) else str(x) for x in r) + "\n" for r in R)); print(a[2], len(R), "places")
    elif a[:1] == ["weigh"]: weigh([x for x in a[1:] if x.endswith(".tsv")], [float(x) for x in C.arg(a, "--at", "0,1.01").split(",")])
    elif a[:1] == ["why"]: why(*a[1:4])
    else: sys.exit(__doc__)
if __name__ == "__main__": main()
