"""hands.py AL.zip OUTDIR [--papyri N] [--forms K]: letters of real scribes as pen paths, out of AL-PUB v2 (Matthew Swindall et al., Apache License 2.0: cropped letters of Oxyrhynchus papyri with the volunteers' votes of Ancient Lives).
A papyrus is taken for one hand. Each photographed letter: ink from ground by Otsu's cut, thinned, traced into strokes, set into the height its letter has between the lines (data/text/letters.txt), since the crops are all 70 x 70 whatever
the letter's shape. OUTDIR/PAPYRUS.txt in the form of data/text/letters.txt, and hands-seen.tsv: letters, forms, pen width in letter heights."""
import io, os, re, sys, zipfile
from collections import defaultdict
from multiprocessing import Pool
import numpy as np
from PIL import Image
from scipy import ndimage as nd
N = {"Alpha": "Α", "Beta": "Β", "Gamma": "Γ", "Delta": "Δ", "Epsilon": "Ε", "Zeta": "Ζ", "Eta": "Η", "Theta": "Θ", "Iota": "Ι", "Kappa": "Κ", "Lambda": "Λ", "Mu": "Μ", "Nu": "Ν", "Xi": "Ξ", "Omicron": "Ο", "Pi": "Π", "Rho": "Ρ",
     "LunateSigma": "Ϲ", "Tau": "Τ", "Upsilon": "Υ", "Phi": "Φ", "Chi": "Χ", "Psi": "Ψ", "Omega": "Ω"}
D8 = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
def thin(m):
    m = np.pad(m, 1).astype("u1")
    while 1:
        n0 = m.sum()
        for odd in (0, 1):
            p = [np.roll(m, (-a, -b), (0, 1)) for a, b in D8]; B = sum(x.astype("i1") for x in p); A = sum(((p[i] == 0) & (p[(i + 1) % 8] == 1)).astype("i1") for i in range(8)); a, c, e, g = p[0], p[2], p[4], p[6]
            k = ((a & c & g) | (a & e & g)) if odd else ((a & c & e) | (c & e & g)); m = m & ~((m == 1) & (B >= 2) & (B <= 6) & (A == 1) & (k == 0)).astype("u1")
        if m.sum() == n0: return m[1:-1, 1:-1].astype(bool)
def trace(s):
    """a thinned letter's strokes: lists of pixels between ends and joints"""
    P = set(map(tuple, np.argwhere(s))); nb = {p: [(p[0] + a, p[1] + b) for a, b in D8 if (p[0] + a, p[1] + b) in P] for p in P}
    for p in nb: nb[p] = [q for q in nb[p] if q[0] == p[0] or q[1] == p[1] or not ((p[0], q[1]) in P or (q[0], p[1]) in P)]   # a diagonal step only where no square one leads there
    node = {p for p in P if len(nb[p]) != 2}; seen = set(); E = []
    def walk(p, q):
        e = [p, q]; seen.add((p, q)); seen.add((q, p))
        while e[-1] not in node and e[-1] != e[0]:
            r = [x for x in nb[e[-1]] if x != e[-2]]
            if not r: break
            seen.add((e[-1], r[0])); seen.add((r[0], e[-1])); e.append(r[0])
        return e
    for p in sorted(node): E += [walk(p, q) for q in nb[p] if (p, q) not in seen]
    for p in sorted(P - node):
        if all((p, q) not in seen for q in nb[p]) and nb[p]: E.append(walk(p, nb[p][0]))
    ends = lambda e: [len(nb[x]) == 1 for x in (e[0], e[-1])]
    return [e for e in E if not (len(e) < 7 and sum(ends(e)) == 1)]   # short spurs at joints go
def points(e):
    a = np.array(e, "f4"); L = np.r_[0, np.cumsum(np.hypot(*np.diff(a, axis=0).T))]; k = max(2, min(12, int(round(L[-1] / 9)) + 1)); closed = e[0] == e[-1]
    if len(a) > 5: q = nd.gaussian_filter1d(a, 1.6, axis=0, mode="wrap" if closed else "nearest"); a = q if closed else np.r_[a[:1], q[1:-1], a[-1:]]
    if closed: k = max(k, 7)
    t = np.linspace(0, L[-1], k); return np.stack([np.interp(t, L, a[:, 0]), np.interp(t, L, a[:, 1])], 1)
def letter(b):
    """a crop: strokes in a box of 0 .. 1, pen width over the box's height, or none"""
    g = np.asarray(Image.open(io.BytesIO(b)).convert("L")).astype("f4"); ok = g < 240
    if ok.mean() < .55 or min(g.shape) < 30: return None
    v = g[ok]; g = np.where(ok, g, np.median(v)); g = g - nd.gaussian_filter(np.where(ok, g, np.median(v)), 25); g = nd.gaussian_filter(g, 1.2); v = g[ok]; h, x = np.histogram(v, 64); c = (x[1:] + x[:-1]) / 2; w = np.cumsum(h); m = np.cumsum(h * c); T = w[-1]
    s = (m[-1] / T * w - m) ** 2 / np.maximum(w * (T - w), 1); t = c[np.argmax(s)]; i = g < t; d = v[v >= t].mean() - v[v < t].mean(); noise = v[v >= t].std()
    if d < 2.2 * noise: return None
    i &= nd.binary_erosion(ok, iterations=2, border_value=1); l, n = nd.label(i, np.ones((3, 3)))
    if not n: return None
    a = nd.sum(i, l, range(1, n + 1)); e = np.zeros(n + 1, bool); e[0] = True; e[1:] = a < max(25, .12 * a.max())
    edge = np.zeros(n + 1, int); np.add.at(edge, np.r_[l[0], l[-1], l[:, 0], l[:, -1]], 1); e[1:] |= (edge[1:] > 4) & (a < .45 * a.max())   # a neighbour's stroke at the border
    i = ~e[l]; i = nd.binary_fill_holes(i) & (i | (nd.label(~i)[0] > 0) & (nd.sum(~i, nd.label(~i)[0], nd.label(~i)[0]) < 9)); s = thin(i); E = trace(s)
    if not E or not .04 < i.mean() < .42: return None
    n = sum(len(e) for e in E); w = i.sum() / max(n, 1)
    if len(E) > 11 or not 35 < n < 330: return None
    Q = [points(e) for e in E]; A = np.concatenate(Q); lo, hi = A.min(0), A.max(0)
    if (hi - lo).min() < 2 or (hi - lo).max() < 35: return None
    return [(q - lo) / np.maximum(hi - lo, 1) for q in Q], w / 70, (hi - lo) / 70, d / noise
def one(a):
    p, V, K = a; z = zipfile.ZipFile(sys.argv[1]); o = []
    for L, v in sorted(V.items()):
        k = 0
        for share, t, n in sorted(v, reverse=True)[:5 * K]:
            try: r = letter(z.read(n))
            except Exception: continue
            if r is None or (L != "Iota" and r[2][1] < .35): continue
            S, w, _, _ = r
            if L == "Iota": S = [np.stack([q[:, 0], .5 + .4 * (q[:, 1] - .5)], 1) for q in S]   # a crop of an iota is wide for its height: its bends are blown up
            o.append((N[L], S, w, look(S))); k += 1
            if k == 2 * K: break
    return p, o
def look(S):
    """the strokes as a small smooth picture, 16 x 16"""
    u = np.zeros((48, 48), "f4")
    for q in S:
        for a, b in zip(q[:-1], q[1:]):
            n = 2 + int(np.hypot(*(b - a)) * 48)
            t = np.linspace(0, 1, n)[:, None]; c = np.clip(np.round((a + t * (b - a)) * 41 + 3), 0, 47).astype(int); u[c[:, 0], c[:, 1]] = 1
    u = nd.gaussian_filter(u, 2.2).reshape(16, 3, 16, 3).mean((1, 3)).ravel(); return u / (np.linalg.norm(u) + 1e-9)
def sure(o):
    """how sure each letter is of its own class: the classes' means and the scatter about them that all share, over all papyri"""
    X = np.stack([l[3] for _, v in o for l in v]); y = np.array([ord(l[0]) for _, v in o for l in v]); C = np.unique(y); M = np.stack([X[y == c].mean(0) for c in C]); R = X - M[np.searchsorted(C, y)]
    W = np.linalg.inv(R.T @ R / len(R) + 3e-4 * np.eye(X.shape[1])); D = -.5 * np.stack([np.einsum("ij,jk,ik->i", X - m, W, X - m) for m in M], 1); D -= D.max(1, keepdims=True); q = np.exp(D); q /= q.sum(1, keepdims=True); return q[np.arange(len(y)), np.searchsorted(C, y)]
def main():
    a = sys.argv[1:]; n = int(a[a.index("--papyri") + 1]) if "--papyri" in a else 10000; K = int(a[a.index("--forms") + 1]) if "--forms" in a else 12; out = a[1]; os.makedirs(out, exist_ok=True); ref = {}
    for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data/text/letters.txt"), encoding="utf8"):
        if l[0] != "#" and l.split()[1] == "1": q = [float(x.split(",")[1]) for x in l.split(":")[1].split() if "," in x]; ref[l[0]] = (min(q), max(q), float(l.split()[3]))
    D = defaultdict(lambda: defaultdict(list))
    for m in zipfile.ZipFile(a[0]).namelist():
        r = re.match(r".*/images/(\w+)/Z_(POxy\.v\d+\.n\d+)\..*_(\d+)-(\d+)\.jpg", m)
        if r and r[1] in N and int(r[4]) >= 3 and int(r[3]) / int(r[4]) >= .6: D[r[2]][r[1]].append((int(r[3]) / int(r[4]), int(r[4]), m))
    R = [p for p in sorted(D, key=lambda p: -sum(map(len, D[p].values()))) if len(D[p]) >= 20][:n]
    with Pool(int(os.environ.get("JOBS", 8))) as P: o = P.map(one, [(p, dict(D[p]), K) for p in R], chunksize=1)
    q = sure(o); print(sum(len(v) for _, v in o), "letters traced, %.2f taken for what they are" % (q > .5).mean()); i = 0; seen = []
    for p, v in o:
        s = q[i:i + len(v)]; i += len(v); T = []; W = []; forms = []
        for L in sorted({l[0] for l in v}):
            g = [l for l, a in zip(v, s) if l[0] == L and a > .5]
            if not g: continue
            X = np.stack([l[3] for l in g]); mid = (X @ X.T).mean(1); y0, y1, wd = ref[L]; g = [g[j] for j in np.argsort(-mid)[:max(1, min(K, int(np.ceil(.7 * len(g)))))]]   # those most like the hand's others
            for k, (_, S, w, _) in enumerate(g): W.append(w * (y1 - y0)); T.append("%s %d 1 %.2f : %s" % (L, k + 1, wd, " | ".join(" ".join("%.3f,%.3f" % (x * wd, y1 - y * (y1 - y0)) for y, x in e) for e in S)))
            forms.append(len(g))
        if len(forms) < 20: continue
        open(f"{out}/{p}.txt", "w", encoding="utf8", newline="\n").write(f"# {p}: letters of one papyrus, traced from AL-PUB v2 (Apache License 2.0) by tools/text/hands.py\n" + "\n".join(T) + "\n"); seen.append((p, len(forms), sum(forms), float(np.median(W))))
    open(out + "/hands-seen.tsv", "w", newline="\n").write("papyrus\tletters\tforms\tpen\n" + "".join("%s\t%d\t%d\t%.3f\n" % x for x in seen)); print(len(R), "papyri,", len(seen), "hands kept")
if __name__ == "__main__": main()
