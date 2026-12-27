"""leak.py LIST [--n BOXES (all)] [--threads N (4)]: can the turn be read off the greys alone? LIST: box folders with labels, a line each (make.sh's boxes.txt), from several scrolls
A patch is an eighth of a turn's papyrus in one box (flakes left out). Its figures hold greys and no place: mean, scatter, three bands of fine texture, and the mean grey at six depths of the sheet. A ridge fit with squares guesses from them, one scroll left out:
  whole: the turn in its scroll, less the scroll's mean; box: the turn less the box's mean, from figures less the box's mean: what a net could use inside its window
  deep: from papyrus cells whose neighbours are papyrus too, so that air beside a loosely wound turn does not count
  less shape: figures and turn both less what a line through the patch's shape gives (spacing, share touching, crushed, parted, papyrus round it at two sizes, `see`, tilt of the sheet, how it bends): what is left is grey that no shape explains
Chance: the turns shifted round within every box (box) or scroll (whole), 200 times. A LEAK, exit 1: r over both the 99 % of chance and .3 (r2 .09), on deep cells less shape. Outer turns are flatter, looser and less crushed by nature: a little is no mistake of the renderer's."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import boxes
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, scipy.ndimage as nd
def patches(d):
    t = boxes.head(d); n = [int(v) for v in t["n"]]; h = tuple(v // 2 for v in n)
    rd = lambda k, ty: np.fromfile(f"{d}/{k}", ty).reshape(h); u = np.fromfile(d + "/ct.u8", "u1").reshape(n).astype("f4"); T, w, m = rd("T.f32", "f4"), rd("w.f32", "f4"), rd("m.u8", "u1")
    c = lambda x: x.reshape(h[0], 2, h[1], 2, h[2], 2).mean((1, 3, 5)); s = [u] + [nd.gaussian_filter(u, v) for v in (.8, 2., 4.)]; g, g2 = c(u), c(u * u); B = [c((a - b) ** 2) for a, b in zip(s, s[1:])]; out = []
    ph, see, nn = rd("ph.f32", "f4"), rd("see.u8", "u1").astype("f4"), np.fromfile(d + "/n.i8", "i1").reshape(*h, 3).astype("f4") / 127; gr = np.sqrt(sum(np.nan_to_num(np.minimum(abs(np.gradient(ph, axis=i)), .5)) ** 2 for i in range(3)))
    F = [np.log(gr + .02), (m & 6) > 0, (m & 32) > 0, (m & 16) > 0, *(nd.uniform_filter(((m & 1) > 0).astype("f4"), v) for v in (5, 17)), see / 255, abs(nn[..., 0]), 1 - np.sqrt(sum(nd.uniform_filter(nn[..., i], 9) ** 2 for i in range(3)))]
    pap = ((m & (1 | 64 | 128)) == 1) & np.isfinite(T) & np.isfinite(w)
    for ok in (pap, pap & nd.binary_erosion((m & 1) > 0)):
        k = np.floor(T[ok] * 8).astype(int); k0 = k.min() if len(k) else 0; k -= k0; N = k.max() + 1 if len(k) else 1; cnt = np.bincount(k, minlength=N); wb = np.clip(((w[ok] + .5) * 6).astype(int), 0, 5)
        mean = lambda v: np.bincount(k, v, minlength=N) / np.maximum(cnt, 1); a = g[ok]; X = [mean(a), np.log(mean((g2 - g * g)[ok]) + 1), *(np.log(mean(b[ok]) + 1) for b in B), np.sqrt(np.maximum(mean(a * a) - mean(a) ** 2, 0))]
        for b in range(6): i = wb == b; q = np.bincount(k[i], minlength=N); X.append(np.where(q > 5, np.bincount(k[i], a[i], minlength=N) / np.maximum(q, 1), X[0]))
        q = cnt > 400; out.append((np.stack(X, 1)[q], np.stack([mean(f[ok].astype("f4")) for f in F], 1)[q], ((np.arange(N) + k0 + .5) / 8)[q]))
    return t["scroll"][0], out
def fit(G, lam=3.):
    """G: a scroll's (figures, turn), both already less their means; mean r over the scrolls left out"""
    ex = lambda x: np.c_[x, x * x - 1]; A = [ex(x) for x, _ in G]; M = [a.T @ a for a in A]; V = [a.T @ y for a, (_, y) in zip(A, G)]; n = [len(a) for a in A]; r = []
    for i in range(len(G)):
        S = sum(n) - n[i]; w = np.linalg.solve(sum(M) - M[i] + lam * S / 100 * np.eye(len(M[0])), sum(V) - V[i]); r.append(np.corrcoef(A[i] @ w, G[i][1])[0, 1])
    return float(np.mean(r)), r
def main():
    a = sys.argv[1:]; o = {"--n": 0, "--threads": 4}
    for k in o:
        if k in a: i = a.index(k); o[k] = int(a[i + 1]); del a[i:i + 2]
    if len(a) != 1: sys.exit(__doc__)
    L = [l.split()[0] for l in open(a[0]) if l.strip()]; L = L if not o["--n"] else L[::max(1, len(L) // o["--n"])]
    with ProcessPoolExecutor(o["--threads"]) as e: R = list(e.map(patches, L))
    S = sorted({s for s, _ in R}); rng = np.random.default_rng(0); bad = 0; print(f"{len(L)} boxes of {len(S)} scrolls")
    if len(S) < 3: sys.exit("three scrolls or more, please")
    for j, cells in enumerate(("all cells", "deep cells", "deep cells less shape")):
        for kind in ("whole", "box"):
            K = {s: [(o[min(j, 1)][0], o[min(j, 1)][1], o[min(j, 1)][2]) for q, o in R if q == s and len(o[min(j, 1)][2]) > 15] for s in S}
            if kind == "whole": K = {s: [tuple(np.concatenate(v)[k] for v in zip(*P))] for s, P in K.items() for k in [np.argsort(np.concatenate([p[2] for p in P]), kind="stable")]}
            K = {s: [(x - x.mean(0), f - f.mean(0), t - t.mean()) for x, f, t in P] for s, P in K.items()}
            if j == 2:   # one line through all scrolls: shape has to mean the same in each
                f = np.concatenate([p[1] for P in K.values() for p in P]); f = np.c_[f, f * f]; sd = f.std(0) + 1e-6; y = np.concatenate([np.c_[p[0], p[2]] for P in K.values() for p in P]); W = np.linalg.lstsq(f / sd, y, rcond=None)[0]
                K = {s: [(x - e[:, :-1], f, t - e[:, -1]) for x, f, t in P for e in [np.c_[f, f * f] / sd @ W]] for s, P in K.items()}
            def group(shift):
                G = []
                for P in K.values(): x = np.concatenate([p[0] for p in P]); G.append((x / (x.std(0) + 1e-6), np.concatenate([np.roll(p[2], rng.integers(4, len(p[2]) - 4)) if shift else p[2] for p in P])))
                return G
            g0 = group(False); r, each = fit(g0); C = [fit(group(True))[0] for _ in range(200)]; q = float(np.quantile(C, .99)); leak = j == 2 and r > q and r > .3; bad |= leak
            print(f"{cells}, {kind}: r {r:+.3f} (scrolls {' '.join(f'{v:+.2f}' for v in each)}); chance {np.mean(C):+.3f} +- {np.std(C):.3f}, 99 % {q:+.3f}{'  LEAK' if leak else ''}")
            print("   each figure alone (mean, scatter, fine, middle, coarse, spread, six depths):", " ".join(f"{np.mean([np.corrcoef(x[:, k], t)[0, 1] for x, t in g0]):+.2f}" for k in range(g0[0][0].shape[1])), flush=True)
    print("the turn is not to be read from the greys" if not bad else "LEAK"); sys.exit(bad)
if __name__ == "__main__": main()
