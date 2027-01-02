"""page_check.py keep WITH_DECOYS WITHOUT CUT | strip STRIP | same PAGE PAGE STRIP: an ink strip made by formula; two pages held against each other, and a page's ink against the strip's"""
import sys, numpy as np
def txt(f): return dict(l.rstrip("\n").split(" ", 1) for l in open(f) if " " in l)
def page(f): t = txt(f + ".txt"); H, W, Z = (int(v) for v in t["n"].split()); b = np.fromfile(f + ".raw", "u1"); n = H * W * Z; assert len(b) == n + 5 * H * W; return b[:n].reshape(H, W, Z)[..., 4:28].astype("f4"), b[n:].reshape(5, H, W), [float(v) for v in t["from"].split()[:2]]
if sys.argv[1] == "strip":
    H, W = 400, 500; y, x = np.mgrid[:H, :W]; a = np.where((x // 30 + y // 40) % 3 == 0, 230, 62).astype("u1"); a[:20] = 0; a.tofile(sys.argv[2] + ".ink"); open(sys.argv[2] + ".txt", "w").write(f"made-up writing\num 18.724\nn {H} {W}\nhand none\n")
elif sys.argv[1] == "keep":   # windows of 256 x 256
    n = 256 * 256; rd = lambda f: np.fromfile(f, "u1")[:n * 37]; k, j, c = (rd(f) for f in sys.argv[2:5]); V = lambda a: a[:n * 32].reshape(n, 32)[:, 4:28].astype(int); M = c[n * 32:].reshape(5, n); A = (M[:3].astype("f4").sum(0) - 3) / 762 > .4; B = (k[n * 32:].reshape(5, n)[:3].astype("f4").sum(0) - 3) / 762 > .4
    d, e = (V(k) != V(c)).any(1), (V(j) != V(c)).any(1); print(f"drawn anew: {d.mean():.3f} of the window with decoys, {e.mean():.3f} without; on the scan's own strokes {d[A].mean() if A.any() else 1:.3f}, on the asked ones {d[B].mean() if B.any() else 1:.3f}"); sys.exit(not (d[A | B].mean() > .95 and e.mean() < .9 and e.mean() <= d.mean() < 1))
elif sys.argv[1] == "near":   # the same guidance said in two ways, and a third that differs
    a, b, c = (np.fromfile(f, "u1")[:256 * 256 * 32].astype(int) for f in sys.argv[2:5]); print(f"the same said twice: {abs(a - b).max()} greys apart at most; other dials: {abs(a - c).mean():.2f} in the mean"); sys.exit(not (abs(a - b).max() <= 1 and abs(a - c).mean() > .05))
else:
    (a, m, at), (b, _, _) = page(sys.argv[2]), page(sys.argv[3]); H, W = a.shape[:2]; d = a - b; r = np.corrcoef(a.ravel(), b.ravel())[0, 1]; s = np.fromfile(sys.argv[4] + ".ink", "u1").reshape(400, 500)
    i, j = (np.minimum(((np.arange(n) + .5) / 2 + o / 18.724e-3).astype(int), k - 1) for n, o, k in ((H, at[0], 400), (W, at[1], 500))); want = s[np.ix_(i, j)].astype("f4"); k = (want > 0) & (m[0] > 0); q = np.corrcoef(want[k], m[0][k])[0, 1]; flip = np.corrcoef(want[:, ::-1][k & k[:, ::-1]], m[0][k & k[:, ::-1]])[0, 1]
    e = np.abs(np.diff(a, axis=1)).mean((0, 2)); print(f"pages {H} x {W}: likeness {r:.4f}, apart {np.sqrt((d * d).mean()):.2f} greys of {a.std():.1f}; steps from column to column {e.min():.2f} to {e.max():.2f}; ink against the strip's {q:.3f} (mirrored {flip:.3f}), of {k.mean():.2f} of the page")
    sys.exit(not (r > .98 and q > .95 and e.max() < 1.15 * e.min()))
