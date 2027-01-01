"""across.py NAME=LIST ..     what a scan shows across a sheet, on drawn boxes and on boxes of real scans alike (docs/runs-december.md, "What a scan shows across a sheet"). LIST: a file of box folders with exact or known turns (docs/interfaces.md)

From points on the labels' middle lines straight along the labels' slope, .75 of a turn either way: the bright run at the point (over half way from the box's air to its papyrus): is it closed on both sides, how wide is it, and how dark
is its own middle (0: as bright as the brighter parts beside it, 1: air). Then the mean grey by the labels' turns, which the labels' jitter smears, and the grey against itself so many turns further along the line, which needs only their
rate: a second layer at a steady distance shows there. Everything by the step from sheet to sheet in um. Middle 192 voxels of each box; 30 boxes take 20 s on 6 cores."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import boxes
import sys, os, numpy as np
from multiprocessing import Pool
from scipy.ndimage import gaussian_filter, map_coordinates
bins = ((0, 80), (80, 110), (110, 140), (140, 180), (180, 230)); T = np.linspace(-.75, .75, 121); T2 = np.linspace(-1.5, 1.5, 121)   # lags of .025 of a turn
def one(d):
    B = boxes.head(d); n, um = int(B["n"][0]), float(B["um"][0]); who = B["real"][0].split("/")[0] if "real" in B else "drawn"; h, S = n // 2, min(192, n // 2 * 2); s = (n - S) // 2 // 2 * 2; w = slice(s // 2, (s + S) // 2); real = os.path.exists(d + "/ph.i16")
    P = (np.fromfile(d + "/ph.i16", "<i2") / 512. if real else np.fromfile(d + "/ph.f32", "<f4")).reshape(h, h, h)[w, w, w].astype("f4")
    if real: P[P < -60] = np.nan
    if os.path.exists(d + "/see.u8"): P[np.fromfile(d + "/see.u8", "u1").reshape(h, h, h)[w, w, w] < 32] = np.nan
    f = P - np.rint(P); P[abs(f) > .2] = np.nan
    ct = np.fromfile(d + "/ct.u8", "u1").reshape(n, n, n)[s:s + S, s:s + S, s:s + S].astype("f4"); q = gaussian_filter(ct, .7)[::3, ::3, ::3]; air, pap = np.percentile(q[q > 0], (3, 90)); C = (ct - air) / (pap - air)
    g = np.stack([(np.roll(P, -1, x) - np.roll(P, 1, x)) / 2 for x in range(3)], -1); l = np.linalg.norm(g, axis=-1); c = np.argwhere(np.isfinite(l) & (l > .01) & (l < .3) & (abs(f) < .06)); r = np.random.default_rng(3); c = c[((c > 2) & (c < S // 2 - 3)).all(1)]; c = c[r.permutation(len(c))[:3000]]; q = tuple(c.T); l = l[q]; u = g[q] / l[:, None] ** 2
    y = ((c[:, None] + (T[None, :] - f[q][:, None])[..., None] * u[:, None]) * 2 + .5).reshape(-1, 3).T; V = map_coordinates(C, y, order=1, mode="constant", cval=np.nan).reshape(-1, len(T)); ok = np.isfinite(V).all(1); V, L = V[ok], um * 2 / l[ok]; o = []
    y = ((c[:, None] + (T2[None, :] - f[q][:, None])[..., None] * u[:, None]) * 2 + .5).reshape(-1, 3).T; A = map_coordinates(C, y, order=1, mode="constant", cval=np.nan).reshape(-1, len(T2)); k2 = np.isfinite(A).all(1); A, LA = A[k2], um * 2 / l[k2]; A = A - A.mean(1, keepdims=True); F = np.fft.rfft(A, 256, axis=1); ac = np.fft.irfft(abs(F) ** 2, 256, axis=1)[:, :61] / (121 - np.arange(61)); ac = np.stack([ac[(LA >= a) & (LA < b)].sum(0) for a, b in bins])
    for v, p in zip(V, L):
        b = v > .5; m = np.flatnonzero(b[52:69])   # within .1 of a turn
        if not len(m): o.append((p, 0, 0, 0, 0)); continue
        i = j = 52 + m[abs(m - 8).argmin()]
        while i > 0 and b[i - 1]: i -= 1
        while j < len(T) - 1 and b[j + 1]: j += 1
        if i == 0 or j == len(T) - 1: o.append((p, 1, 0, 0, 0)); continue
        x = v[i:j + 1]; k = len(x); a = x[:max(k // 2, 1)].max(); z = x[k // 2:].max(); mid = x[k * 2 // 5:max(k * 3 // 5, k * 2 // 5 + 1)].min(); o.append((p, 2, (j - i + 1) * .0125 * p, min(a, z) - mid, (i + j) / 2 * .0125 - .75))
    return who, np.array(o).reshape(-1, 5), np.stack([V[(L >= a) & (L < b)].sum(0) for a, b in bins]), np.array([((L >= a) & (L < b)).sum() for a, b in bins]), ac
if __name__ == "__main__":
    for a in sys.argv[1:]:
        nm, lst = a.split("=", 1); R = Pool(int(os.environ.get("WORKERS", 6))).map(one, [l.strip() for l in open(lst) if l.strip()]); print(f"== {nm}, {len(R)} boxes"); D = np.concatenate([r[1] for r in R]); w = np.concatenate([[r[0]] * len(r[1]) for r in R])
        def say(t, k): x = D[k]; y = x[x[:, 1] == 2]; print(f"  {t:14s} {len(x):7d} | dark at the line {100 * (x[:, 1] == 0).mean():4.1f} %, no gap on one side or both {100 * (x[:, 1] == 1).mean():4.1f} % | else: wide {np.median(y[:, 2]):4.0f} um ({np.percentile(y[:, 2], 20):.0f} .. {np.percentile(y[:, 2], 80):.0f}), of the turn {np.median(y[:, 2] / y[:, 0]):.2f}; a seam over .1 deep in {100 * (y[:, 3] > .1).mean():3.0f} %, over .25 in {100 * (y[:, 3] > .25).mean():3.0f} %; its middle off the line by {np.mean(y[:, 4]):+.3f} +- {np.std(y[:, 4]):.3f}")
        say("all", np.ones(len(D), bool)); [say(f"{a} - {b} um", (D[:, 0] >= a) & (D[:, 0] < b)) for a, b in bins if ((D[:, 0] >= a) & (D[:, 0] < b)).sum() > 200]
        if len(set(w)) > 1: [say(x, w == x) for x in sorted(set(w))]
        print("  mean grey from -.5 to +.5 of a turn", *(f"{v:+.2f}" for v in T[20:101:8]))
        for (a, b), v, n in zip(bins, sum(r[2] for r in R), sum(r[3] for r in R)):
            if n > 200: print(f"    {a:3d} - {b:3d} um                 ", *(f"{x:5.2f}" for x in (v / n)[20:101:8]))
        print("  alike with itself (1: at no distance), so many turns further along", *(f"{v:5.2f}" for v in np.arange(4, 53, 4) * .025))
        for (a, b), v in zip(bins, sum(r[4] for r in R)):
            if v[0] > 0: print(f"    {a:3d} - {b:3d} um                                                      ", *(f"{x:+5.2f}" for x in (v / v[0])[4:53:4]))
