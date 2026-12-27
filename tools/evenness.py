"""evenness.py truth LABEL BOX..           how even is the spacing from sheet to sheet inside a window? Drawn boxes, by their exact turns (ph.f32), the middle 192^3 voxels
evenness.py dump LABEL DIR..            the same for windows as training sees them (folders of `cube dump`), and how thick papyrus is where sheets touch: a turn's width there, voxels
evenness.py tiles LABEL TILES..         the same by a net's phase (folders of `cube tiles` or `wsm tiles`), for real boxes, where nothing else is known: a net that counts wrongly or smoothly gives wrong or smooth
    spacings, so run it on drawn boxes too and compare that with their truth
evenness.py thick MAX BOX..             papyrus a turn, voxels, in each drawn box: its volume over the sheets' area. Prints the boxes up to MAX, for a list to train on, and tells of the others on the error stream. Real pressed sheets
    are up to 17 at 9.6 um; a box of 24 was read by every net, WSM v3 too, as if each sheet were two
From random places a straight line along the phase's slope: L1 to where it has grown by one turn, L2 for the turn after that.
    neighbours   L2 / L1, 10/50/90 %            spread   L1 over the window's middle L1, 10/90 %, the middle over windows
    halves       the middle L1 in one half of a window over that in the other, larger over smaller, the largest of the three ways to halve it: the middle and the 90 % over windows
    ruler        the share of single turns, of two and of three in a row told to half a turn by distance alone: L over the window's own best rate. In a window where that is near 1 a net need not look at a single sheet"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import boxes
import glob, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
from scipy.ndimage import gaussian_filter, map_coordinates
H = 96; N = 3
def window(ph, ok, seed):   # ph: turns on half the voxels' lattice, running on; ok: where it may start
    rng = np.random.default_rng(seed); h = np.array(ph.shape); bad = ~np.isfinite(ph); f = np.where(bad, 0, ph); g = np.stack(np.gradient(f)); lost = np.zeros(ph.shape, bool); lost[bad] = 1
    for a in range(3): lost |= np.roll(bad, 1, a) | np.roll(bad, -1, a)
    gn = np.sqrt((g ** 2).sum(0)); c = np.argwhere(ok & ~lost & (gn > 1 / 40) & (gn < .5))
    if len(c) < 500: return None
    c = c[rng.permutation(len(c))[:4000]]; n = g[:, c[:, 0], c[:, 1], c[:, 2]].T; n = n / np.linalg.norm(n, axis=1)[:, None]; t = np.arange(0, 60, .5); p = c[:, None] + t[None, :, None] * n[:, None]; inside = ((p >= 0) & (p <= h - 1)).all(2); q = np.clip(p, 0, h - 1)
    v = map_coordinates(f, q.reshape(-1, 3).T, order=1).reshape(p.shape[:2]); b = map_coordinates(lost.astype("f4"), q.reshape(-1, 3).T, order=0).reshape(p.shape[:2]) > 0; v = v - v[:, :1]; go = np.cumprod(inside & ~b, 1) > 0; D = np.full((len(c), N), np.nan)
    for k in range(N): hit = go & (v >= k + 1); i = hit.argmax(1); have = hit.any(1) & (i > 0); j = i[have]; r = np.flatnonzero(have); v0, v1 = v[r, j - 1], v[r, j]; D[r, k] = 2 * (t[j - 1] + .5 * (k + 1 - v0) / np.maximum(v1 - v0, 1e-6))
    f1 = np.isfinite(D[:, 0])
    if f1.sum() < 200: return None
    L1 = D[f1, 0]; c = c[f1]; L2 = (D[:, 1] - D[:, 0])[np.isfinite(D[:, 1])]; nb = L2 / D[np.isfinite(D[:, 1]), 0]; hv = []
    for a in range(3):
        s = c[:, a] < h[a] / 2
        if min(s.sum(), (~s).sum()) > 60: x = np.median(L1[s]) / np.median(L1[~s]); hv.append(max(x, 1 / x))
    if not hv: return None
    best = 1 / np.median(L1); rule = [np.mean(np.abs(D[np.isfinite(D[:, k]), k] * best - k - 1) < .5) if np.isfinite(D[:, k]).sum() > 100 else np.nan for k in range(N)]
    return nb[rng.permutation(len(nb))[:1500]], np.percentile(L1, [10, 50, 90]), max(hv), rule
def drawn(b):
    n = np.array([int(x) for x in [l.split()[1:4] for l in boxes.lines(b) if l.startswith("n ")][0]]) // 2; o = (n - H) // 2; s = tuple(slice(a, a + H) for a in o); ph = np.memmap(b + "/ph.f32", "<f4", "r", shape=tuple(n))[s]; T = np.memmap(b + "/T.f32", "<f4", "r", shape=tuple(n))[s]; m = np.memmap(b + "/m.u8", "u1", "r", shape=tuple(n))[s]
    # T runs on but turns with the angle, by at most 1 / (2 pi r) a voxel: far less than a sheet's slope away from the core
    return window(np.array(T), (np.array(m) & 1 > 0) & np.isfinite(np.array(ph)), 1)
def thick(b):
    n = tuple(int(x) // 2 for x in [l.split()[1:4] for l in boxes.lines(b) if l.startswith("n ")][0]); m = np.fromfile(b + "/m.u8", "u1").reshape(n) & 1 > 0; g = np.sqrt((np.stack(np.gradient(np.fromfile(b + "/T.f32", "<f4").reshape(n))) ** 2).sum(0)); ok = (g > 1 / 60) & (g < .5); return 2 * m[ok].sum() / max(g[ok].sum(), 1e-9)
def dumped(f):
    p = f[:-7]; t = np.fromfile(p + ".t.f32", "<f4"); h = round(len(t) ** (1 / 3)); s = (h,) * 3; t = t.reshape(s); g = lambda k, d: np.fromfile(f"{p}.{k}", d).reshape(s); pap = g("pap.u8", "u1") > 0; ph = np.where(pap | (g("w.f32", "<f4") > 0), t, np.nan); r = window(ph, pap, 1)
    if not r: return None
    gn = np.sqrt((np.stack(np.gradient(ph)) ** 2).sum(0)); k = pap & (g("tch.u8", "u1") > 0) & (gn > 1 / 40); w = 2 / gn[k]; return r + (w[::7],)
def tile(f):
    b = np.fromfile(f, np.uint8); h = round((len(b) / 4) ** (1 / 3)); ph = b[:2 * h ** 3].view("<i2").reshape(h, h, h).astype("f4") / 2048; fg = b[2 * h ** 3:].reshape(2, h, h, h); on = fg[1] if set(np.unique(fg[1][::7])) <= {0, 1, 255} else fg[0]; return window(gaussian_filter(ph, .7), on > 0, 1)
if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 3 or a[0] not in ("truth", "tiles", "dump", "thick"): sys.exit(__doc__)
    if a[0] == "thick":
        with Pool(int(os.environ.get("NP", 8))) as p: X = p.map(thick, a[2:])
        for b, x in zip(a[2:], X):
            if x <= float(a[1]): print(b)
            else: print(f"left out, {x:.1f} voxels of papyrus a turn: {b}", file=sys.stderr)
        print(f"{len(X)} boxes, papyrus a turn 10/50/90 % " + "/".join(f"{x:.1f}" for x in np.percentile(X, [10, 50, 90])) + f", {sum(x > float(a[1]) for x in X)} left out", file=sys.stderr); sys.exit()
    L = a[2:] if a[0] == "truth" else [f for d in a[2:] for f in sorted(glob.glob(d + ("/t*.bin" if a[0] == "tiles" else "/w*.tb.f32")))]
    with Pool(int(os.environ.get("NP", 8))) as p: X = [x for x in p.imap({"truth": drawn, "tiles": tile, "dump": dumped}[a[0]], L) if x]
    if not X: sys.exit("no window with sheets enough")
    nb = np.percentile(np.concatenate([x[0] for x in X]), [10, 50, 90]); S = np.array([x[1] for x in X]); hv = np.array([x[2] for x in X]); r = np.nanmean([x[3] for x in X], 0)
    print(f"{a[1]:22s} {len(X):3d} windows, middle spacing {np.median(S[:, 1]):4.1f}: neighbours {nb[0]:.2f}/{nb[1]:.2f}/{nb[2]:.2f}  spread {np.median(S[:, 0] / S[:, 1]):.2f}/{np.median(S[:, 2] / S[:, 1]):.2f}  halves {np.median(hv):.2f}/{np.percentile(hv, 90):.2f}  ruler " + "/".join(f"{x:.2f}" for x in r) + ("  touching " + "/".join(f"{x:.1f}" for x in np.percentile(np.concatenate([x[4] for x in X]), [10, 50, 90])) if a[0] == "dump" else ""), flush=True)
