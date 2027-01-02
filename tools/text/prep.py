"""prep.py MAPS SET SCROLLS.tsv [--only NAME,..] [--free DIR]: ink maps of real strips as a set for src/ink2d.c.
MAPS/SCROLL-KKK.png: 37.448 um a pixel, 0 not read, else 1 + 254 p. SCROLLS.tsv: scroll, use (learn: its pieces are learnt from but for those kept for judging; open: the same, and no list of closed ground names it (loose sheets); sample: all of them judge; else passed over), up (0, or 180: the strip lies upside
down), judge (pieces kept for judging, KKK,KKK), pieces (of these alone, or -), least (the plainness a window needs).
--free: DIR/SCROLL.npy, u8, cells of 1.2 mm of the whole strip, 1 where its ground may be learnt from, and DIR/SCROLL.cell, the size of a cell in pixels; the rest of a map is as if it had not been read, 0. Samples need none.
SET/NAME.u8 the map upright, NAME.ln its bare lines (ink2d thin; INK2D), NAME.win windows of 256 with their weight, pieces.tsv. The weight is how plainly writing stands there: even lines, clean ground, strong strokes, and strokes that run
upright as well as level (fibres run one way only)."""
import glob, os, subprocess, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image
from scipy import ndimage as nd
Image.MAX_IMAGE_PIXELS = None; C, P, U = 640, 256, .037448
def plain(a, step=160, cover=.55):
    """how plainly writing stands in the 24 mm round a place, on a grid: score, line distance (mm), rows, columns"""
    k = a > 0; p = np.where(k, (a.astype("f4") - 1) / 254, .22); p = nd.uniform_filter(p, 3); gy, gx = np.abs(np.diff(p, axis=0, prepend=.22)), np.abs(np.diff(p, axis=1, prepend=.22)); Y = range(0, max(1, a.shape[0] - C + 1), step); X = range(0, max(1, a.shape[1] - C + 1), step); S = np.zeros((len(Y), len(X)), "f4"); T = np.zeros_like(S)
    for i, y in enumerate(Y):
        for j, x in enumerate(X):
            s = np.s_[y:y + C, x:x + C]; kk = k[s]
            if kk.mean() < cover or kk.shape != (C, C): continue
            q = p[s]; ink = q > .6; d = ink.sum() / kk.sum()
            if not .012 < d < .22: continue
            clean = (q[kk] < .36).mean(); strong = (q > .75).sum() / max(1, (q > .45).sum()); iso = min(gx[s].mean() / (gy[s].mean() + 1e-6), 1.1); r = nd.gaussian_filter1d(ink.reshape(C, 8, C // 8).mean(2).astype("f4"), 4, axis=0); r -= r.mean(0); v = r.var(0).mean() + 1e-6
            c = [(r[L:] * r[:-L]).mean() / v for L in range(90, 220, 3)]; S[i, j] = max(0, max(c)) * clean ** 2 * strong * max(0, iso - .6); T[i, j] = (90 + 3 * int(np.argmax(c))) * U
    return S, T, list(Y), list(X)
def windows(a, S, Y, X, least, cover=.85, every=64):
    k = a > 0; p = np.where(k, (a.astype("f4") - 1) / 254, .22); o = []; I = lambda m: np.pad(m, ((1, 0), (1, 0))).cumsum(0, "f8").cumsum(1); K, N, D = I(k), I((p > .6) & k), I((p > .42) & k); B = lambda m, y, x: m[y + P, x + P] - m[y, x + P] - m[y + P, x] + m[y, x]
    for y in range(0, a.shape[0] - P, every):
        for x in range(0, a.shape[1] - P, every):
            r = B(K, y, x) / P ** 2
            if r < cover: continue
            i = min(len(Y) - 1, max(0, round((y + P / 2 - C / 2) / 160))); j = min(len(X) - 1, max(0, round((x + P / 2 - C / 2) / 160))); s = S[i, j]; d = B(N, y, x) / P ** 2; e = B(D, y, x) / P ** 2
            if s < least or not .015 < d < .22 or e > .34: continue
            o.append((y, x, min(s, .2)))
    return o
def open_ground(m, f, free, hand):
    """map m of picture f with the ground that may not be learnt from as if it had not been read"""
    # a picture begins every 50 cm; the strip's own columns run the other way, from the core out
    k = int(f[-7:-4]); W = 13352; L = sorted(glob.glob(f[:-7] + "[0-9][0-9][0-9].png")); n = W * int(L[-1][-7:-4]) + Image.open(L[-1]).size[0] - 15; F = np.load(f"{free}/{hand}.npy"); c = float(open(f"{free}/{hand}.cell").read())
    i = np.minimum((np.arange(m.shape[0]) / c).astype(int), F.shape[0] - 1); j = np.clip((n - .5 - np.arange(m.shape[1]) - k * W) / c, 0, F.shape[1] - 1).astype(int); return np.where(F[i][:, j] > 0, m, 0).astype("u1")
def seams(m, run=65, least=2.5):
    """a map's own seams taken out: lines one pixel wide, dead straight along a row or a column, where the blocks it was made of meet. No stroke and no fibre is one pixel wide over 2.4 mm. Returns the map and the share of it that was mended"""
    a = m.astype("f4"); n = 0
    for t in (0, 1):
        a = a.T if t else a; k = a > 0; d = np.zeros_like(a); c = a[:, 2:-2]; n1 = (a[:, 1:-3] + a[:, 3:-1]) / 2; n2 = (a[:, :-4] + a[:, 4:]) / 2; d[:, 2:-2] = np.where(k[:, 2:-2] & k[:, 1:-3] & k[:, 3:-1] & k[:, :-4] & k[:, 4:], c - n1 - (n1 - n2) / 3, 0)   # a smooth bend gives 0 here
        w = nd.uniform_filter1d(np.sign(d) * (np.abs(d) > 1), run, axis=0); v = nd.uniform_filter1d(d, run, axis=0)
        z = np.abs(v); top = z >= nd.maximum_filter1d(z, 5, axis=1); s = (np.abs(w) > .7) & (z > least) & top   # the line itself: its neighbours bend too, the other way
        s = nd.maximum_filter1d(s, run, axis=0) & (np.abs(nd.uniform_filter1d(d, 9, axis=0)) > 1) & k; s[:, 0] = s[:, -1] = False; b = a.copy(); b[:, 1:-1] = np.where(s[:, 1:-1] & k[:, :-2] & k[:, 2:], (a[:, :-2] + a[:, 2:]) / 2, a[:, 1:-1]); n += int((b != a).sum()); a = b.T if t else b
    return np.where(m > 0, np.maximum(1, np.round(a)), 0).astype("u1"), n / max(1, (m > 0).sum())
def one(a):
    f, nm, hand, up, use, out, least, free, loose = a; m = np.asarray(Image.open(f))
    if free: m = open_ground(m, f, free, hand)
    m, _ = seams(m); m = m[::-1, ::-1] if up else m; m = m[:m.shape[0] // 2 * 2, :m.shape[1] // 2 * 2]; S, T, Y, X = plain(m, 80, .3) if loose else plain(m); W = windows(m, S, Y, X, least, .6, 32) if loose else windows(m, S, Y, X, least)
    if len(W) < 12: return None
    y0, y1 = max(0, min(w[0] for w in W) - 320) // 2 * 2, min(m.shape[0], max(w[0] for w in W) + P + 320) // 2 * 2; x0, x1 = max(0, min(w[1] for w in W) - 320) // 2 * 2, min(m.shape[1], max(w[1] for w in W) + P + 320) // 2 * 2; m = np.ascontiguousarray(m[y0:y1, x0:x1]); m.tofile(f"{out}/{nm}.u8")
    open(f"{out}/{nm}.win", "w", newline="\n").write("".join("%d %d %.4f\n" % (y - y0, x - x0, s) for y, x, s in W)); subprocess.run([os.environ["INK2D"], "thin", f"{out}/{nm}.u8", str(m.shape[0]), str(m.shape[1]), f"{out}/{nm}.ln", "--threads", "2"], check=True)
    return nm, hand, m.shape[0], m.shape[1], use, len(W), round(sum(w[2] for w in W), 2), y0, x0, float(np.median(T[S > least])) if (S > least).any() else 0
def main():
    maps, out, tab = sys.argv[1:4]; a = sys.argv; only = a[a.index("--only") + 1].split(",") if "--only" in a else None; os.makedirs(out, exist_ok=True); J = []
    for l in open(tab, encoding="utf8"):
        if l[0] in "#\n": continue
        v = l.rstrip("\n").split("\t")
        if v[1] not in ("learn", "open", "sample") or (only and v[0] not in only): continue
        for f in sorted(glob.glob(f"{maps}/{v[0]}-*.png")):
            k = f[-7:-4]
            if v[4] != "-" and k not in v[4].split(","): continue
            J.append((f, f"{v[0]}-{k}", v[0], int(v[2]), "judge" if v[1] == "sample" or k in v[3].split(",") else "learn", out, float(v[5]), None if v[1] != "learn" else a[a.index("--free") + 1] if "--free" in a else None, v[1] == "open"))
    with Pool(int(os.environ.get("JOBS", 6))) as q: R = [r for r in q.imap(one, J, chunksize=1) if r]
    with open(out + "/pieces.tsv", "w", newline="\n") as f: f.write("# name hand ny nx use windows weight top left line_mm\n"); [f.write("\t".join(map(str, r)) + "\n") for r in R]
    for h in sorted({r[1] for r in R}): print(h, *["%s: %d pieces %d windows %.0f |" % (u, sum(1 for r in R if r[1] == h and r[4] == u), sum(r[5] for r in R if r[1] == h and r[4] == u), sum(r[6] for r in R if r[1] == h and r[4] == u)) for u in ("learn", "judge")])
if __name__ == "__main__": main()
