"""measure.py MAPS SCROLLS.tsv OUT.tsv [--free DIR] [--only A,B]: the measures of a hand and its pages, out of the ink maps, without reading a letter: line distance, letter height, slant, width of strokes, column step and gap, tilt of the lines.
MAPS, SCROLLS.tsv, --free: as tools/text/prep.py; a scroll that is learnt from is not measured without the list of its closed ground.
Lines: windows of 24 x 8 mm; how alike the share of marked papyrus is to itself so many mm further down. The plainest fifth of a scroll's windows speak for it. Height: the same share laid over itself line by line, width of its hump at half height (feet to heads
of the letters without tails). Slant: the mean lean of stroke edges within 30 degrees of upright; slanted letters keep edges of other leans, so that it is stretched as pages of ours with slants of -10, 0 and 10 ask for. Good to 3 degrees: which letters stand there matters. Height: with about two thirds of the pen's width in it. Strokes: four times the mean distance of a marked place from the stroke's edge.
Columns: along the strip the share of marked papyrus rises and falls with the columns; the likeness with itself moved on gives the step, and the share of a step where little is marked the gap. OUT: one line a scroll; `-` where the peak stands out too
little to be a measure (lines .35, columns .25, and likeness .08)."""
import glob, os, sys
import numpy as np
from PIL import Image
from scipy import ndimage as nd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import prep
Image.MAX_IMAGE_PIXELS = None; U = .037448; HT, WD = 640, 216
def along(d, k, n):
    d = np.where(k, d - d[k].mean(), 0); f = lambda a, b: np.array([(a[:len(a) - i] * b[i:]).sum() for i in range(n)]); k = k.astype(float); return f(d, d), np.sqrt(np.maximum(f(d * d, k) * f(k, d * d), 1e-9))
def top(z, p): q = z[p - 1] - 2 * z[p] + z[p + 1] if 0 < p < len(z) - 1 else 0; return p + (.5 * (z[p - 1] - z[p + 1]) / q if q else 0)
def window(p, k):
    """one window: how far the line peak stands out, line distance, height of the hump (pixels)"""
    n = k.sum(1); r = nd.gaussian_filter1d((np.clip((p - .4) / .3, 0, 1) * k).sum(1) / np.maximum(n, 1), 3); K = n > WD // 3
    if K.sum() < HT * .8: return None
    A, B = along(r, K, 300); z = A / B; pk = [j for j in range(75, 290) if z[j] >= z[j - 1] and z[j] > z[j + 1]]
    if not pk or max(z[j] for j in pk) <= 0: return None
    # every second line is as good a likeness as every line: the first peak that is nearly as high as the highest
    i = next(j for j in pk if z[j] >= .75 * max(z[q] for q in pk)); s = z[i] - z[20:i].min(); L = top(z, i)
    if i in (75, 289) or s < .35: return None
    b = (np.arange(HT) / L % 1 * 40).astype(int); h = np.bincount(b[K], r[K], 40) / np.maximum(np.bincount(b[K], minlength=40), 1); h = np.roll(h, 20 - int(np.angle((h * np.exp(2j * np.pi * np.arange(40) / 40)).sum()) / 2 / np.pi * 40)); lo, hi = np.sort(h)[:8].mean(), np.sort(h)[-8:].mean(); u = h > (lo + hi) / 2; a = c = 20
    while a > 0 and u[a - 1]: a -= 1
    while c < 39 and u[c + 1]: c += 1
    return s, L, (c - a + 1) / 40 * L
def main():
    a = sys.argv; maps, out = a[1], a[3]; free = a[a.index("--free") + 1] if "--free" in a else None; only = a[a.index("--only") + 1].split(",") if "--only" in a else None
    f0 = open(out, "w", newline="\n"); f0.write("# lengths in mm, slant in degrees to the right; made by tools/text/measure.py from our ink maps\n# scroll\twindows\tstands_out\tline\tline_spread\theight\tslant\tstroke\tstep\tstep_stands_out\tcgap\twritten\n")
    for l in open(a[2], encoding="utf8"):
        v = l.split()
        if l[0] == "#" or v[1] not in ("learn", "open", "sample") or (only and v[0] not in only): continue
        if v[1] == "learn" and not (free and os.path.exists(f"{free}/{v[0]}.npy")): print(v[0], "left out: no list of its closed ground (--free)"); continue
        R = []; M = []; num, den = 0., 0.
        for f in sorted(glob.glob(f"{maps}/{v[0]}-*.png")):
            m = np.asarray(Image.open(f))
            if v[1] == "learn": m = prep.open_ground(m, f, free, v[0])
            m = m[::-1, ::-1] if int(v[2]) else m; p = np.where(m > 0, (m.astype("f4") - 1) / 254, .22); k = m > 0; M.append((p, k))
            for y in range(0, m.shape[0] - HT + 1, 160):
                for x in range(0, m.shape[1] - WD + 1, WD):
                    w = np.s_[y:y + HT, x:x + WD]
                    if k[w].mean() < .6 or (p[w] > .6).mean() < .012: continue
                    q = window(p[w], k[w])
                    if q: R.append((*q, len(M) - 1, y, x))
        if len(R) < 8: print(v[0], "too few plain lines", len(R)); continue
        s = np.array([r[0] for r in R]); B = [r for r in R if r[0] >= np.quantile(s, .8)]; L = np.array([r[1] for r in B]); H = np.array([r[2] for r in B]); sl = sw = ar = es = 0.
        for _, _, _, n, y, x in B:
            p = M[n][0][y:y + HT, x:x + WD]; g = nd.gaussian_filter(p, 1.5); gy, gx = np.gradient(g); e = np.hypot(gx, gy); t = np.degrees(np.arctan2(gy * np.sign(gx), np.abs(gx))); u = (np.abs(t) < 30) & (e > .04); sl += (t * e)[u].sum(); sw += e[u].sum(); d = nd.distance_transform_edt(p > .5); ar += (d > 0).sum(); es += d.sum()
        wr = []
        for n, (p, k) in enumerate(M):   # columns: the share marked, over the height where lines were found
            yy = [r[4] for r in R if r[3] == n]
            if len(yy) < 8: continue
            y0, y1 = int(np.quantile(yy, .05)), int(np.quantile(yy, .95)) + HT; wr.append((y1 - y0) * U); c = p.shape[1] // 8; q = (p[y0:y1, :c * 8] > .5).reshape(-1, c, 8).sum((0, 2)); kk = k[y0:y1, :c * 8].reshape(-1, c, 8).sum((0, 2)); K = kk > .5 * 8 * (y1 - y0)
            if K.sum() < 300: continue
            d = nd.gaussian_filter1d(q / np.maximum(kk, 1), 3); d = d - nd.gaussian_filter1d(np.where(K, d, d[K].mean()), 250); A, E = along(d, K, min(460, c - 50)); num = num + np.pad(A, (0, 460 - len(A))); den = den + np.pad(E, (0, 460 - len(E)))
        st = so = cg = None
        if np.ndim(num):
            z = num / np.maximum(den, 1e-9); i = 110 + int(z[110:430].argmax()); so = z[i] - z[20:i].min()
            if so >= .25 and z[i] >= .08 and i not in (110, 429):
                # a box wave's likeness falls in a straight line until it is moved by the narrower of gap and column
                st = top(z, i) * 8 * U; j = 4 + int((z[4:i // 2] < z[4:i // 2].min() + .1 * (z[4] - z[4:i // 2].min())).argmax()); cg = j * 8 * U
        o = "%s\t%d\t%.2f\t%.2f\t%.2f\t%.2f\t%.1f\t%.2f\t%s\t%s\t%s\t%.0f" % (v[0], len(R), np.median([r[0] for r in B]), np.median(L) * U, (np.quantile(L, .75) - np.quantile(L, .25)) * U, np.median(H) * U, 2.4 * (.7 - -sl / max(sw, 1e-9)), 4 * es / max(ar, 1) * U, "%.0f" % st if st else "-", "%.2f" % so if so is not None else "-", "%.0f" % cg if cg else "-", np.median(wr) if wr else 0); f0.write(o + "\n"); f0.flush(); print(o, flush=True)
if __name__ == "__main__": main()
