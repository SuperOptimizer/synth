"""seams.py --real DIR.. --made DIR.. [--json OUT.json]      how sheets lie on each other and where they are broken: real boxes beside drawn ones, by the picture alone, no labels
A box's scan is its folder's name up to _rN, _sROLL_N. Every figure is taken a box at a time; the table has the middle over a scan's boxes, and of those 10/50/90 % over the scans; at the end where ours stand among the real scans, %
(0: under all, 100: over all). Boxes of about 9.6 um; finer ones are averaged down. Boxes with the holder in them (data/critic-leave.txt) are left out.

Along the sheets' normal, on the mean of five lines within 30 um, smoothed over 8 um, a seam is a dip of .12 and more of the step from air to papyrus, no two nearer than 90 um. What lies between two such dips is a run.
Sheets that touch lie some 135 um from middle to middle, so a run of 1.6 times that and more is two sheets or more without a seam to be seen.
    next_10 _50 _90   one distance between seams over the one before
    touch             of all pairs of neighbours, seen or not: no air between them (the dip leaves .3 of papyrus and more), %
    touch_50 _90      how long such a contact runs along the sheet, in the slice, mm (up to 1 mm to either side)
    dip_10 _50 _90    how deep the seams are that can be seen: 0 none, 1 down to air
    none              of all pairs: no seam to be seen, %
    none_50 _90       how long such a stretch runs, mm
    slits, breaks     a cm of sheet, in the slice: a piece splits in two; a piece ends in air (measure.py's pt_split_s, pt_end_s)"""
import json, os, re, sys, numpy as np
from multiprocessing import Pool
from scipy import ndimage as nd
from scipy.signal import find_peaks
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measure as M
from critic import left_out, scan
S0, KEYS = 135., "next_10 next_50 next_90 touch touch_50 touch_90 dip_10 dip_50 dip_90 none none_50 none_90 slits breaks".split()
def one(d, n=3000, walkers=700):
    U, um = M.boxof(d); v = np.array(U).astype(np.float32); k = max(1, round(9.6 / um)); v = M.down(v, k) if k > 1 else v; um *= k; s = nd.gaussian_filter(v, 8 / um); T = M.otsu(np.bincount(s[v > 0].ravel()[::5].astype(np.uint8), minlength=256)); far = nd.minimum_filter((s < T) & (v > 0), 3)
    pap = np.median(s[s >= T][::7]); air = np.median(s[far][::3]) if far.sum() > 2000 else np.percentile(s[v > 0][::7], 1); g = (v - air) / (pap - air); D = M.Dirs(v); rng = np.random.default_rng(3); st = .75; h = int(420 / um / st); t = np.arange(-h, h + 1) * st; near = int(90 / um / st); mid = h; R = {}; lim = int(450 / um) + 2; box = np.array(v.shape) - 1
    Q = np.argwhere((s >= T)[(slice(lim, -lim),) * 3]) + lim
    if len(Q) < 3000: return R
    Q = Q[rng.integers(0, len(Q), n)].astype(np.float32); N, coh = D(Q); Q, N = Q[coh > .4], N[coh > .4]; c = M.tang(N)[1]
    def dips(q, m, e):   # for every line: where its seams are, and how deep
        b = np.cross(m, e); x = np.mean([M.samp(g, (q + (i * e + j * b) * 30 / um)[:, None] + t[None, :, None] * m[:, None]) for i, j in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))], 0); x = nd.gaussian_filter1d(x, 6 / um / st, axis=1); out = []
        for y in x:
            p, _ = find_peaks(-y, distance=near, prominence=.12); e_ = np.r_[0, p, len(y) - 1]; top = np.array([y[a:b_ + 1].max() for a, b_ in zip(e_[:-1], e_[1:])]); out.append((p, 1 - y[p] / np.maximum(np.minimum(top[:-1], top[1:]), .2)))
        return out
    L = dips(Q, N, c); w = np.zeros(4); near_, deep, nw = [], [], []; solid = np.zeros(len(Q), bool); to = np.full(len(Q), -1)
    def run(p): i = np.searchsorted(p, mid, "right"); return (p[i - 1] if i else 0), (p[i] if i < len(p) else 2 * h), i
    for a, (p, z) in enumerate(L):
        lo, hi, i = run(p); l = (hi - lo) * st * um; more = max(0, round(l / S0) - 1); solid[a] = l >= 1.6 * S0; w += np.array([1, more, 0, 0]) / max(l, 60)
        if i < len(p): deep.append(z[i]); nw.append(1 / max(l, 60)); w[2] += (z[i] < .7) / max(l, 60); w[3] += 1 / max(l, 60); to[a] = p[i] if z[i] < .7 else -1
        if len(p) > 2: j = min(max(i, 1), len(p) - 2); near_.append((p[j + 1] - p[j]) / (p[j] - p[j - 1]))
    seen = w[2] / max(w[3], 1e-9) * w[0]; R |= dict(zip(KEYS[:3], M.pct(near_, [10, 50, 90]))); R["none"] = 100 * w[1] / (w[0] + w[1]); R["touch"] = 100 * (w[1] + seen) / (w[0] + w[1]); o = np.argsort(deep); cw = np.cumsum(np.array(nw)[o]); R |= dict(zip(("dip_10", "dip_50", "dip_90"), np.interp([.1, .5, .9], cw / cw[-1], np.array(deep)[o]).tolist()))
    def walk(idx, at, still):   # along the sheet to both sides until it is over; at: the place followed, steps of the line from the middle
        tot = np.zeros(len(idx))
        for sg in (-1, 1):
            q, m, e, y = Q[idx] + (at[idx, None] - mid) * st * N[idx], N[idx].copy(), sg * c[idx], np.ones(len(idx), bool)
            for _ in range(int(1000 / um / 3)):
                q[y] += 3 * e[y]; y &= ((q > lim) & (q < box - lim)).all(1)
                if not y.any(): break
                f = np.flatnonzero(y); mm, _c = D(q[f]); mm *= np.sign((mm * m[f]).sum(1) + 1e-9)[:, None]; m[f] = mm; ee = e[f] - (e[f] * mm).sum(1)[:, None] * mm; e[f] = ee / (np.linalg.norm(ee, axis=1)[:, None] + 1e-9)
                for a, (p, z) in zip(f, dips(q[f], m[f], e[f])):
                    ok, sh = still(p, z)
                    if ok: tot[a] += 3 * um / 1000; q[a] += sh * st * m[a]
                    else: y[a] = False
        return tot
    def shut(p, z):   # still no air between these two: the seam there, wherever it went within 50 um, is not open
        if not len(p): return True, 0
        i = np.argmin(abs(p - mid)); return (True, 0) if abs(p[i] - mid) * st * um > 50 else (z[i] < .7, p[i] - mid)
    def blind(p, z): lo, hi, _ = run(p); return (hi - lo) * st * um >= 1.6 * S0, 0
    for nm, idx, at, f in (("touch", np.flatnonzero(to >= 0)[:walkers], to, shut), ("none", np.flatnonzero(solid)[:walkers], np.full(len(Q), mid), blind)):
        if len(idx) >= 60: R |= dict(zip((nm + "_50", nm + "_90"), np.percentile(walk(idx, at, f), [50, 90]).tolist()))
    P = M.parting(v, um, T, v > 0, np.random.default_rng(2)); R["slits"], R["breaks"] = (10 * P.get(q, M.NAN) for q in ("pt_split_s", "pt_end_s")); return R
def main():
    a = sys.argv[1:]; out = a.pop(a.index("--json") + 1) if "--json" in a else None; a = [x for x in a if x != "--json"]
    if "--real" not in a or "--made" not in a: sys.exit(__doc__)
    i, j = a.index("--real"), a.index("--made"); real, made = (a[i + 1:j], a[j + 1:]) if i < j else (a[i + 1:], a[j + 1:i]); real = [d for d in real if os.path.basename(d.rstrip("/")) not in left_out()]
    with Pool(int(os.environ.get("NP", 6))) as p: F = dict(zip(real + made, p.imap(one, real + made)))
    if out: json.dump(F, open(out, "w"))
    G = {}
    for nm, B in (("real", real), ("made", made)):
        for d in B: G.setdefault(nm, {}).setdefault(scan(d), []).append([F[d].get(q, M.NAN) for q in KEYS])
    import warnings; warnings.simplefilter("ignore"); A, B = (np.array([np.nanmedian(x, 0) for x in G[nm].values()]) for nm in ("real", "made")); print(f"{len(real)} real boxes of {len(A)} scans, {len(made)} drawn ones of {len(B)}\n{'':10s}{'real 10/50/90 %':>24s}{'ours 10/50/90 %':>26s}{'ours among the real, %':>26s}")
    for i, q in enumerate(KEYS):
        x, y = A[:, i][np.isfinite(A[:, i])], B[:, i][np.isfinite(B[:, i])]
        if len(x) and len(y): r, m = np.percentile(x, [10, 50, 90]), np.percentile(y, [10, 50, 90]); print(f"{q:10s}" + "".join(f"{z:8.2f}" for z in r) + "  " + "".join(f"{z:8.2f}" for z in m) + f"{100 * np.mean(x < m[1]):16.0f}")
if __name__ == "__main__": main()
