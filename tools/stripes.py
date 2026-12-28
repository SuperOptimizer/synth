"""stripes.py NAME=LIST ..     the grain of solid papyrus, on drawn boxes and boxes of real scans alike: does it run in stripes along the sheet or stand in clouds without a direction. LIST: a file of box folders

Only cubes of 384 um without gaps count (at most OPEN, .10, of the voxels under half way from air to papyrus). The grey is cut off at half way below and at 1.4 above, so that neither the last gaps nor grit speak. In them:
  band     what lies between blurs of 14 and 58 um (width at half height), waves of 33 to 134 um; at 9.6 um 3.4 to 14 voxels
  across   share of the band's slope that points across the sheet: largest part of its structure tensor over 96 um (1/3: no direction)
  fibre    the smallest part of the same tensor (1/3: none; the smaller, the more the fibres run one way)
  lead     how alike the band is with itself 48 um further along its least changing way, less the same across the sheet
  clouds   spread of what the wide blur leaves inside a cube, over the band's own spread; and the band's spread over papyrus less air. Long stripes leave something in the wide blur too: read it together with lead
Air is the darkest 3 % point of all boxes of one scan (drawn ones: of one look): a solid box has none of its own. Papyrus is the middle of what lies over half way, a box each; a box far darker than its scan's others holds none and is left out. Means over a scan, then over scrolls or looks; +-: their scatter over the root of their number. Lists that share scrolls are also compared scroll by scroll (drawn boxes are called LOOK_sROLL_..., LOOK beginning with the scroll)."""
import sys, os, numpy as np
from multiprocessing import Pool
from scipy.ndimage import gaussian_filter as G, map_coordinates
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import boxes
CUBE, EDGE, FW, SIDE, OPEN = 384., 70., 2.3548, 256, float(os.environ.get("OPEN", .10))   # of a wider box the middle 256 voxels, for memory's sake
def read(f):   # the boxes of a list, without the real ones in which the holder or its filling stands (data/critic-leave.txt)
    out = {l.strip() for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "critic-leave.txt"), encoding="utf-8") if l.strip() and l[0] != "#"}; L = [l.strip() for l in open(f) if l.strip()]; K = [d for d in L if os.path.basename(os.path.normpath(d)) not in out]
    if len(K) < len(L): print(f"{f}: {len(L) - len(K)} boxes with the holder in them left out", file=sys.stderr)
    return K
def key(d, t): return (t["real"][0].split("/")[0], t["real"][0]) if "real" in t else (os.path.basename(d).split("_")[0], os.path.basename(d).rsplit("_s", 1)[0])
def load(d):
    t = boxes.head(d); n = [int(x) for x in t["n"][:3]]; c = [max(0, (x - SIDE) // 2) for x in n]; return t, float(t["um"][0]), np.array(np.memmap(d + "/ct.u8", "u1", "r", shape=tuple(n))[tuple(slice(o, o + SIDE) for o in c)])
def ends(d):   # a box's own air and papyrus: the darkest 3 %, and the middle of what lies over half way
    t, um, v = load(d); w = v[v > 0][::7].astype("f4")
    if len(w) < 1000: return key(d, t), 255., 0.
    a, p = np.percentile(w, 3), np.percentile(w, 90)
    for _ in range(6): p = np.median(w[w > .5 * (a + p)])
    return key(d, t), a, p
def one(a):
    d, air, pap = a; t, um, v = load(d); v = v.astype("f4"); ok = v > 0
    if ok.mean() < .2 or pap == 0: return key(d, t), []
    half = air + .5 * (pap - air); bad = G((~ok | (v < half)).astype("f4"), 0) > .5; out = G((~ok).astype("f4"), 1) > .3
    g = np.clip(np.where(ok, v, pap), half, air + 1.4 * (pap - air)); lo = G(g, 58 / FW / um); b = G(g, 14 / FW / um) - lo; s = np.gradient(b); W = 96 / FW * 1.0 / um
    J = np.empty(v.shape + (3, 3), "f4")
    for i in range(3):
        for j in range(i, 3): J[..., i, j] = J[..., j, i] = G(s[i] * s[j], W)
    c, e = int(round(CUBE / um)), int(round(EDGE / um)); R = []; rng = np.random.default_rng(1)
    st = [np.linspace(e, x - e - c, max(1, int(np.ceil((x - 2 * e - c) / (c * .75))) + 1)).astype(int) if x >= 2 * e + c else [] for x in v.shape]
    for z in st[0]:
        for y in st[1]:
            for x in st[2]:
                q = (slice(z, z + c), slice(y, y + c), slice(x, x + c))
                dark = bad[q].mean()
                if dark > OPEN or out[q].any() or b[q].std() < 1e-3: continue
                p = np.stack([rng.integers(0, c, 1500) + o for o in (z, y, x)], 1); w, E = np.linalg.eigh(J[tuple(p.T)].astype("f8")); f = w / w.sum(1, keepdims=True)
                at = lambda k, um_: map_coordinates(b, (p + E[:, :, k] * um_ / um).T, order=1, mode="nearest"); b0 = b[tuple(p.T)]; r = lambda k, L: float(np.mean([np.corrcoef(b0, at(k, S * L))[0, 1] for S in (1, -1)]))
                R.append((f[:, 2].mean(), f[:, 0].mean(), r(0, 48.) - r(2, 48.), lo[q].std() / b[q].std(), b[q].std() / (pap - air), lo[q].std() / (pap - air), r(0, 24.), r(0, 48.), r(0, 96.), r(1, 48.), r(2, 24.), r(2, 48.), dark))
    return key(d, t), R
NAMES = ("across", "fibre", "lead", "clouds/band", "band", "clouds", "alike along .024", ".048", ".096", "second way .048", "across .024", ".048", "dark")
def table(L, P, name=""):
    E = P.map(ends, L); air, top = {}, {}
    for k, a, p in E: air[k], top[k] = min(a, air.get(k, 255.)), max(p, top.get(k, 0.))
    D = {}; Q = []
    for d, (k, a, p) in zip(L, E):
        if p - air[k] < .6 * (top[k] - air[k]): print(f"left out, no papyrus as bright as in the scan's other boxes: {os.path.basename(d)}", file=sys.stderr)
        else: Q.append((d, air[k], p))
    for k, r in P.map(one, Q, chunksize=1): D.setdefault(k, []).extend(r)
    if os.environ.get("DUMP"): np.savez(f"{os.environ['DUMP']}-{name}.npz", scroll=[k[0] for k, r in D.items() for _ in r], scan=[k[1] for k, r in D.items() for _ in r], x=np.array([a for r in D.values() for a in r], "f4"))
    S = {}
    for (scroll, _), r in D.items():
        if r: S.setdefault(scroll, []).append((np.mean(r, 0), len(r)))
    return {s: (np.mean([a for a, _ in x], 0), sum(n for _, n in x)) for s, x in S.items()}
def main():
    A = {}
    with Pool(int(os.environ.get("NP", 4))) as P:
        for a in sys.argv[1:]:
            n, f = a.split("=", 1); A[n] = table(read(f), P, n)
    print("%-28s %5s " % ("", "cubes") + " ".join(f"{x:>11s}" for x in NAMES)); M = {}
    for n, T in A.items():
        if os.environ.get("EACH"):
            for s, (m, c) in sorted(T.items()): print("  %-26s %5d " % (s[:26], c) + " ".join("%11.3f" % x for x in m))
        X = np.array([m for m, _ in T.values()]); M[n] = X.mean(0), X.std(0, ddof=1) / len(X) ** .5 if len(X) > 1 else X.mean(0) * np.nan
        print("%-28s %5d " % (f"{n}: {len(X)} scrolls/looks", sum(c for _, c in T.values())) + " ".join("%11.3f" % x for x in M[n][0])); print("%-28s %5s " % ("  +-", "") + " ".join("%11.3f" % x for x in M[n][1]))
    first = next(iter(M))
    for n in M:
        if n != first:
            c = [s for s in A[n] if s in A[first]]
            if len(c) > 2: X = np.array([A[n][s][0] - A[first][s][0] for s in c]); e = X.std(0, ddof=1) / len(X) ** .5; print("%-28s %5s " % (f"  scroll by scroll, {len(c)}", "") + " ".join("%+11.3f" % x for x in X.mean(0))); print("%-28s %5s " % ("  in errors", "") + " ".join("%+11.1f" % x for x in X.mean(0) / e))
            print("%-28s %5s " % (f"{n} less {first}, errors", "") + " ".join("%+11.1f" % x for x in (M[n][0] - M[first][0]) / np.hypot(M[n][1], M[first][1])))
if __name__ == "__main__": main()
