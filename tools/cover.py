"""cover.py: what does a critic hold on to? One property at a time is covered in the boxes, and a finished critic judges them again: how far its score falls is how much of its judgement hangs on that (docs/critic.md).

cover.py make LIST OUT --levels STYLES.tsv --what none,air,.. [--side 192] [--fold 0,1] [--procs 3]      LIST: as critic.py deal writes it. OUT/WHAT/list and boxes: the middle --side^3 of each, changed
cover.py read OUT --what ..  [--by scroll]                                                               the table: OUT/WHAT/K/unseen.f32 as critic score wrote them, against OUT/none

Covered in both kinds alike, so that neither has it any more:
  air     the grain and all else in air more than 2 voxels from papyrus: one grey
  specks  all that is brighter than 98 of 100 voxels of the look's real papyrus: cut off there
  pores   dark places inside sheets, under half way to papyrus and narrower than about 5 voxels: raised to .8
  grain   everything finer than 4 voxels inside sheets, more than 2 voxels under their faces
  bandA-B of that detail only what lies between a blur of A and one of B voxels (widths at half height; band0-1.5, band1.5-3, ..)
  flip    that grain taken out, turned through the middle of every cube of 32 voxels and put back: strength and directions stay, its link with the coarser picture goes
  turn    the same, but turned by 90 degrees about an axis (each cube its own): the directions go too. Read both in solid places, and `turn` against `flip`
  rims    the faces of the sheets, 2 voxels to either side: smoothed by 1.5 voxels
  all     all of these
Evened out, ours alone brought to what the real boxes of the same look have:
  greys   how often each grey comes inside papyrus
  power   the strength of detail inside papyrus, wave by wave from 24 voxels down
  even    both, greys last
A finished critic never saw covered boxes, so a fall can also be its confusion: for what comes out on top a fresh critic has to say it again. The last two columns say how far each kind's mean answer moved (logits; up: more like ours)."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import boxes
import os, re, sys, multiprocessing as mp
import numpy as np
from scipy import ndimage as nd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import critic as cr
BOTH, OURS = ("air", "specks", "pores", "grain", "rims"), ("greys", "power", "even")
g = lambda a, s: nd.gaussian_filter(a, s, mode="nearest")
def arg(k, d=None): return sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
def levels(p): return {l.split("\t")[0]: (float(l.split()[-3]), float(l.split()[-1])) for l in open(p, encoding="utf-8") if l.strip() and l[0] != "#"}   # `air A papyrus P` ends each line of `paint styles`
def key(s): return cr.scroll(s) + s[s.rfind("_"):]
def load(d, side):   # the middle of the box
    t = [l.split() for l in boxes.lines(d) if l.strip()]; n = [int(v) for v in next(l for l in t if l[0] == "n")[1:4]]; m = [min(side, v) // 16 * 16 for v in n]; o = [(a - b) // 2 // 16 * 16 for a, b in zip(n, m)]
    v = np.memmap(d + "/ct.u8", np.uint8, "r", shape=tuple(n)); return np.array(v[tuple(slice(a, a + b) for a, b in zip(o, m))]), t, n, o
def rel(u, l): return (u.astype(np.float32) - l[0]) / (l[1] - l[0])
P = 64; HW = np.hanning(P).astype(np.float32); HW = HW[:, None, None] * HW[None, :, None] * HW[None, None, :]
def rad(shape): f = [np.fft.fftfreq(n) for n in shape[:2]] + [np.fft.rfftfreq(shape[2])]; return np.sqrt(f[0][:, None, None] ** 2 + f[1][None, :, None] ** 2 + f[2][None, None, :] ** 2)
EDGE = 1 / np.array([24, 16, 12, 8, 6, 5, 4, 3.3, 2.8, 2.4, 2.0]); BIN = np.digitize(rad((P, P, P)), EDGE).ravel(); CNT = np.bincount(BIN, minlength=len(EDGE) + 1)
def stats(job):   # of one box: how often each grey comes inside papyrus, and the power of solid windows
    d, lv, side = job; u, *_ = load(d, side); a = rel(u, lv); m = g(a, 1.5) > .5; h = np.histogram(a[m & (u > 0)], np.linspace(-.7, 2.5, 321))[0]; r = np.random.default_rng(1); p = []
    for _ in range(60):
        if len(p) == 4: break
        q = tuple(slice(o, o + P) for o in (int(r.integers(0, n - P + 1)) for n in a.shape))
        if m[q].mean() < .97: continue
        w = (a[q] - a[q].mean()) * HW; p.append(np.bincount(BIN, (np.abs(np.fft.rfftn(w)) ** 2).ravel(), minlength=len(EDGE) + 1) / CNT)
    return h, p
def moved(d, turn, B=32):   # the grain of every cube, put back otherwise
    o = np.empty_like(d); r = np.random.default_rng(2)
    for z in range(0, d.shape[0], B):
        for y in range(0, d.shape[1], B):
            for x in range(0, d.shape[2], B):
                q = (slice(z, z + B), slice(y, y + B), slice(x, x + B)); k = int(r.integers(3)); o[q] = np.rot90(d[q], 1 + 2 * int(r.integers(2)), ((0, 1), (0, 2), (1, 2))[k]) if turn else d[q][::-1, ::-1, ::-1]
    return o
def cover(a, what, st):
    m = g(a, 1.5) > .5; far = nd.distance_transform_edt(~m) > 2 if what in ("air", "all") else None; deep = nd.distance_transform_edt(m) if what in ("grain", "all") else None; b = a.copy()
    if what in ("pores", "all"): b = np.where(nd.binary_closing(m, nd.generate_binary_structure(3, 1), iterations=2) | m, b + np.clip((.55 - g(b, .7)) * 10, 0, 1) * np.maximum(.8 - b, 0), b)
    if what in ("specks", "all"): b = np.minimum(b, st["top"])
    if what in ("grain", "all"): s = np.clip(deep - 2, 0, 1); b = b + s * (g(b, 4 / 2.355) - b)
    if what in ("rims", "all"): e = m ^ nd.binary_erosion(m); s = np.clip(3 - nd.distance_transform_edt(~e), 0, 1); b = b + s * (g(b, 1.5) - b)
    if what in ("air", "all"): b = np.where(far, 0, b)
    if what in ("flip", "turn"): s = np.clip(nd.distance_transform_edt(m) - 2, 0, 1); d = s * (b - g(b, 4 / 2.355)); b = b - d + s * moved(d, what == "turn")
    if what.startswith("band"):
        lo, hi = (float(v) / 2.355 for v in what[4:].split("-")); s = np.clip(nd.distance_transform_edt(m) - 2, 0, 1); b = b - s * ((g(b, lo) if lo else b) - g(b, hi))
    if what in ("power", "even") and st["gain"] is not None:
        c = np.r_[1 / 32, np.sqrt(EDGE[:-1] * EDGE[1:]), .5]; k = rad(a.shape); q = np.interp(k, c, st["gain"]); f = np.fft.irfftn(np.fft.rfftn(b) * q, a.shape).astype(np.float32); s = np.clip(g(m.astype(np.float32), 1) * 2 - 1, 0, 1); b = b + s * (f - b)
    if what in ("greys", "even"):
        x = np.linspace(-.7, 2.5, 321); mid = (x[1:] + x[:-1]) / 2; h = np.histogram(b[m], x)[0] if what == "even" else st["ours"]; c = (np.cumsum(h) - h / 2) / h.sum(); w = (np.cumsum(st["real"]) - st["real"] / 2) / st["real"].sum(); y = np.interp(c, w, mid)
        s = np.clip(g(m.astype(np.float32), 1) * 2 - 1, 0, 1); b = b + s * (np.interp(b, mid, y).astype(np.float32) - b)
    return b
def one(job):
    kind, d, lv, st, whats, out, side = job; u, t, n, o = load(d, side); a = rel(u, lv); um = [float(l[1]) for l in t if l[0] == "um"][0]
    for w in whats:
        e = f"{out}/{w}/{kind}/{os.path.basename(d)}"; os.makedirs(e, exist_ok=True); b = u
        if w in BOTH + ("all",) or w.startswith("band") or w in ("flip", "turn") or (w in OURS and kind == 1): b = np.clip(np.rint(cover(a, w, st) * (lv[1] - lv[0]) + lv[0]), 0, 255).astype(np.uint8); b[u == 0] = 0
        b.tofile(e + "/ct.u8")
        with open(e + "/box.txt", "w", newline="\n") as f:
            for l in t:
                if l[0] == "n": l = ["n"] + [str(v) for v in u.shape]
                if l[0] == "org": l = ["org"] + ["%.6g" % (float(v) + q * um / 1e3) for v, q in zip(l[1:4], o)]
                f.write(" ".join(l) + "\n")
def make():
    lst, out = sys.argv[2:4]; lv = levels(arg("--levels")); whats = arg("--what", "none").split(","); side = int(arg("--side", 192)); K = arg("--fold"); K = K and K.split(",")
    L = [l.rstrip("\n").split("\t") for l in open(lst)]; L = [l for l in L if K is None or l[1] in K]; near = {key(s): s for s in lv}; lev = lambda s: lv[s if s in lv else near[key(s)]]; no = sorted({l[2] for l in L if l[2] not in lv and key(l[2]) not in near})
    if no: print("no levels, left out:", *no); L = [l for l in L if l[2] not in no]
    with mp.get_context("spawn").Pool(int(arg("--procs", 3))) as pool:
        S = {}
        if any(w in OURS + ("specks", "all") for w in whats):
            for l, r in zip(L, pool.imap(stats, [(l[3], lev(l[2]), side) for l in L])): S.setdefault((l[0], key(l[2])), []).append(r)
        def st(k):
            q = {}; every = lambda kind: [r for (a, _), v in S.items() if a == kind for r in v]
            if not S: return {}
            for kind, nm in (("0", "real"), ("1", "ours")):
                v = S.get((kind, k), []); h = sum((r[0] for r in v), np.zeros(320)); q[nm] = h + 1e-3 * sum(r[0] for r in every(kind)) / len(every(kind)) + 1e-6; p = [x for r in v for x in r[1]]; q[nm + "p"] = np.mean(p, 0) if len(p) >= 3 else None
            if q["realp"] is None or q["oursp"] is None: 
                A = [[x for r in every(kind) for x in r[1]] for kind in "01"]   # too little solid ground in this look: as in all of them
                if min(map(len, A)) == 0: q["gain"] = None; return q
                q["realp"], q["oursp"] = (np.mean(x, 0) for x in A)
            q["gain"] = np.r_[1, np.clip(np.sqrt(q["realp"][1:] / q["oursp"][1:]), .33, 3)]; return q
        ST = {k: st(k) for k in {key(l[2]) for l in L}}
        for q in ST.values():
            if q: c = np.cumsum(q["real"]); q["top"] = -.7 + (np.searchsorted(c, .98 * c[-1]) + 1) * .01
        if any(w in ("power", "even") for w in whats): print("too little solid ground to compare the power of waves:", *([k for k, q in ST.items() if q.get("gain") is None] or ["nowhere"]))
        jobs = [(int(l[0]), l[3], lev(l[2]), ST[key(l[2])], whats, out, side) for l in L]
        for _ in pool.imap_unordered(one, jobs): pass
    for w in whats: cr.write(f"{out}/{w}/list", [(l[0], l[1], l[2], f"{out}/{w}/{l[0]}/{os.path.basename(l[3])}") for l in L])
def read():
    out = sys.argv[2]; whats = [w for w in arg("--what", "").split(",") if w and w != "none"]; by = arg("--by", "scan") == "scroll"
    from statistics import NormalDist
    dp = lambda v: 2 ** .5 * NormalDist().inv_cdf(min(max(v, 1e-6), 1 - 1e-6))   # the distance of the two kinds in their own spread: goes on growing where the score is near 1
    def mean(w, k, sh):   # the mean answer (a logit, over 0: ours) of each kind, by the places' weight
        v = []
        for d in cr.runs(f"{out}/{w}"):
            f = cr.Fold(d, share=sh); y = f.r[:, 7] > 0; q = y == (k == 1); v.append(np.average(f.r[q, 4], weights=f.r[q, 6] + 1e-12))
        return np.mean(v)
    for name, sh in (("solid", (.95, 1.01)), ("layered", (.3, .95)), ("all", (0, 1.01))):
        R = []
        for w in whats: m, q, d, e = cr.pair(f"{out}/{w}", f"{out}/none", sh, by_scroll=by); R.append((d, w, m, q, e, *(mean(w, k, sh) - mean("none", k, sh) for k in (0, 1))))
        print(f"{name} places: untouched {R[0][3]:.3f}, distance {dp(R[0][3]):.2f}\n{'covered':10s} score   less by          distance   real moved  ours moved")
        for d, w, m, q, e, a, b in sorted(R): print(f"{w:10s} {m:.3f}   {d:+.3f} +- {e:.3f}   {dp(m):.2f}       {a:+.2f}       {b:+.2f}")
if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[1] not in ("make", "read"): sys.exit(__doc__)
    make() if sys.argv[1] == "make" else read()
