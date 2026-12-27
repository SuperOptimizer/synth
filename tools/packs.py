"""packs.py: how many packs of sheets that lie one way a cross-section has, how large they are, and how sharply they meet: real scans and drawn slabs the same way, at 38 um
packs.py real OUT.tsv [--n 3] [--seed 1] [--keep DIR] [--scans STYLE ..] [--procs 4]    the raw scans of data/painter.tsv, two levels coarser, only through realbox.py and so vcbox.py: N heights drawn by seed; --keep: the layers stay there and are not fetched twice
packs.py made OUT.tsv NAME=BOX ..  [--procs 4]                                      boxes that hold the whole cross-section, at 19.2 um (halved here) or 38.4; or NAME=LAYERS.npy, layers at 38.4 um
  --win MM (both): not whole sections but squares of that side cut from them, those that lie inside the scroll for nine tenths; --pics DIR: the packs in colours
packs.py say OUT.tsv ..                                                             the table; --each: every scan
The sheets' direction is read as sections.py does, averaged over .3 mm, at every .15 mm inside the scroll. A pack: joined ground whose direction stays within 15 degrees to either side of one angle; the largest is taken first, then the largest of what is left, down to 1 mm2. An even roll gives packs too, six angles round it: what tells is their size and how they meet.
packs: a cm2; big: mean area, each place counted (mm2); three: the three largest, share of the section; small: ground in no pack of 1 mm2 (crumbled, or turning all the time); jump: degrees between the directions .5 mm to either side of a border between two packs, middle; sharp: borders with over 40, share; crease: mm of sharp borders a cm2; still: ground whose direction turns by less than 10 degrees within .8 mm, share"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import boxes
import os, sys, numpy as np
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from scipy import ndimage as nd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import critic as C, pressed as P, sections as G
KEYS = "packs big three small jump sharp crease still papyrus mm2".split()
WIN, PICS = float(C.arg(sys.argv, "--win", 0)), C.arg(sys.argv, "--pics", None)
def turn(a, b): d = abs(a - b) % 180; return np.minimum(d, 180 - d)
def layer(f, O, um, pic=None):   # f: greys of one layer; O: inside; -> a line of figures
    s = nd.gaussian_filter(f, 14.4 / um); lv = C.levels(np.bincount(np.rint(s[O]).astype(int), minlength=256)); pap = s > sum(lv) / 2; C2, S2, h = G.way(pap, um); a = np.degrees(.5 * np.arctan2(S2, C2)) % 180; ny, nx = a.shape; mm = um * 4 / 1e3
    I = O[:ny * 4, :nx * 4].reshape(ny, 4, nx, 4).mean((1, 3)) > .99; I = nd.binary_erosion(I, iterations=2); full = nd.gaussian_filter(pap[:ny * 4, :nx * 4].reshape(ny, 4, nx, 4).mean((1, 3)).astype("f4"), .3 / mm); ok = I & (full > .25)   # not in large holes
    left = ok & (h > .12); lab = np.zeros(a.shape, int); size = []; one = 1 / mm ** 2; cent = np.arange(0, 180, 7.5); near = [turn(a, c) <= 15 for c in cent]
    best = {}
    def largest(k):   # the largest joined ground round angle k in what is left
        l, n = nd.label(near[k] & left)
        if not n: return 0, None
        z = np.bincount(l.ravel()); z[0] = 0; j = int(z.argmax()); return int(z[j]), l == j
    best = {k: largest(k) for k in range(len(cent))}
    while True:
        k = max(best, key=lambda q: best[q][0]); n, m = best[k]
        if n < one: break
        size.append(n); lab[m] = len(size); left &= ~m; best = {q: largest(q) if (v[1] is not None and (v[1] & m).any()) else v for q, v in best.items()}
    z = np.array(size) / one; area = ok.sum() / one; r = int(round(.5 / mm)); J = []; own = lab
    if len(z): e, k = nd.distance_transform_edt(lab == 0, return_indices=True); lab = np.where((e <= r) & ok, lab[tuple(k)], 0)   # where two packs meet there is often no direction to be read: each goes on half a millimetre
    for ax in (0, 1):   # borders, crossed along one axis; the sheets' own direction .5 mm on either side
        L = np.moveaxis(lab, ax, 0); A = np.moveaxis(a, ax, 0); K = np.moveaxis(ok, ax, 0); n = len(L)
        b = (L[r:n - r - 1] != L[r + 1:n - r]) & (L[r:n - r - 1] > 0) & (L[r + 1:n - r] > 0) & K[:n - 2 * r - 1] & K[2 * r + 1:]; J.append(turn(A[:n - 2 * r - 1], A[2 * r + 1:])[b])
    J = np.concatenate(J); d = int(round(.4 / mm)); T = np.maximum(turn(np.roll(a, d, 0), np.roll(a, -d, 0)), turn(np.roll(a, d, 1), np.roll(a, -d, 1)))[ok]
    if pic:   # the greys, and beside them the packs in colours
        from PIL import Image; from colorsys import hsv_to_rgb; c = np.array([[1, 1, 1]] + [hsv_to_rgb(k * .382 % 1, .75, 1) for k in range(len(z))]); g = np.clip((f[:ny * 4, :nx * 4].reshape(ny * 2, 2, nx * 2, 2).mean((1, 3)) - lv[0] + 30) / (lv[1] - lv[0] + 60), 0, 1)[..., None]
        Image.fromarray((np.concatenate([g.repeat(3, 2), g * (.35 + .65 * c[own].repeat(2, 0).repeat(2, 1))], 1) * 255).astype("u1")).save(pic)
    return [100 * len(z) / area, float((z ** 2).sum() / max(z.sum(), 1e-9)), float(np.sort(z)[::-1][:3].sum() / area), float(1 - z.sum() / area), float(np.median(J)) if len(J) else np.nan, float((J > 40).mean()) if len(J) else np.nan, float((J > 40).sum() * mm * .785 * 100 / area), float((T < 10).mean()), float(pap[O].mean()), float(area)]   # .785: a slanting border is met by both axes
def layers(v, um, name):   # v: some layers, z y x; WIN, PICS: the options
    out = []; A = v[:, :v.shape[1] // 4 * 4, :v.shape[2] // 4 * 4].reshape(len(v), v.shape[1] // 4, 4, -1, 4).mean((2, 4)).astype("u1"); O = P.outline(A, um * 4)
    if PICS: os.makedirs(PICS, exist_ok=True)
    for k in range(len(v)):
        f = v[k].astype("f4"); o = O[k].repeat(4, 0).repeat(4, 1); o = np.pad(o, [(0, a - b) for a, b in zip(f.shape, o.shape)]); o &= nd.uniform_filter((f == 0).astype("f4"), 5) < .5; w = int(round(WIN * 1e3 / um)); pic = f"{PICS}/{name}_{k}" if PICS else ""
        if not w: out.append(layer(f, o, um, pic and pic + ".jpg")); continue
        for y in range(0, f.shape[0] - w + 1, w):
            for x in range(0, f.shape[1] - w + 1, w):
                t = (slice(y, y + w), slice(x, x + w))
                if o[t].mean() > .9: out.append(layer(f[t], o[t], um, pic and f"{pic}_{y}_{x}.jpg"))
    return out
def real1(q):
    r, n, seed, keep = q; import json, realbox as R; z, lv, _ = R.row(r); um = float(r["um"]) * 4; F = f"{keep}/{r['style']}.npy" if keep else ""
    try:
        if F and os.path.exists(F): v = np.load(F)
        else:
            b = R.get(f"{R.BUCKET}{z}/{lv + 2}/.zarray"); s = z.split("/")[0]; H, A = [], []
            if not b: return r["style"], None, "no such level"
            top = json.loads(b)["shape"][0] // 128; H = [int(h) for h in np.random.default_rng(seed).permutation(top) if not R.allowed(z, lv + 2, (int(h) + 1) * 128, False) and not R.allowed(z, lv + 4, ((int(h) * 128 + 64) // 4 // 128 + 1) * 128, False)][:4 * n]
            for h in H:   # two levels coarser still: heights where the scroll is less than half as thick as in the middle one are not taken
                t = R.rawlayer(z, lv + 4, (h * 128 + 64) // 4)
                if t is None: return r["style"], None, "not open as raw chunks at the coarse level"
                A.append(int(P.outline(t[None], um * 4).sum()))
            H = [h for h, a in zip(H, A) if a and a >= .5 * np.median(A)][:n]; L = [R.rawlayer(z, lv + 2, h * 128 + 64) for h in H]
            if not L or L[0] is None: return r["style"], None, "no height that may be read"
            v = np.stack(L)
            if F: os.makedirs(keep, exist_ok=True); np.save(F, v)
        return r["style"], layers(v, um, r["style"]), str(v.shape)
    except SystemExit as e: return r["style"], None, str(e)
def made1(q):
    name, d = q.split("=", 1)
    if d.endswith(".npy"): o = np.load(d); return name, layers(o, 38.4, name), str(o.shape)
    t = boxes.head(d); n = [int(v) for v in t["n"]]; um = float(t["um"][0]); v = np.memmap(d + "/ct.u8", "u1", "r", shape=tuple(n)); h = 2 if um < 30 else 1
    o = np.stack([v[z:z + h, :n[1] // h * h, :n[2] // h * h].reshape(h, n[1] // h, h, n[2] // h, h).mean((0, 2, 4)) for z in (n[0] // 4 // 2 * 2, n[0] * 3 // 4 // 2 * 2)]).round().astype("u1"); return name, layers(o, um * h, name), str(o.shape)
def say(F, each):
    R = {}
    for f in F:
        for l in open(f).read().splitlines()[1:]: l = l.split("\t"); R.setdefault((l[0], l[1]), []).append([float(x) for x in l[2:]])
    print(f"{'':26}" + "".join(f"{k:>9}" for k in KEYS)); line = lambda n, m: print(f"{n:26}" + "".join(f"{x:9.3g}" for x in m))
    M = {k: np.nanmean(np.array(v), 0) for k, v in R.items()}
    for kind in ("real", "made"):
        X = np.array([m for k, m in M.items() if k[0] == kind])
        if len(X) > 2: [line(f"{kind}, {len(X)}: {w}", np.nanpercentile(X, p, axis=0)) for w, p in (("a sixth below", 16.7), ("middle", 50), ("a sixth above", 83.3))]
        if each or kind == "made": [line("  " + k[1], m) for k, m in M.items() if k[0] == kind]
if __name__ == "__main__":
    from multiprocessing import Pool
    a = sys.argv[1:]; pr = int(C.arg(a, "--procs", 4))
    if a[:1] == ["say"]: say([x for x in a[1:] if x != "--each"], "--each" in a); sys.exit()
    if a[:1] == ["real"]:
        import realbox as R; want = C.arg(a, "--scans", [], True); J = [(r, int(C.arg(a, "--n", 3)), int(C.arg(a, "--seed", 1)), C.arg(a, "--keep", None)) for r in R.table("painter.tsv") if r["rank"] == "1" and 8 <= float(r["um"]) <= 10 and (not want or r["style"] in want)]; f = real1
    elif a[:1] == ["made"]: J = [s for s in a[2:] if "=" in s]; f = made1
    else: sys.exit(__doc__)
    with Pool(pr) as p, open(a[1], "w", newline="\n") as F:
        F.write("\t".join(["kind", "name"] + KEYS) + "\n")
        for s, l, t in p.imap_unordered(f, J): print(s, t, flush=True); [F.write("\t".join([a[0], s] + [f"{y:.5g}" for y in x]) + "\n") for x in l or []]; F.flush()
    say([a[1]], False)
