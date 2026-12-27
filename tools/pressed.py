"""pressed.py: how much of a scroll is pressed solid: the share of papyrus in cubes of .43 mm, at places drawn by seed anywhere inside the scroll's outline (docs/critic.md)
pressed.py real OUT.tsv [--n 48] [--seed 1] [--pics DIR] [--scans STYLE ..]     the scans of data/painter.tsv with voxels of 8 to 10 um, the organisers' raw ones, only through realbox.py and so vcbox.py: the outline from a coarse level, then N cubes of 128^3 round drawn points
pressed.py made OUT.tsv BOX ..                                                  the same of drawn boxes; out/boxes lays them round points of the sheet, so they stand beside the columns box_
pressed.py say OUT.tsv ..                                                       the table: scroll by scroll, then all. over_90: the share of places with more than 90 % papyrus, a place anywhere inside the scroll. box_90: the same in boxes laid round points of the sheet, as out/boxes lays ours: the figure to hold ours against
The part of a prize scroll that is reserved is never read, at no level: its lower two thirds stand for it."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import boxes
import os, sys, numpy as np
from scipy import ndimage as nd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import critic as C
MM, CUT = .43, (.1, .5, .8, .9, .95)
def shares(v, air, pap, um):   # at every 8th voxel, where the whole cube is there and not masked
    h = int(round(MM * 500 / um)); m = [k // 4 for k in v.shape]; z = v[:m[0] * 4, :m[1] * 4, :m[2] * 4].reshape(m[0], 4, m[1], 4, m[2], 4).max((1, 3, 5)) == 0; z = nd.binary_dilation(z, np.ones((3, 3, 3))).repeat(4, 0).repeat(4, 1).repeat(4, 2)
    f = nd.gaussian_filter(v.astype(np.float32), 1.5 * 9.6 / um) > (air + pap) / 2; at = tuple(slice(h, -h, 8) for _ in range(3)); s = nd.uniform_filter(f.astype(np.float32), 2 * h + 1)[at]; bad = nd.uniform_filter(z.astype(np.float32), 2 * h + 1)[at] > 1e-6; return np.where(bad, np.nan, s)
def hist(v, um): f = nd.gaussian_filter(v.astype(np.float32), 1.5 * 9.6 / um); return np.bincount(np.rint(f[v > 0]).astype(int), minlength=256)
def line(name, i, s, more): s = s[np.isfinite(s)]; return None if len(s) < 50 else [name, i, len(s), s.mean(), *((s >= c).mean() for c in CUT), (s * (s >= .9)).sum() / max(s.sum(), 1e-9), (s * (s >= .95)).sum() / max(s.sum(), 1e-9), *more]
HEAD = "scan place cubes mean " + " ".join(f"over_{int(c * 100)}" for c in CUT) + " pap_90 pap_95 rough middle"   # rough, middle: rough() below; the holder's foam is even (.04 to .09; papyrus .16, a twentieth of it under .1) or bright
def rough(v, air, pap, um):   # of three slices: how uneven full places are at 15 to 50 um, a middle that pores do not move, and their middle grey
    R, M = [], []
    for k in (1, 2, 3):
        q = v[len(v) * k // 4].astype(np.float32); ok = nd.binary_erosion(q > 0, iterations=int(48 / um) + 1); q = (q - air) / (pap - air); a = nd.gaussian_filter(q, 14.4 / um); m = nd.binary_erosion(a > .5, iterations=max(1, int(29 / um))) & ok; R += list(abs(a - nd.gaussian_filter(q, 48 / um))[m]); M += list(a[m])
    return [float(np.median(R)), float(np.median(M))] if len(R) > 500 else [1., 1.]
def foam(rough, middle): return rough < .095 or middle > 1.5
def save(p, L): open(p, "w", newline="\n").write("\t".join(HEAD.split()) + "\n" + "".join("\t".join(f"{x:.4g}" if isinstance(x, float) else str(x) for x in l) + "\n" for l in L if l)); print(p, sum(l is not None for l in L), "places", flush=True)
def outline(A, um):   # of a coarse level, slice by slice: where papyrus is, closed over 1.5 mm and filled; its specks gone
    h = np.bincount(A[A > 0].ravel(), minlength=256); air, pap = C.levels(h); P = A > (air + pap) / 2; r = 750 / um; k = int(r) + 2; O = np.zeros_like(P); grow = lambda q: nd.distance_transform_edt(~q) <= r; back = lambda q: nd.distance_transform_edt(q) > r
    for z in range(len(P)):
        if not P[z].any(): continue
        q = grow(back(nd.binary_fill_holes(back(grow(np.pad(P[z], 2 * k))))))[2 * k:-2 * k, 2 * k:-2 * k]; l, n = nd.label(q)
        if n: c = np.bincount(l.ravel())[1:]; O[z] = np.isin(l, 1 + np.flatnonzero(c > .1 * c.max()))
    return O
def real1(q):
    import json, tempfile, io, contextlib; r, n, seed, pics = q; import realbox as R; R.RAW = True; z, lv, _ = R.row(r); um = float(r["um"]); say = io.StringIO()
    try:
        with tempfile.TemporaryDirectory() as T, contextlib.redirect_stdout(say):
            def cut(lv, o, m): d = f"{T}/b"; os.makedirs(d, exist_ok=True); return np.fromfile(d + "/ct.u8", np.uint8).reshape(m) if R.rawbox(z, lv, o, m, d) else None
            for up in (5, 4, 3):   # the coarsest level that is there, voxels of .15 mm or so
                b = R.get(f"{R.BUCKET}{z}/{lv + up}/.zarray")
                if b: break
            else: return r["style"], None, "no coarse level"
            sh = json.loads(b)["shape"]; s = z.split("/")[0]; top = sh[0]
            if s in R.GP: top = min(top, (R.GP[s][1] >> (lv + up)) // 128 * 128)
            if top < 1: return r["style"], None, "nothing below the reserved part at the coarse level"
            A = cut(lv + up, [0, 0, 0], [top, sh[1], sh[2]]); k = max(1, int(round(150 / (um * 2 ** up)))); A = A[::k, ::k, ::k]; O = outline(A, um * 2 ** up * k); P = np.argwhere(O); g = np.random.default_rng(seed); V = []; f = 2 ** up * k; full = json.loads(R.get(f"{R.BUCKET}{z}/{lv}/.zarray"))["shape"]
            for p in P[g.permutation(len(P))[:4 * n]]:
                c = ((p + g.random(3)) * f).astype(int) // 128 * 128
                if any(c + 128 > full) or R.allowed(z, lv, int(c[0]) + 128, False): continue
                v = cut(lv, [int(x) for x in c], [128] * 3)
                if v is not None: V.append((c, v))
                if len(V) == n: break
        air, pap = C.levels(sum(hist(v, um) for _, v in V)); L = []
        for i, (c, v) in enumerate(V):
            s = shares(v, air, pap, um); h = int(round(MM * 500 / um)); w = [np.clip((np.arange(k) * 8 + h + a) // f, 0, b - 1) for k, a, b in zip(s.shape, c, O.shape)]; s = np.where(O[np.ix_(*w)], s, np.nan); L.append(line(r["style"], i, s, rough(v, air, pap, um)))
        if pics:
            from PIL import Image
            W = np.zeros((-(-len(V) // 12) * 130, 12 * 130), np.uint8)
            for i, (c, v) in enumerate(V): y, x = i // 12 * 130, i % 12 * 130; W[y:y + 128, x:x + 128] = np.clip(40 + 110 * (v[64].astype(float) - air) / (pap - air), 0, 255); W[y:y + 6, x:x + int(128 * (L[i][8] if L[i] else 0))] = 255   # the bar: its share of cubes over 95 %
            os.makedirs(pics, exist_ok=True); Image.fromarray(W).save(f"{pics}/{r['style']}.jpg", quality=85); k = len(O) // 2; Image.fromarray(np.concatenate([A[k], O[k] * np.uint8(200)], 1)).save(f"{pics}/{r['style']}-outline.jpg", quality=85)
        return r["style"], L, f"{len(V)} cubes, outline {O.sum() * (um * f / 1e3) ** 3 / 1e3:.0f} cm3 below z {top * 2 ** up}, air {air} papyrus {pap}"
    except SystemExit as e: return r["style"], None, str(e)
def made1(d): t = boxes.head(d); n = [int(v) for v in t["n"]]; um = float(t["um"][0]); v = np.fromfile(d + "/ct.u8", np.uint8).reshape(n); return hist(v, um), v, um
def made(q): (s, D) = q; B = [made1(d) for d in D]; air, pap = C.levels(sum(h for h, _, _ in B)); return [line(os.path.basename(d.rstrip("/")), 0, shares(v, air, pap, um), rough(v, air, pap, um)) for d, (_, v, um) in zip(D, B)]
def say(ps):
    for p in ps:
        K = HEAD.split(); L = [l.rstrip("\n").split("\t") for l in open(p)][1:]; n = len(L); L = [l for l in L if not foam(float(l[-2]), float(l[-1]))]; print(f"{p}: {n - len(L)} of {n} left out: the holder's foam, or slag"); S = {}; [S.setdefault(C.scan(l[0]) if "_s" in l[0] else l[0], []).append([float(x) for x in l[3:]]) for l in L]; g = np.random.default_rng(1)
        ours = any("_s" in l[0] for l in L); c = [K.index(k) - 3 for k in ("mean", "over_50", "over_80", "over_90", "over_95")]; m = lambda u: np.r_[u[:, c].mean(0), np.average(u[:, c[2:]], axis=0, weights=None if ours else u[:, 0])]
        print(f"{'':28s}{'cubes':>6s}" + "".join(f"{k:>9s}" for k in "mean over_50 over_80 over_90 over_95 |box_80 box_90 box_95 box_90+-".split())); T = []; A = {s: m(np.array(v)) for s, v in S.items()}
        for s in sorted(S, key=lambda s: -A[s][6]): v = np.array(S[s]); e = np.std([m(v[g.integers(0, len(v), len(v))])[6] for _ in range(200)]); T.append(A[s]); print(f"{s:28s}{len(v):6d}" + "".join(f"{x:9.3f}" for x in A[s]) + f"{e:9.3f}")
        T = np.array(T); e = np.std([T[g.integers(0, len(T), len(T))].mean(0) for _ in range(500)], 0); [print(f"{n:28s}{len(T):6d}" + "".join(f"{x:9.3f}" for x in v)) for n, v in (("mean of the scans", T.mean(0)), ("its error", e), ("a sixth lie below", np.percentile(T, 16, 0)), ("median", np.median(T, 0)), ("a sixth lie above", np.percentile(T, 84, 0)))]
def main():
    from multiprocessing import Pool
    a = sys.argv[1:]; pr = int(C.arg(a, "--procs", 4))
    if a[:1] == ["real"]:
        import realbox as R; want = C.arg(a, "--scans", [], True); J = [(r, int(C.arg(a, "--n", 48)), int(C.arg(a, "--seed", 1)), C.arg(a, "--pics", None)) for r in R.table("painter.tsv") if r["rank"] == "1" and 8 <= float(r["um"]) < 11 and (not want or r["style"] in want)]; L = []
        with Pool(pr) as p:
            for s, l, t in p.imap_unordered(real1, J): print(s, t, flush=True); L += l or []; save(a[1], L)
        say([a[1]])
    elif a[:1] == ["made"]:
        B = {}; [B.setdefault(C.scan(os.path.basename(d.rstrip("/"))), []).append(d) for d in a[2:] if os.path.isdir(d)]
        with Pool(pr) as p: save(a[1], [l for x in p.imap(made, sorted(B.items())) for l in x])
        say([a[1]])
    elif a[:1] == ["say"]: say([x for x in a[1:] if x.endswith(".tsv")])
    else: sys.exit(__doc__)
if __name__ == "__main__": main()
