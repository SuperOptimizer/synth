"""critic.py: round src/critic.c (docs/critic.md). Real CT is the painter's (data/painter.tsv), fetched by realbox.py; nothing here is for an unrolling net.
critic.py deal OUT.list --real DIR.. [--made DIR..] [--folds 4] [--both 1: only scrolls that both sides have]      a line a box: KIND FOLD SCAN BOXDIR. Folds by whole scrolls; ours: a box's folder is SCAN_sROLL_N, it goes with its scan's scroll, and a roll lies in one fold only
    real boxes named in data/critic-leave.txt, with the holder's wall, foam or glue in them, are left out everywhere
critic.py halves OUT.list --real DIR.. --seed N                      real against real: the scrolls dealt into two kinds by chance
critic.py scanners OUT.list --real DIR..                             real against real: 9.362 um, 113 keV against 8.640 um, 116 keV
critic.py score RUN.. [--boot 1000] [--share 0,.95]                    RUN: a folder with a run a fold (RUN/0, RUN/1 ..), each with unseen.f32 and seen.f32: AUC, and its error with scans and rolls drawn anew
critic.py pair RUN RUN2 [--share .95,1.01] [--by scroll]                        how far RUN lies below RUN2, both on boxes of the same names: the error of the difference, with scans and rolls drawn alike for both
critic.py worst RUN OUT [--by RUN2 ..] [--n 20] [--at .1,1.01]                     from RUN/maps (critic maps): the places it is surest are ours, each beside an ordinary real place of the same scan with as much papyrus: OUT-ours1.jpg, -ours2.jpg; the real places least
                                                                     like ours: OUT-real.jpg; OUT.tsv: where they are. --at: only places with that share of papyrus. --by: runs of other views with maps: how far up each place stands among real ones there, %
critic.py inside [--real DIR..] [--made DIR..] [--at .95,1.01] [--cubes 24] [--all 1]   no net: how uneven the grey is inside places with that share of papyrus (cubes of .43 mm), real beside ours, scan by scan
critic.py depth A.tsv ..                                             from critic depth, a file a part: how far the answer falls when the picture is changed at one depth of the sheet; errors: scans and rolls drawn anew
critic.py seam RUN [--by PRESS.tsv ..]                                 a run asked for seams (critic train --ask seam): its AUC roll by roll, the error by drawing the rolls anew, and piece by piece against how faint the seam is drawn (presslist's press.tsv)
critic.py rolls N SCAN..                                             which rolls go with which fold's scans, for drawing"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import boxes
import os, re, sys, warnings, zlib, numpy as np
scan = lambda d: re.sub(r"(_s\d+_\d+|_r\d+)$", "", os.path.basename(d.rstrip("/"))); scroll = lambda s: re.match(r"[^_]+", s)[0]
def arg(a, k, d=None, many=False):
    if k not in a: return d
    i = a.index(k) + 1
    if not many: return a[i]
    j = i
    while j < len(a) and not a[j].startswith("--"): j += 1
    return a[i:j]
def folds(scrolls, k):   # the same scroll always lies in the same fold, whatever the list; PHerc0846A with B, 0483A with B: one fold a number. A scroll that came later: by its name alone, so that no other moves
    num = sorted({re.sub(r"(?<=\d)[A-Z]$", "", s).replace("MANBp", "MANB") for s in scrolls}); r = np.random.default_rng(11).permutation(len(num)); f = {n: int(r[i]) % k for i, n in enumerate(num)}
    return lambda s: f.get(re.sub(r"(?<=\d)[A-Z]$", "", s).replace("MANBp", "MANB"), zlib.crc32(s.encode()) % k)
ALL = "0125 0175A 0175B 0191 0211 0257 0268 0306B 0343 0343P 0358 0483A 0483B 0490A 0490B 0800 0813 0826 0846A 0846B 1203 1218 1299 1447 1451 1545 MANB MANBp Paris3 Paris4".split()
def fold_of(k): return folds(["PHerc" + s for s in ALL], k)
def left_out(): return {l.strip() for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "critic-leave.txt")) if l.strip() and l[0] != "#"}   # boxes with the holder in them
def write(p, L): open(p, "w", newline="\n").write("".join("\t".join(map(str, l)) + "\n" for l in L)); print(p, len(L), "boxes;", {(k, f): sum(1 for l in L if l[0] == k and l[1] == f) for k, f in sorted({(l[0], l[1]) for l in L})})
def auc(s, y, w):
    o = np.argsort(s, kind="stable"); s, y, w = s[o], y[o], w[o]; a, b = np.where(y, 0, w), np.where(y, w, 0); e = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]; A, B = np.cumsum(a)[e], np.cumsum(b)[e]; A0, B0 = np.r_[0, A[:-1]], np.r_[0, B[:-1]]
    return float(((B - B0) * (A0 + A) / 2).sum() / max(A[-1] * B[-1], 1e-12)) if A[-1] > 0 and B[-1] > 0 else np.nan
PAIRED = BY_SCROLL = False   # BY_SCROLL: draw whole scrolls anew, not scans: for two runs whose boxes have the looks of different scans of the same scrolls
class Fold:   # places in 2000 steps of logit, by scan and, of ours, by roll: drawing scans and rolls anew is then adding rows
    def __init__(s, d, name="unseen", share=None):
        L = [l.rstrip("\n").split("\t") for l in open(os.path.join(d, "..", "list"))]; r = np.fromfile(f"{d}/{name}.f32", np.float32).reshape(-1, 8); out = left_out(); r = r[~np.array([os.path.basename(l[3]) in out for l in L])[r[:, 0].astype(int)]]; u = np.unique(r[:, 0].astype(int)); r = r if share is None else r[(r[:, 5] >= share[0]) & (r[:, 5] < share[1])]; b = r[:, 0].astype(int); y = r[:, 7] > 0; q = np.quantile(r[:, 4] if len(r) else [0.], np.linspace(0, 1, 2001)[1:-1]); k = np.searchsorted(q, r[:, 4]); u = u if PAIRED else np.unique(b)   # (paired: the same scans are drawn for both runs, even where one has no such place)
        roll = lambda l: (re.search(r"_s(\d+)_\d+$", l[3]) or [0, ""])[1] if l[0] == "1" else ""
        of = scroll if BY_SCROLL else str; s.names = sorted({of(L[i][2]) for i in u}); s.rolls = sorted({roll(L[i]) for i in u if L[i][0] == "1"}); at = lambda v, x: v.index(x) if x in v else -1; num = np.array([at(s.names, of(l[2])) for l in L]); rol = np.array([at(s.rolls, roll(l)) for l in L])
        s.H = np.zeros((len(s.names), 2000)); np.add.at(s.H, (num[b[~y]], k[~y]), r[~y, 6]); s.G = np.zeros((len(s.rolls), len(s.names), 2000)); np.add.at(s.G, (rol[b[y]], num[b[y]], k[y]), r[y, 6]); s.r, s.L = r, L
    def auc(s, w=None, roll=None):   # w: how often each scan was drawn; roll: ours of one roll only
        w = np.ones(len(s.names)) if w is None else w; a, b = w @ s.H, w @ (s.G.sum(0) if roll is None else s.G[roll])
        if a.sum() <= 0 or b.sum() <= 0: return np.nan
        A = np.r_[0, np.cumsum(a)]; return float((b * (A[:-1] + A[1:]) / 2).sum() / a.sum() / b.sum())
def runs(d): return [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.isdigit() and os.path.exists(os.path.join(d, f, "unseen.f32"))]
def score(d, boot=1000, name="unseen", share=None, draws=False):   # the mean over the folds; its error: scans drawn anew, and rolls drawn anew where there are any (each stands against the real places of its own fold)
    warnings.simplefilter("ignore", RuntimeWarning); F = [Fold(p, name, share) for p in runs(d)]; v = [f.auc() for f in F]; g = np.random.default_rng(3); R = [(i, k) for i, f in enumerate(F) for k, n in enumerate(f.rolls) if n]; B = []
    for _ in range(boot):
        W = [np.bincount(g.integers(0, len(f.names), len(f.names)), minlength=len(f.names)).astype(float) for f in F]
        B.append(np.nanmean([F[i].auc(W[i], k) for i, k in (R[e] for e in g.integers(0, len(R), len(R)))] if R else [f.auc(w) for f, w in zip(F, W)]))
    if draws: return float(np.nanmean(v)), np.array(B), [(f.names, f.rolls) for f in F]
    return float(np.nanmean(v)), float(np.nanstd(B)), v, {F[i].rolls[k]: F[i].auc(None, k) for i, k in R}
def pair(a, b, share=None, boot=1000, by_scroll=False):   # the same draws: the generator starts alike, and the lists must hold the same scans (or scrolls) and rolls
    global BY_SCROLL, PAIRED; BY_SCROLL, PAIRED = by_scroll, True
    (m, A, n), (q, B, o) = (score(d, boot, share=share, draws=True) for d in (a, b))
    if n != o: sys.exit("pair: the two runs do not hold the same scans and rolls in the same folds")
    return m, q, m - q, float(np.nanstd(A - B))
def maps(d):   # box name: answers, shares of papyrus, and what the text says
    R = {}
    for f in sorted(os.listdir(d)):
        if f.endswith(".txt"):
            t = {l.split()[0]: l.split()[1:] for l in open(f"{d}/{f}")}; n = tuple(int(v) for v in t["n"]); a = np.fromfile(f"{d}/{f[:-4]}.f32", np.float32).reshape(2, *n); R[f[:-4]] = dict(m=a[0], s=a[1], kind=int(t["kind"][0]), box=t["box"][0], step=float(t["step_um"][0]), first=float(t["first_um"][0]), sees=float(t["sees_um"][0]), grey=[float(v) for v in t["grey"]])
    return R
def around(m):   # the mean over 3^3 answers, where all are there
    from scipy import ndimage as nd
    ok = np.isfinite(m); v = nd.uniform_filter(np.where(ok, m, 0), 3, mode="constant"); return np.where(nd.uniform_filter(ok.astype(np.float32), 3, mode="constant") > .999, v, np.nan)
def pick(D, sign, n, per_scan, per_roll):   # the farthest out, one a box, few a scan and a roll
    L = []
    for k, d in D.items():
        if np.isfinite(d["z"]).any(): i = np.nanargmax(sign * d["z"]); L.append((float(sign * d["z"].flat[i]), k, np.unravel_index(i, d["z"].shape)))
    out, c = [], {}
    for v, k, i in sorted(L, reverse=True):
        r = re.search(r"_s(\d+)_", k); q = [("scan", scan(k), per_scan)] + ([("roll", r[1], per_roll)] if r else [])
        if len(out) < n and all(c.get(x[:2], 0) < x[2] for x in q):
            out.append((sign * v, k, i))
            for x in q: c[x[:2]] = c.get(x[:2], 0) + 1
    return out
def cuts(d, i, side=96, px=176):   # the slice across the roll's axis and the one along it, through a place; a frame: what the answer sees
    from PIL import Image, ImageDraw
    t = boxes.head(d["box"]); n = [int(v) for v in t["n"]]; um = float(t["um"][0]); v = np.memmap(d["box"] + "/ct.u8", np.uint8, "r", shape=tuple(n)); c = [(d["first"] + d["step"] * k) / um for k in i]; h = side * d["sees"] / 432 * 9.6 / um / 2; O = []
    for ax in (0, 1):
        a = [k for k in range(3) if k != ax]; lo = [int(round(c[k] - h)) for k in a]; w = int(round(2 * h)); s = np.take(v, int(round(c[ax])), axis=ax); q = np.zeros((w, w), np.float32); y0, x0 = max(0, -lo[0]), max(0, -lo[1]); p = s[max(lo[0], 0):lo[0] + w, max(lo[1], 0):lo[1] + w]; q[y0:y0 + p.shape[0], x0:x0 + p.shape[1]] = p
        g = np.clip(40 + 110 * (q - d["grey"][0]) / (d["grey"][1] - d["grey"][0]), 0, 255).astype(np.uint8); im = Image.fromarray(g).resize((px, px), Image.BICUBIC).convert("RGB"); f = px * d["sees"] / um / (4 * h); ImageDraw.Draw(im).rectangle([px / 2 - f, px / 2 - f, px / 2 + f, px / 2 + f], outline=(255, 190, 0)); O.append(im)
    return O, [int(round(x)) for x in c], um
def worst(run, out, by, n, at=(.1, 1.01)):
    from PIL import Image, ImageDraw
    out_ = left_out(); D = {k: d for k, d in maps(run + "/maps").items() if k not in out_}; [d.update(m=np.where((d["s"] >= at[0]) & (d["s"] < at[1]), d["m"], np.nan)) for d in D.values()]; f = {}
    for l in open(run + "/list"): k, q, sc, d = l.rstrip("\n").split("\t"); f[os.path.basename(d)] = int(q)
    for q in {f[k] for k in D}: r = np.concatenate([d["m"][np.isfinite(d["m"])] for k, d in D.items() if f[k] == q and not d["kind"]]); a, b = r.mean(), r.std(); [d.update(z=(around(d["m"]) - a) / b) for k, d in D.items() if f[k] == q]
    B = {os.path.basename(b.rstrip("/")): maps(b + "/maps") for b in by}; real = {k: d for k, d in D.items() if not d["kind"]}; ours = {k: d for k, d in D.items() if d["kind"]}; rng = np.random.default_rng(1); T = ["what\trank\tbox\tz\ty\tx (voxels)\tmm from the box's corner\tpapyrus\tlogit\t" + "\t".join(B)]
    def cause(k, i):   # the share of real places of the same fold that stand lower, among those with as much papyrus
        o = []
        for nm, M in B.items():
            d = M.get(k); at = [(D[k]["first"] + D[k]["step"] * v) for v in i]
            if d is None: o.append(None); continue
            j = tuple(min(max(int(round((p - d["first"]) / d["step"])), 0), s - 1) for p, s in zip(at, d["m"].shape)); q = tuple(slice(max(v - 2, 0), v + 3) for v in j); w = d["m"][q]
            if not np.isfinite(w).any(): o.append(None); continue
            w, s = np.nanmean(w), np.nanmean(d["s"][q]); r = np.concatenate([e["m"][np.isfinite(e["m"]) & (abs(e["s"] - s) < .08)][::17] for x, e in M.items() if f[x] == f[k] and not e["kind"]]); o.append(float((r < w).mean()) if len(r) > 50 else None)
        return o
    say = lambda o: "  ".join(f"{nm.split('-')[-1]} {100 * v:.0f}" for nm, v in zip(B, o) if v is not None)
    def plate(P, pairs, name, cols, at=0):
        px = 176; w = (4 if pairs else 2) * px + 12; h = px + 30; rows = -(-len(P) // cols); I = Image.new("RGB", (cols * w, rows * h), (20, 20, 20)); dr = ImageDraw.Draw(I)
        for e, (v, k, i) in enumerate(P):
            x, y = e % cols * w, e // cols * h; O, c, um = cuts(D[k], i); s = D[k]["s"][tuple(i)]; o = cause(k, i); T.append("\t".join(["ours" if pairs else "real", str(at + e + 1), k, *map(str, c), ",".join("%.2f" % (q * um / 1e3) for q in c), "%.2f" % s, "%.1f" % D[k]["m"][tuple(i)], *("-" if q is None else "%.2f" % q for q in o)]))
            if pairs:   # an ordinary real place: same scan, as much papyrus, about the middle of the real answers
                R = [(a, j) for a, d in real.items() if scan(a) == scan(k) for j in np.argwhere(np.isfinite(d["z"]) & (abs(d["s"] - s) < .04) & (abs(d["z"]) < .5))] or [(a, j) for a, d in real.items() if f[a] == f[k] for j in np.argwhere(np.isfinite(d["z"]) & (abs(d["s"] - s) < .04) & (abs(d["z"]) < .5))[::50]]
                if R: a, j = R[rng.integers(len(R))]; O += cuts(D[a], j)[0]
            for q, im in enumerate(O): I.paste(im, (x + q * px + (8 if q > 1 else 0), y + 28))
            dr.text((x + 3, y + 2), f"{at + e + 1} {'OURS' if pairs else 'REAL'} {k[5:]} at {c[0]},{c[1]},{c[2]}", fill=(255, 255, 255)); dr.text((x + 3, y + 14), say(o), fill=(255, 190, 0))
            if pairs: dr.text((x + 2 * px + 11, y + 2), "REAL, ordinary, same scan and share of papyrus", fill=(150, 220, 150))
        I.save(name, quality=86); print(name, I.size)
    W = pick(ours, 1, n, 2, max(4, n // 4)); h = -(-len(W) // 2)
    plate(W[:h], True, out + "-ours1.jpg", 2); plate(W[h:], True, out + "-ours2.jpg", 2, h); plate(pick(real, -1, n, 2, n), False, out + "-real.jpg", 4); open(out + ".tsv", "w", newline="\n").write("\n".join(T) + "\n"); print("\n".join(T))
INSIDE = "mean  under_10  10-19  19-38  over_38  dark  bright  1st  99th  whole".split()
def levels(H):   # air and papyrus in the greys counted in H: the middles on either side of the cut that parts them best
    w, m = np.cumsum(H), np.cumsum(H * np.arange(256)); u = (m[-1] / max(w[-1], 1) * w - m) ** 2 / np.maximum(w * (w[-1] - w), 1); k = int(np.argmax(u)); med = lambda h: int(np.searchsorted(np.cumsum(h), h.sum() / 2)); air, pap = med(H[:k + 1]), k + 1 + med(H[k + 1:]); return air, max(pap, air + 8)
def inside1(q):   # one scan's boxes of one kind, the middle 256^3 of each; lev: air and papyrus, else found in these boxes
    from scipy import ndimage as nd
    D, at, cubes, lev = q; V, H, O, W = [], np.zeros(256), [], []
    for d in D:
        t = boxes.head(d); n = [int(v) for v in t["n"]]; um = float(t["um"][0]); k = max(256, 4 * int(432 / um / 2)); v = np.memmap(d + "/ct.u8", np.uint8, "r", shape=tuple(n)); v = np.array(v[tuple(slice(max(a - k, 0) // 2, max(a - k, 0) // 2 + min(a, k)) for a in n)]); n = v.shape; m = [k // 4 for k in n]
        z = v[:m[0] * 4, :m[1] * 4, :m[2] * 4].reshape(m[0], 4, m[1], 4, m[2], 4).max((1, 3, 5)) == 0; z = nd.binary_dilation(z, np.ones((3, 3, 3))).repeat(4, 0).repeat(4, 1).repeat(4, 2); z = np.pad(z, [(0, a - b) for a, b in zip(n, z.shape)], mode="edge")
        f = nd.gaussian_filter(v.astype(np.float32), 1.5 * 9.6 / max(um, 9.6)); H += np.bincount(np.rint(f[~z]).astype(int), minlength=256); V.append((v, f, z, um))
    air, pap = lev or levels(H)
    for e, (v, f, z, um) in enumerate(V):
        q = int(round(216 / um)); s = nd.uniform_filter((f > (air + pap) / 2).astype(np.float32), 2 * q + 1); s[nd.uniform_filter(z.astype(np.float32), 2 * q + 1) > 1e-6] = -1; s = s[tuple(slice(q, -q) for _ in range(3))]; W.append(float((s >= .999).sum() / max((s >= 0).sum(), 1)))
        P = np.argwhere(((s >= at[0]) & (s < at[1]))[::4, ::4, ::4]) * 4; P = P[np.random.default_rng(e).permutation(len(P))[:cubes]]
        for i in P: x = (v[tuple(slice(a, a + 2 * q + 1) for a in i)].astype(np.float32) - air) / (pap - air); G = [x] + [nd.gaussian_filter(x, a / um) for a in (9.6, 19.2, 38.4)]; O.append([x.mean(), *((G[a] - G[a + 1]).std() for a in range(3)), G[3].std(), (G[1] < .5).mean(), (G[1] > 1.5).mean(), *np.percentile(G[1], [1, 99])])
    return np.r_[np.mean(O, 0), np.mean(W)] if len(O) >= 8 else None
def of_real(D):   # a scan's air and papyrus from its real boxes: ours in its look are read by the same two, for found in ours they hang on how solid those are
    from scipy import ndimage as nd
    H = np.zeros(256)
    for d in D: t = boxes.head(d); v = np.fromfile(d + "/ct.u8", np.uint8).reshape([int(x) for x in t["n"]]); f = nd.gaussian_filter(v.astype(np.float32), 1.5 * 9.6 / max(float(t["um"][0]), 9.6)); H += np.bincount(np.rint(f[~nd.binary_dilation(v == 0, iterations=4)]).astype(int), minlength=256)
    return levels(H)
def inside(real, made, at, cubes, every):   # greys in parts of papyrus - air, air and papyrus as the scan's real boxes have them. under_10 .. over_38: deviation of what varies at that size, um; dark: share under half way to air; whole: share of ALL cubes with .999 and more papyrus
    from multiprocessing import Pool
    B = {}
    for y, d in [(0, d) for d in real] + [(1, d) for d in made]: B.setdefault((scan(d), y), []).append(d)
    K = [k for k in sorted(B) if not (real and made) or all((k[0], y) in B for y in (0, 1))]
    with Pool(max(1, min(6, (os.cpu_count() or 2) // 2, len(K)))) as p: T = [n for n, y in K if not y and (n, 1) in K]; T = dict(zip(T, p.map(of_real, [B[n, 0] for n in T], 1))); R = {k: v for k, v in zip(K, p.map(inside1, [(B[k], at, cubes, T.get(k[0])) for k in K], 1)) if v is not None}
    print(f"{'papyrus %g to %g' % tuple(at):32s}" + "".join(f"{x:>9s}" for x in INSIDE)); say = lambda n, v: print(f"{n:32s}" + "".join(f"{x:9.3f}" for x in v)); both = [k for k, y in R if y == 0 and (k, 1) in R]
    if every or not both: [say(f"{re.sub('^PHerc', '', k)} {'ours' if y else 'real'}", v) for (k, y), v in R.items()]
    if both: a, b = (np.array([R[k, y] for k in both]) for y in (0, 1)); say(f"real, median of {len(both)} scans", np.median(a, 0)); say("ours", np.median(b, 0)); say("scans in which ours is less, %", 100 * (b < a).mean(0))
def depth(files, least=200):   # critic depth's files: how far the answer falls, band by band
    R = {}; O = ("grain", "shade", "both", "up", "down")
    for f in files:
        for l in open(f).read().splitlines()[1:]: t = l.split("\t"); R.setdefault(t[0], np.full((5, 11, 6), np.nan))[O.index(t[1]), int(t[2])] = [float(x) for x in t[3:9]]
    B = [b for b in R if R[b][0, 0, 0] >= least]; V = np.array([R[b] for b in B]); fall = V[..., 1] - V[..., 2]; g = np.random.default_rng(3); ax = [np.unique([k(b) for b in B], return_inverse=True)[1] for k in (scan, lambda b: re.search(r"_s(\d+)_", b)[1])]
    W = np.array([np.prod([np.bincount(g.integers(0, i.max() + 1, i.max() + 1), minlength=i.max() + 1)[i] for i in ax], 0) for _ in range(2000)], float); W = W[W.sum(1) > 0]; W /= W.sum(1)[:, None]; near = lambda x: x[..., 3:6].mean(-1); mid = lambda x: x[..., [7, 0, 1]].mean(-1)
    say = lambda n, x: print(f"{n:34s}" + "".join(f"{v:9.3f}" for v in x)); err = lambda x: float((W @ x).std())
    print(f"{len(B)} pieces, {ax[0].max() + 1} scans, {ax[1].max() + 1} rolls; the unchanged answer {V[:, 0, 0, 1].mean():.2f} (over 0: ours), pieces {np.sort(V[:, 0, 0, 1]).round(1).tolist()}"); print(f"{'band: 0 the middle, 4 the seam':34s}" + "".join(f"{x:>9s}" for x in [*map(str, range(8)), "all", "3-5", "7-1"]))
    say("mean grey, air 0, papyrus 1", V[:, 0, :, 4].mean(0)); say("rms of the fine part", V[:, 0, :, 5].mean(0))
    for i, o in enumerate(O):
        if np.isnan(fall[:, i]).any(): continue
        F, G = fall[:, i], V[:, i, :, 3]; say(f"{o}: the answer falls by", F.mean(0)); say("  error", [err(F[:, k]) for k in range(11)]); say("  grey changed", G.mean(0)); d = near(F) - mid(F); m = F[:, :8].mean(1); e = near(F).mean() / near(G).mean() - mid(F).mean() / mid(G).mean(); q = W @ np.stack([near(F), near(G), mid(F), mid(G)], 1)
        print(f"  the three bands at once: round the seam {F[:, 9].mean():.3f}, round the joint {F[:, 10].mean():.3f}, difference {(F[:, 9] - F[:, 10]).mean():+.3f} +- {err(F[:, 9] - F[:, 10]):.3f}")
        print(f"  round the seam {near(F).mean():.3f}, round the joint {mid(F).mean():.3f}, difference {d.mean():+.3f} +- {err(d):.3f}; mean of the bands {m.mean():.3f}; for a tenth of grey changed: seam {near(F).mean() / near(G).mean() / 10:.3f}, joint {mid(F).mean() / mid(G).mean() / 10:.3f}, difference {e / 10:+.3f} +- {float((q[:, 0] / q[:, 1] - q[:, 2] / q[:, 3]).std()) / 10:.3f}")
def seam(d, by):   # unseen.f32 of the parts: box, z y x (um), answer, share, weight, seam or joint
    L = [l.rstrip("\n").split("\t") for l in open(d + "/list")]; nm = [os.path.basename(l[3].rstrip("/")) for l in L]; roll = [re.search(r"_s(\d+)_", n)[1] for n in nm]; R = np.concatenate([np.fromfile(p + "/unseen.f32", "f4").reshape(-1, 8) for p in runs(d)]); b = R[:, 0].astype(int); y = R[:, 7] > 0; one = lambda k: auc(R[k, 4], y[k], R[k, 6]); g = np.random.default_rng(3)
    v = {r: one(np.isin(b, [i for i in range(len(nm)) if roll[i] == r])) for r in sorted({roll[i] for i in set(b.tolist())})}; x = np.array(list(v.values())); m = x[g.integers(0, len(x), (4000, len(x)))].mean(1); print(f"{os.path.basename(d)}: seam or joint {x.mean():.3f} +- {m.std():.3f} over {len(x)} rolls;", " ".join(f"{r} {a:.3f}" for r, a in v.items()), f"; {len(R)} places, at a seam {y.mean():.2f}")
    if by:
        F = {}
        for f in by: h, *t = [l.rstrip("\n").split("\t") for l in open(f)]; F.update({q[0]: float(q[h.index("press_faint")]) for q in t})
        K = [i for i in range(len(nm)) if (b == i).sum() > 200 and 0 < y[b == i].mean() < 1]; f = np.array([F[nm[i]] for i in K]); a = np.array([one(b == i) for i in K]); rr = np.array([roll[i] for i in K]); fit = lambda k: np.polyfit(f[k], a[k], 1); s, c = fit(slice(None)); B = []
        for _ in range(2000):
            k = np.concatenate([np.flatnonzero(rr == q) for q in g.choice(sorted(v), len(v))])
            if len(set(f[k])) > 2: B.append(fit(k))
        e = np.std(B, 0); print(f"  by piece ({len(K)}): at a seam drawn at nothing {c:.3f} +- {e[1]:.3f}, at .25 {c + .25 * s:.3f}, slope {s:+.2f} +- {e[0]:.2f}"); [print(f"    faint {q[0]:.2f} to {q[-1]:.2f}: {np.mean([a[i] for i in p]):.3f} ({len(p)})") for p in np.array_split(np.argsort(f), 4) for q in [f[p]]]
def main():
    a = sys.argv[1:]
    if not a or a[0] not in ("deal", "pair", "halves", "scanners", "score", "rolls", "worst", "inside", "depth", "seam"): sys.exit(__doc__)
    K = int(arg(a, "--folds", 4)); out = left_out(); real = [d for d in arg(a, "--real", [], True) if os.path.basename(d.rstrip("/")) not in out]; made = arg(a, "--made", [], True); f = fold_of(K)
    for d in real: boxes.lines(d.rstrip("/"))   # each is asked about, however old the list
    if a[0] == "deal":
        L = [(0, f(scroll(scan(d))), scan(d), d) for d in real] + [(1, f(scroll(scan(d))), scan(d), d) for d in made]; R = {}
        if "--both" in a:   # only scrolls that both kinds show: one that only the real side has would give the kinds away
            q = [{scroll(l[2]) for l in L if l[0] == k} for k in (0, 1)]; gone = sorted(q[0] ^ q[1]); L = [l for l in L if scroll(l[2]) not in gone]; print("left out, on one side only:", *(gone or ["none"]))
        for _, k, _, d in [l for l in L if l[0]]:
            q = re.search(r"_s(\d+)_", os.path.basename(d))   # (none: a real box painted anew; it lies in its scroll's fold, as the real one does)
            if q: R.setdefault(q[1], set()).add(k)
        if any(len(v) > 1 for v in R.values()): sys.exit(f"a roll lies in two folds: {R}")
        write(a[1], L)
    elif a[0] == "halves":
        S = sorted({scroll(scan(d)) for d in real}); r = np.random.default_rng(int(arg(a, "--seed", 1))); kind = {}
        for k in range(K): T = [s for s in S if f(s) == k]; p = r.permutation(len(T)); kind.update({T[i]: int(j % 2) for j, i in enumerate(p)})   # evenly in every fold
        write(a[1], [(kind[scroll(scan(d))], f(scroll(scan(d))), scan(d), d) for d in real])
    elif a[0] == "scanners":
        um = {d: next(l.split()[1] for l in boxes.lines(d) if l.startswith("um ")) for d in real}; write(a[1], [(int(um[d] == "9.3620"), f(scroll(scan(d))), scan(d), d) for d in real if um[d] in ("9.3620", "8.6400")])
    elif a[0] == "pair": sh = [float(x) for x in arg(a, "--share", "0,1.01").split(",")]; print("%.3f against %.3f: %+.3f +- %.3f" % pair(a[1].rstrip("/"), a[2].rstrip("/"), sh, by_scroll=arg(a, "--by", "scan") == "scroll"))
    elif a[0] == "worst": worst(a[1].rstrip("/"), a[2], arg(a, "--by", [], True), int(arg(a, "--n", 20)), [float(x) for x in arg(a, "--at", ".1,1.01").split(",")])
    elif a[0] == "inside": inside(real, made, [float(x) for x in arg(a, "--at", ".95,1.01").split(",")], int(arg(a, "--cubes", 24)), "--all" in a)
    elif a[0] == "depth": depth(a[1:])
    elif a[0] == "seam": seam(a[1].rstrip("/"), arg(a, "--by", [], True))
    elif a[0] == "rolls":
        n = int(a[1])
        for s in a[2:]: k = f(scroll(s)); print(s, k, *[i for i in range(n) if i % K == k])
    else:
        share = arg(a, "--share"); share = share and [float(x) for x in share.split(",")]; print(f"{'run':34s} unseen            by fold                     seen")
        for d in [x for x in a[1:] if not x.startswith("--") and os.path.isdir(x)]: m, e, v, q = score(d, int(arg(a, "--boot", 1000)), "unseen", share); print(f"{os.path.basename(d.rstrip('/')):34s} {m:.3f} +- {e:.3f}   {' '.join('%.3f' % x for x in v):28s} {score(d, 2, 'seen', share)[0]:.3f}{'   rolls ' + ' '.join(f'{k} {x:.3f}' for k, x in q.items()) if q else ''}", flush=True)
if __name__ == "__main__": os.environ.setdefault("REAL_FOR", "paint"); main()   # real boxes are asked about for the painter and its critic (boxes.py)
