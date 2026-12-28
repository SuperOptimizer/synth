"""covers.py: what does a trained critic go by? A part of the picture is covered in real boxes and in ours alike, the critic is asked again at the same places, and what brings the two kinds' answers together is what told them apart. No training.

    critic levels LIST D/greys.txt
    python tools/covers.py cut LIST FOLD D --greys D/greys.txt [--boxes 2] [--side 256] [--procs 2] [NAME ..]     every box of the fold covered: D/NAME/BOX and D/NAME.FOLD.list (none: not covered, same cut)
    critic score D/NAME.FOLD.list --net NET --out D/ans/NAME.FOLD.S.f32 --tests 96 --greys D/greys.txt [--levels ..]   for every NAME, by nets that never saw the fold; S: which net
    python tools/covers.py say D [--less NAME]                                                                       share of the gap (ours less real, in logits) that each cover closes; with --less, against one cover, paired

NAME, in papyrus (what lies over half way from air to papyrus after a blur of .7 voxel, hollows under 27 voxels with it; `round it`: the mean of 40 um, papyrus only):
    fine    detail finer than 3 voxels smoothed away          mid     detail from 3 voxels to 40 um taken out, the finer kept
    shave   what is brighter than round it held at the 90 %   dark    what is darker held at the 10 % point
    greys   OURS ONLY: how far papyrus differs from round it, given the real look's distribution by rank; places stay
    pores   closed hollows under 3000 voxels filled           crumbs  loose bits under 2000 voxels taken out of the gaps
    flat    papyrus deeper than 2 voxels is its surroundings  edge    2.5 voxels to either side of a face: one and the same ramp
    gap     air deeper than 2 voxels is plain air             shape   flat, edge and gap at once
What it cannot say: a covered picture is one the critic never learned from, so its answers there are guesses of a kind; trust the order of the rows, not the per cent. Covers overlap (a hollow is dark detail too), so the rows do not add up.
A cover that moves real as far as ours closes nothing and says nothing. And what one critic goes by need not be all there is: mend it, train afresh, ask again.
Greys are read by the two levels of the uncovered boxes (--greys), weights and shares of papyrus are those of the uncovered places, so that a cover changes the picture and nothing else."""
import argparse, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import boxes   # asks forbid.py before a real box is opened

NAMES = ["fine", "mid", "shave", "dark", "greys", "pores", "crumbs", "gap", "edge", "flat", "shape"]
QS = np.r_[0, .1, .5, np.arange(1, 100), 99.5, 99.9, 100]


def blur(x, s):
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(x, s, truncate=3)


def middle(v, side): w = [min(side, s) for s in v.shape]; o = [(s - k) // 2 for s, k in zip(v.shape, w)]; return v[tuple(slice(a, a + k) for a, k in zip(o, w))]


def parts(v, um, air, pap):
    """the picture in papyrus = 1, air = 0, and what is what in it"""
    from scipy.ndimage import distance_transform_edt as far, label
    x = (v.astype("f4") - air) / (pap - air); a = blur(x, .7) < .5; lb, _ = label(a); c = np.bincount(lb.ravel()); c[0] = 0; a = (c >= 27)[lb]; pore = ((c >= 27) & (c < 3000))[lb]; f = (~a).astype("f4"); s = 40 / um
    return dict(x=x, air=a, pore=pore, f=f, s=s, round=blur(x * f, s) / np.maximum(blur(f, s), .03), deep=far(~a).astype("f4"))


def quantiles(p, seen): m = (p["deep"] > 2) & seen; d = (p["x"] - p["round"])[m][::11]; return int(m.sum()), (np.percentile(d, QS) if len(d) else np.zeros(len(QS)))


def cover(name, p, seen, real_q=None):
    """the covered picture; real_q: quantiles for `greys`, None: leave it (a real box)"""
    from scipy.ndimage import binary_dilation, distance_transform_edt as far, label
    x, a, f, s, rd = p["x"], p["air"], p["f"], p["s"], p["round"]; m = p["deep"] > 2; put = lambda y, w, z: np.where(w, z, y); cut = lambda q: np.percentile((x - rd)[m][::11], q) if m.any() else 0
    if name == "none": return x
    if name in ("fine", "mid"): g = blur(x * f, 1.27) / np.maximum(blur(f, 1.27), .05); return put(x, m, g if name == "fine" else x - g + rd)
    if name == "shave": return put(x, m, np.minimum(x, rd + cut(90)))
    if name == "dark": return put(x, m, np.maximum(x, rd + cut(10)))
    if name == "greys": return x if real_q is None else put(x, m, rd + np.interp(x - rd, quantiles(p, seen)[1] + np.arange(len(QS)) * 1e-7, real_q).astype("f4"))
    if name == "pores": g = (~a).astype("f4"); return put(x, binary_dilation(p["pore"]), blur(x * g, s) / np.maximum(blur(g, s), .03))
    if name == "crumbs": lb, _ = label(~a); c = np.bincount(lb.ravel()); c[0] = 0; return put(x, binary_dilation(((c > 0) & (c < 2000))[lb], iterations=2), 0)
    if name not in ("flat", "edge", "gap", "shape"): sys.exit("covers: no cover " + name)
    y = x; out = far(a).astype("f4") if name != "flat" else None
    if name in ("flat", "shape"): y = put(y, m, rd)
    if name in ("edge", "shape"): y = put(y, np.where(a, out, p["deep"]) <= 2.5, rd * blur(f, .8))
    if name in ("gap", "shape"): y = put(y, a & (out > 2), 0)
    return y


def load(l, lv, side): h = boxes.head(l[3]); v = middle(np.fromfile(l[3] + "/ct.u8", "u1").reshape([int(k) for k in h["n"]]), side); return v, parts(v, float(h["um"][0]), *lv[l[2]])


def look_q(j): l, lv, side = j; v, p = load(l, lv, side); return l[2], quantiles(p, v > 0)


def box(j):
    l, names, lv, side, q, d = j; v, p = load(l, lv, side); air, pap = lv[l[2]]
    for n in names:
        y = cover(n, p, v > 0, q if l[0] == "1" else None); o = f"{d}/{n}/{os.path.basename(l[3])}"; os.makedirs(o, exist_ok=True); u = np.clip(np.rint(y * (pap - air) + air), 1, 255).astype("u1"); u[v == 0] = 0; u.tofile(o + "/ct.u8")
        open(o + "/box.txt", "w", newline="\n").write("".join("n %d %d %d\n" % v.shape if t.split()[:1] == ["n"] else t for t in boxes.lines(l[3])))


def cut(a):
    from multiprocessing import Pool
    names = a.names or ["none"] + NAMES; lv = {w[0]: (float(w[1]), float(w[2])) for w in map(str.split, open(a.greys)) if len(w) == 3 and w[0][0] != "#"}; F = [l.rstrip("\n").split("\t") for l in open(a.list) if l.strip() and l[0] != "#"]; F = [l for l in F if l[1] == a.fold]
    F = [l for i, l in enumerate(F) if sum(m[0] == l[0] and m[2] == l[2] for m in F[:i]) < a.boxes]; os.makedirs(a.dir + "/ans", exist_ok=True); Q = {}
    with Pool(a.procs) as P:
        if "greys" in names:
            for k, q in P.imap(look_q, [(l, lv, a.side) for l in F if l[0] == "0"]): Q.setdefault(k, []).append(q)
            Q = {k: np.average([q[1] for q in v], 0, [q[0] + 1 for q in v]) for k, v in Q.items()}
        for _ in P.imap_unordered(box, [(l, names, lv, a.side, Q.get(l[2]), a.dir) for l in F]): pass
    for n in names: open(f"{a.dir}/{n}.{a.fold}.list", "w", newline="\n").write("".join("\t".join(l[:3] + [f"{a.dir}/{n}/{os.path.basename(l[3])}"]) + "\n" for l in F))
    print(len(F), "boxes of fold", a.fold, "covered:", " ".join(names))


def answers(d, n, k, s): r = np.fromfile(f"{d}/ans/{n}.{k}.{s}.f32", "f4").reshape(-1, 8).astype("f8"); q = np.rint(r[:, :4] * 4).astype("i8"); return r, ((q[:, 0] * 20011 + q[:, 1]) * 20011 + q[:, 2]) * 20011 + q[:, 3]


def auc(y, w, s): o = np.argsort(s, kind="stable"); y, w = y[o], w[o]; n = np.where(y, 0, w); return float((w * (np.cumsum(n) - n / 2))[y].sum() / max(n.sum() * w[y].sum(), 1e-9))


def read(d, solid):
    """NAME: {scan: ours before, real before, ours after, real after}, and the two AUCs"""
    W, A = {}, {}; files = [re.fullmatch(r"none\.(\w+)\.(\w+)\.f32", f) for f in sorted(os.listdir(d + "/ans"))]
    for k, s in [m.groups() for m in files if m]:
        r, q = answers(d, "none", k, s); scan = np.array([l.split("\t")[2] for l in open(f"{d}/none.{k}.list")])[r[:, 0].astype(int)]; y = r[:, 7] > 0; w = r[:, 6]
        for n in NAMES:
            if not os.path.exists(f"{d}/ans/{n}.{k}.{s}.f32"): continue
            e, u = answers(d, n, k, s); o = np.argsort(u, kind="stable"); i = np.clip(np.searchsorted(u[o], q), 0, len(u) - 1); m = (u[o][i] == q) & ((r[:, 5] > .95) | (not solid)); z = e[o[i], 4]
            if not (m & y).any() or not (m & ~y).any(): continue
            A.setdefault(n, []).append((auc(y[m], w[m], r[m, 4]), auc(y[m], w[m], z[m])))
            for c in np.unique(scan):
                t = [m & (scan == c) & g for g in (y, ~y)]
                if all(w[g].sum() > 0 for g in t): W.setdefault(n, {}).setdefault(c, []).append([np.average(v[g], weights=w[g]) for v in (r[:, 4], z) for g in t])
    return {n: {c: np.mean(v, 0) for c, v in t.items()} for n, t in W.items()}, {n: np.mean(v, 0) for n, v in A.items()}


def closed(x): return 1 - (x[:, 2] - x[:, 3]).mean() / (x[:, 0] - x[:, 1]).mean()


def say(a, draws=1000):
    print("closed: share of the gap (ours less real, logits) that a cover takes away, +- by scans drawn anew; the order of the rows is to be trusted, not the per cent")
    for solid in (False, True):
        W, A = read(a.dir, solid); print("solid places (over 95 % papyrus)" if solid else "all places"); print("%-8s%8s%8s%9s%7s%10s%10s%7s%9s%9s" % ("cover", "before", "after", "closed", "+-", "ours by", "real by", "scans", "AUC was", "AUC now") + (f"   less {a.less}" if a.less else ""))
        for n in sorted(W, key=lambda n: -closed(np.array(list(W[n].values())))):
            both = sorted(set(W[n]) & set(W.get(a.less, W[n]))); x = np.array([W[n][c] for c in W[n]]); g = np.random.default_rng(3); e = np.std([closed(x[g.integers(0, len(x), len(x))]) for _ in range(draws)]); t = ""
            if a.less in W and n != a.less: p, q = (np.array([W[k][c] for c in both]) for k in (n, a.less)); i = [g.integers(0, len(p), len(p)) for _ in range(draws)]; t = "%+8.0f +- %.0f" % (100 * (closed(p) - closed(q)), 100 * np.std([closed(p[j]) - closed(q[j]) for j in i]))
            print("%-8s%8.2f%8.2f%8.0f%%%6.0f%%%+10.2f%+10.2f%7d%9.3f%9.3f" % (n, (x[:, 0] - x[:, 1]).mean(), (x[:, 2] - x[:, 3]).mean(), 100 * closed(x), 100 * e, (x[:, 2] - x[:, 0]).mean(), (x[:, 3] - x[:, 1]).mean(), len(x), *A[n]) + t)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); s = p.add_subparsers(dest="do", required=True)
    c = s.add_parser("cut"); c.add_argument("list"); c.add_argument("fold"); c.add_argument("dir"); c.add_argument("names", nargs="*"); c.add_argument("--greys", required=True); c.add_argument("--boxes", type=int, default=2, help="so many of each kind a scan"); c.add_argument("--side", type=int, default=256); c.add_argument("--procs", type=int, default=2)
    c = s.add_parser("say"); c.add_argument("dir"); c.add_argument("--less", default="")
    a = p.parse_args(); (cut if a.do == "cut" else say)(a)


if __name__ == "__main__": main()
