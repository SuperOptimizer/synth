"""style.py SET OUT [--hand NAME,..] [--use learn|judge|all] [--texts DIR] [--near DIR] [--sure .8]: a hand's measures and its own letters, out of ink maps of its writing in which a net has found letters (ink2d reader read: SET/NAME.got and .got.p).
OUT/hands.tsv: a line a hand as in data/text/hands.tsv. OUT/HAND.txt: its letters as pen paths (the form of data/text/letters.txt), traced along the map's bare lines (SET/NAME.ln); letters too few to trace come from the scribe in DIR of
--near whose letters are most like it. SET/NAME.let: the letters that are believed, for training.
--texts: what a letter may be is also asked of its neighbours on the line, by how often three letters follow each other in Greek prose. Printed: whether the found rows are Greek: log2 chance a letter of the row as read, against the same row read
backwards. A tool for us: nothing here is a reading of a scroll."""
import glob, os, sys
from collections import defaultdict
import numpy as np
from scipy import ndimage as nd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import hands as HA
U = .037448; L = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡϹΤΥΦΧΨΩ"; BASE = [i for i, c in enumerate(L) if c not in "ΡΦΨΥΒΞΖ"]
def rows_of(g):
    """letters in rows: each joined to its nearest neighbour on the right at the same height; lists of indices"""
    if not len(g): return []
    c = np.stack([(g[:, 1] + g[:, 3]) / 2, (g[:, 2] + g[:, 4]) / 2], 1); h = np.median(g[:, 3] - g[:, 1]); o = np.argsort(c[:, 1]); s = c[o, 1]; nx = -np.ones(len(g), int); pv = -np.ones(len(g), int); E = []
    for i in range(len(g)):
        a, b = np.searchsorted(s, [c[i, 1] + .15 * h, c[i, 1] + 2. * h]); j = o[a:b]
        if len(j): d = c[j] - c[i]; k = np.abs(d[:, 0]) < .45 * h; E += [(e, i, m) for e, m in zip(d[k, 1] + 2 * np.abs(d[k, 0]), j[k])]
    for e, i, j in sorted(E):
        if nx[i] < 0 and pv[j] < 0: nx[i] = j; pv[j] = i
    R = []
    for i in np.flatnonzero(pv < 0):
        r = [int(i)]
        while nx[r[-1]] >= 0: r.append(int(nx[r[-1]]))
        R.append(r)
    return R
def greek(D):
    """log chances of a letter after two others, from our texts as written"""
    C = np.full((24, 24, 24), .02); B = np.full((24, 24), .5); S = "ABGDEZHQIKLMNCOPRSTUFXYW"; import subprocess
    for f in glob.glob(D + "/*.txt"):
        t = np.array([S.find(c) for c in open(f, encoding="ascii", errors="ignore").read()]) if f.endswith(".beta.txt") else np.array([L.find(c) for c in subprocess.run([os.environ["SCRIPT"], "say", f], capture_output=True).stdout.decode("utf8")]); t = t[t >= 0]
        np.add.at(C, (t[:-2], t[1:-1], t[2:]), 1); np.add.at(B, (t[:-1], t[1:]), 1)
    b = B / B.sum(1, keepdims=True); return np.log((C + 4 * b[None]) / (C + 4 * b[None]).sum(2, keepdims=True)), np.log(b)
def smooth(e, T, B):
    """e [n, 24]: log chances of each letter by its looks. The chances given the whole row (two letters back), and the row's log chance under Greek alone for its best letters"""
    n = len(e)
    if n < 3: q = np.exp(e - e.max(1, keepdims=True)); return q / q.sum(1, keepdims=True)
    f = np.zeros((n, 24, 24)); f[1] = e[0][:, None] + e[1][None] + B; lse = lambda a, x: (m := a.max(x, keepdims=True)).squeeze(x) + np.log(np.exp(a - m).sum(x))
    for i in range(2, n): f[i] = lse(f[i - 1][:, :, None] + T, 0) + e[i][None]
    b = np.zeros((n, 24, 24))
    for i in range(n - 2, 0, -1): b[i] = lse(T + e[i + 1][None, None] + b[i + 1][None], 2)
    p = np.zeros((n, 24)); g = f + b
    for i in range(1, n): q = np.exp(g[i] - g[i].max()); q /= q.sum(); p[i] = q.sum(0); p[0] = q.sum(1) if i == 1 else p[0]
    return p
def main():
    a = sys.argv; g = lambda k, d: a[a.index(k) + 1] if k in a else d; S, out = a[1], a[2]; use = g("--use", "all"); only = g("--hand", ""); only = only.split(",") if only else None; least = float(g("--sure", ".8")); os.makedirs(out, exist_ok=True); lm = greek(g("--texts", "")) if "--texts" in a else None
    ref = {}
    for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), *(("..", "..", "data", "text") if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data/text")) else ("..", "data")), "letters.txt"), encoding="utf8"):
        if l[0] != "#" and l.split()[1] == "1": ref[l[0]] = float(l.split()[3])
    P = defaultdict(list)
    for l in open(S + "/pieces.tsv"):
        v = l.split()
        if l[0] != "#" and (only is None or v[1] in only) and use in ("all", v[4]) and os.path.exists(f"{S}/{v[0]}.got"): P[v[1]].append((v[0], int(v[2]), int(v[3])))
    near = {}
    for f in glob.glob(g("--near", "-") + "/*.txt"):
        D = defaultdict(list)
        for l in open(f, encoding="utf8"):
            if l[0] != "#": D[l[0]].append(l)
        near[os.path.basename(f)[:-4]] = D
    def strokes(l): w = float(l.split()[3]); return [np.array([[1 - float(q.split(",")[1]), float(q.split(",")[0]) / 1.] for q in s.split()], float) for s in l.split(":")[1].split("|")], w
    K = ["name", "height", "width", "gap", "line", "col", "cgap", "rows", "slant", "lean", "pen", "contrast", "nib", "shape", "wobble", "bob", "tilt", "hand"]; T = open(out + "/hands.tsv", "w", newline="\n"); T.write("\t".join(K) + "\n")
    for hd, V in sorted(P.items()):
        H, Wd, G, LD, BB, TI, SL, PEN = [], [], [], [], [], [], [], []; F = defaultdict(list); ff = bb = nn = 0; nl = 0; XX = []
        for nm, ny, nx in V:
            q = np.loadtxt(f"{S}/{nm}.got", ndmin=2).reshape(-1, 6); p = np.loadtxt(f"{S}/{nm}.got.p", ndmin=2).reshape(-1, 24)
            if len(q) < 5: open(f"{S}/{nm}.let", "w").close(); continue
            R = rows_of(q); e = np.log(p / p.sum(1, keepdims=True) + 3e-3); pp = np.exp(e) / np.exp(e).sum(1, keepdims=True)
            if lm:
                for r in R:
                    if len(r) >= 3: pp[r] = smooth(e[r], *lm)
                    if len(r) >= 6: k = np.argmax(p[r], 1); ff += lm[0][k[:-2], k[1:-1], k[2:]].sum() / np.log(2); k = k[::-1]; bb += lm[0][k[:-2], k[1:-1], k[2:]].sum() / np.log(2); nn += len(r) - 2
            best = pp.argmax(1); long = np.zeros(len(q), int)
            for r in R: long[r] = len(r)
            sure = pp.max(1) * np.minimum(1, q[:, 5] / .35) * (long >= 3); nl += len(q); ln = np.memmap(f"{S}/{nm}.ln", "u1", "r", shape=(ny, nx)); u = np.memmap(f"{S}/{nm}.u8", "u1", "r", shape=(ny, nx))
            with open(f"{S}/{nm}.let", "w", newline="\n") as f: [f.write("%d %.1f %.1f %.1f %.1f %.3f\n" % (best[i], *q[i, 1:5], sure[i])) for i in range(len(q)) if long[i] >= 3]
            C = []
            for r in R:
                if len(r) < 4: continue
                r = np.array(r); b = q[r, 1:5]; k = np.isin(best[r], BASE); z = np.arange(len(r))
                if k.sum() < 3: continue
                h = np.median((b[:, 2] - b[:, 0])[k]); xm = (b[:, 1] + b[:, 3]) / 2; ft = np.polyfit(xm[k], b[k, 2], 1) if k.sum() > 4 and np.ptp(xm[k]) > 6 * h else np.array([0, np.median(b[k, 2])]); base = np.polyval(ft, xm); H.append((h, len(r))); BB.append(np.std((b[:, 2] - base)[k])); TI.append((-np.degrees(np.arctan(ft[0])), len(r)))
                G += list(((b[1:, 1] - b[:-1, 3]) / h)[(b[1:, 1] - b[:-1, 3]) < .6 * h]); w = np.array([ref[L[i]] for i in best[r]]); Wd += list(((b[:, 3] - b[:, 1]) / h / w)[(sure[r] > .6) & (best[r] != 8)]); C.append((xm[0], xm[-1], np.median(base), h)); XX += [(xm[0], xm[-1])]
                for i, bs in zip(r, base):
                    if sure[i] < least: continue
                    y0, x0, y1, x1 = q[i, 1:5]; m = .12 * h; Y0, X0, Y1, X1 = [int(max(0, c)) for c in (y0 - m, x0 - m, y1 + m + 1, x1 + m + 1)]; t = np.asarray(ln[Y0:Y1, X0:X1]) > 150
                    if t.size < 80: continue
                    lb, n = nd.label(t, np.ones((3, 3)))
                    if not n: continue
                    cy, cx = np.array(nd.center_of_mass(t, lb, range(1, n + 1))).T; keep = np.r_[False, (cx > m * .6) & (cx < t.shape[1] - m * .6) & (cy > m * .6) & (cy < t.shape[0] - m * .6)]; t = HA.thin(keep[lb]); E = HA.trace(t)
                    if not E or not .7 * h < sum(map(len, E)) < 7 * h: continue
                    Z = [HA.points(e) for e in E]; A = np.concatenate(Z); lo, hi = A.min(0), A.max(0)
                    if hi[0] - lo[0] < .6 * (y1 - y0): continue
                    Z = [np.stack([(bs - (z[:, 0] + Y0)) / h, (z[:, 1] - lo[1]) / h], 1) for z in Z]; F[int(best[i])].append((sure[i], Z, (hi[1] - lo[1]) / h, HA.look([(z - lo) / np.maximum(hi - lo, 1) for z in [HA.points(e) for e in E]])))
                    if sure[i] > .9 and best[i] in (8, 6, 12, 18, 15, 9): ys, xs = np.nonzero(t); s = np.polyfit(ys, xs, 1)[0] if best[i] == 8 and len(ys) > 8 else None; SL += [np.degrees(np.arctan(-s))] if s is not None else []
            for x0, x1, y, h in C:   # the next row below that stands under this one
                d = [c[2] - y for c in C if c[2] > y + 1.1 * h and min(x1, c[1]) - max(x0, c[0]) > .4 * (x1 - x0)]
                if d: LD.append(min(d))
            k = np.asarray(u) ; s = np.asarray(ln) > 200; PEN.append(((k > 1 + 254 * .5).sum(), s[k > 1 + 254 * .5].sum()))
        if not H: print(hd, "no rows found"); continue
        med = lambda v: float(np.median(v)) if len(v) else 0.; wm = lambda v: float(np.median(np.repeat([x[0] for x in v], [x[1] for x in v]))); h = wm(H) * U; line = med(LD) * U; pen = sum(x[0] for x in PEN) / max(1, sum(x[1] for x in PEN)) * U
        print(f"{hd}: {nl} letters found; height {h:.2f} mm, line {line:.2f}, gap {med(G):.2f}, width {med(Wd):.2f}, slant {med(SL):.1f} ({len(SL)}), ink {pen:.2f} mm wide;", "Greek forwards %.2f, backwards %.2f bits a letter over %d" % (ff / max(nn, 1), bb / max(nn, 1), nn), flush=True)
        T.write("\t".join([hd] + ["%.3g" % x for x in (h, med(Wd) or 1, max(0, med(G)), line, 55, 10, 34, med(SL), 1.5, .3, .2, 35, .008, .012, med(BB) * U, wm(TI))] + [str(11 + len(hd))]) + "\n")
        O = []; own = []
        for c in range(24):
            v = F.get(c, [])
            if len(v) < 3: continue
            X = np.stack([x[3] for x in v]); mid = (X @ X.T).mean(1) * np.array([x[0] for x in v]); I = np.argsort(-mid)[:max(2, min(12, int(.5 * len(v))))]; own.append(L[c])
            for n, i in enumerate(I): O.append("%s %d 1 %.2f : %s" % (L[c], n + 1, max(.1, v[i][2]), " | ".join(" ".join("%.3f,%.3f" % (x, y) for y, x in z[:16]) for z in v[i][1][:12])))
        if near:
            def like(D): return np.mean([max(float(HA.look([(z - np.concatenate(s).min(0)) / np.maximum(np.ptp(np.concatenate(s), 0), .05) for z in s]) @ x[3]) for s in [strokes(l)[0] for l in D[L[c]][:4]] for x in F[c][:6]) if D.get(L[c]) else .5 for c in F if len(F[c]) >= 3] or [0])
            b = max(near, key=lambda n: like(near[n])); O += [l.rstrip("\n") for c in L if c not in own for l in near[b].get(c, [])]; print("   own letters:", "".join(own), "| the others from", b)
        open(f"{out}/{hd}.txt", "w", encoding="utf8", newline="\n").write(f"# {hd}: letters traced out of its ink map by tools/text/style.py; what net marks are, not a reading\n" + "\n".join(O) + "\n")
if __name__ == "__main__": main()
