"""fit.py MEASURED.tsv OUT.tsv --net FILE --set DIR --text FILE --work DIR [--only A,B] [--look HAND] [--first 12 --more 5]: a hand's dials for src/script.c and strip.py, out of what tools/text/measure.py found in its ink maps.
Line distance, slant, column and gap are taken over where they are measures at all; letter height less what the pen adds, which is known from drawn pages (.5 mm). Letter width, the gap between letters, the wear and its grain are searched for together: pages are drawn with
--first settings spread over the ranges, measured by the same tool as the real maps, and straight lines through the results say where to look next, --more times. Taken is the drawn page nearest to the scroll in marked share, size of blobs, runs along the line and patchiness;
its distance `miss` (a mean difference in %) says how near that is. OUT: lines as in data/text/hands.tsv with wear, grain, miss, and the measures that stand for `plain`'s because the scroll has none. SCRIPT, INK2D: the programs."""
import os, subprocess, sys
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None; HERE = os.path.dirname(os.path.abspath(__file__)); K = ["name", "height", "width", "gap", "line", "col", "cgap", "rows", "slant", "lean", "pen", "contrast", "nib", "shape", "wobble", "bob", "tilt", "hand"]
def page(work, nm, words):
    o = f"{work}/{nm}"; subprocess.run([sys.executable, HERE + "/strip.py", words[0], o, *map(str, words[1:])], check=True, stdout=subprocess.DEVNULL); h, w = [int(x) for l in open(o + ".txt", encoding="utf8") if l.startswith("n ") for x in l.split()[1:]]; u = np.fromfile(o + ".ink", "u1").reshape(h, w)[::2, ::2]; Image.fromarray(np.ascontiguousarray(u)).save(f"{o}-000.png"); [os.remove(o + e) for e in (".ink", ".pen", ".letters", ".txt")]
    open(o + ".s", "w").write(f"{nm}\tsample\t0\t-\t-\t.01\n"); r = subprocess.run([sys.executable, "-W", "ignore", HERE + "/measure.py", work, o + ".s", o + ".m"], check=True, capture_output=True, text=True); L = open(o + ".m").read().splitlines(); return dict(zip(L[1][2:].split("\t"), L[2].split("\t"))) if len(L) > 2 else None
S = ["marked_plain", "marked", "blob", "bare_run", "ink_run", "patchy"]; WT = np.array([1, .7, .35, 1, 1, .5]); D = ["width", "gap", "wear", "grain"]; LO, HI = np.array([.8, .1, .03, .1]), np.array([1.9, 1.1, .7, .95])
def main():
    a = sys.argv; g = lambda k, d=None: a[a.index(k) + 1] if k in a else d; L = open(a[1]).read().splitlines(); H = L[1][2:].split("\t"); only = g("--only"); work = g("--work"); os.makedirs(work, exist_ok=True); n1, n2 = int(g("--first", "12")), int(g("--more", "5"))
    out = open(a[2], "w", newline="\n"); out.write("\t".join(K + ["wear", "grain", "miss", "not_measured"]) + "\n"); lg = lambda q: np.log([max(1e-3, float(q[k])) for k in S]); P = np.mod(.5 + np.outer(np.arange(1, n1 + 1), 1 / 1.16730397826 ** np.arange(1, 5)), 1)   # evenly spread points
    for l in L[2:]:
        m = dict(zip(H, l.split("\t")))
        if only and m["scroll"] not in only.split(","): continue
        no = []; f = lambda k: float(m[k]); line = 5. if m["line"] == "-" else f("line")
        if m["line"] == "-": no.append("line")
        elif line > 9: line /= 2; no.append("line:half")   # no letters of 2 mm stand 10 mm apart: every second line
        if m["step"] == "-": col, cg = 55., 10.; no.append("col")
        else: cg = f("cgap"); col = f("step") - cg
        h = max(1., f("height") - .5); sl = f("slant"); want = lg(m); X, Y = [], []; miss = lambda y: float(np.sqrt((((y - want) * WT) ** 2).sum() / (WT ** 2).sum()))
        for t in range(n1 + n2):
            if t < n1: x = LO + P[t] * (HI - LO)
            else:   # straight lines through what was drawn, the nearer pages counting for more; the best place on them within the ranges
                U0 = (np.array(X) - LO) / (HI - LO); V = np.array(Y); w = np.array([np.exp(-3 * miss(y)) for y in V])[:, None]; A = np.c_[np.ones(len(U0)), U0] * w; C = np.linalg.solve(A.T @ A + .02 * np.diag([0, 1, 1, 1, 1]), A.T @ (V * w)); r = np.random.default_rng(t); Z = r.random((40000, 4)); b = U0[np.argmin([miss(y) for y in V])]
                e = (((C[0] + Z @ C[1:] - want) * WT) ** 2).sum(1) + .15 * ((Z - b) ** 2).sum(1); x = LO + Z[e.argmin()] * (HI - LO)
            q = page(work, f"{m['scroll']}t{t}", [g("--text"), "--style", "plain", "--look", g("--look", m["scroll"]), "--set", g("--set"), "--net", g("--net"), "--height", h, "--line", line, "--slant", sl, "--rows", 11, "--cols", "1,1", "--col", 60, "--seed", 11, "--steps", 10, "--threads", 6] + [z for k, v in zip(D, x) for z in ("--" + k, round(float(v), 3))])
            if q: X.append(x); Y.append(lg(q))
        if len(X) < 6: print(m["scroll"], "too few pages showed lines"); continue
        i = int(np.argmin([miss(y) for y in Y])); x = X[i]; print(f"{m['scroll']}: " + ", ".join("%s %.2f" % z for z in zip(D, x)) + f"; miss {100 * (np.exp(miss(Y[i])) - 1):.0f} % (best of the first {n1}: {100 * (np.exp(min(miss(y) for y in Y[:n1])) - 1):.0f}) | " + ", ".join("%s %.3g of %.3g" % (k, np.exp(y), np.exp(z)) for k, y, z in zip(S, Y[i], want)), flush=True)
        r = dict(name=m["scroll"], height=round(h, 2), width=round(x[0], 2), gap=round(x[1], 2), line=round(line, 2), col=round(col), cgap=round(cg), rows=34, slant=round(sl, 1), lean=1.5, pen=.34, contrast=.25, nib=35, shape=.035, wobble=.02, bob=.05, tilt=0, hand=11); out.write("\t".join(map(str, [r[k] for k in K] + [round(x[2], 2), round(x[3], 2), round(100 * (np.exp(miss(Y[i])) - 1)), ",".join(no) or "-"])) + "\n"); out.flush()
if __name__ == "__main__": main()
