"""fit.py MEASURED.tsv OUT.tsv --net FILE --set DIR --text FILE --work DIR [--only A,B] [--gaps .2,.5,.9] [--wears .05,.35,.65]: a hand's dials for src/script.c and strip.py, out of what tools/text/measure.py found in its ink maps.
Line distance, slant, column and gap are taken over where they are measures at all; letter height less what the pen adds, which is known from drawn pages (.5 mm). How far apart the letters stand and how much is lost cannot be told apart by looking at either alone: pages
are drawn with every pair of --gaps and --wears, measured by the same tool, and the pair is taken whose marked share and size of blobs are nearest to the scroll's (between the pairs: straight lines). OUT: lines as in data/text/hands.tsv and, last, the wear.
What is not measured is taken from `plain` and named in the last column. SCRIPT, INK2D: the programs."""
import os, subprocess, sys
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None; HERE = os.path.dirname(os.path.abspath(__file__)); K = ["name", "height", "width", "gap", "line", "col", "cgap", "rows", "slant", "lean", "pen", "contrast", "nib", "shape", "wobble", "bob", "tilt", "hand"]
def page(work, nm, words):
    o = f"{work}/{nm}"; subprocess.run([sys.executable, HERE + "/strip.py", words[0], o, *map(str, words[1:])], check=True, stdout=subprocess.DEVNULL); h, w = [int(x) for l in open(o + ".txt", encoding="utf8") if l.startswith("n ") for x in l.split()[1:]]; u = np.fromfile(o + ".ink", "u1").reshape(h, w)[::2, ::2]; Image.fromarray(np.ascontiguousarray(u)).save(f"{o}-000.png"); [os.remove(o + e) for e in (".ink", ".pen", ".letters", ".txt")]
    open(o + ".s", "w").write(f"{nm}\tsample\t0\t-\t-\t.01\n"); r = subprocess.run([sys.executable, "-W", "ignore", HERE + "/measure.py", work, o + ".s", o + ".m"], check=True, capture_output=True, text=True); L = open(o + ".m").read().splitlines(); return dict(zip(L[1][2:].split("\t"), L[2].split("\t"))) if len(L) > 2 else None
def main():
    a = sys.argv; g = lambda k, d=None: a[a.index(k) + 1] if k in a else d; L = open(a[1]).read().splitlines(); H = L[1][2:].split("\t"); only = g("--only"); work = g("--work"); os.makedirs(work, exist_ok=True); gaps = [float(x) for x in g("--gaps", ".2,.5,.9").split(",")]; wears = [float(x) for x in g("--wears", ".05,.35,.65").split(",")]
    out = open(a[2], "w", newline="\n"); out.write("\t".join(K + ["wear", "not_measured"]) + "\n")
    for l in L[2:]:
        m = dict(zip(H, l.split("\t")))
        if only and m["scroll"] not in only.split(","): continue
        no = []; f = lambda k: float(m[k]); line = 5. if m["line"] == "-" else f("line")
        if m["line"] == "-": no.append("line")
        elif line > 9: line /= 2; no.append("line:half")   # no letters of 2 mm stand 10 mm apart: every second line
        if m["step"] == "-": col, cg = 55., 10.; no.append("col")
        else: cg = f("cgap"); col = f("step") - cg
        h = max(1.1, f("height") - .5); sl = f("slant"); T = np.zeros((len(gaps), len(wears), 2))
        for i, gp in enumerate(gaps):
            for j, w in enumerate(wears):
                q = page(work, f"{m['scroll']}g{i}w{j}", [g("--text"), "--style", "plain", "--look", m["scroll"], "--set", g("--set"), "--net", g("--net"), "--height", h, "--line", line, "--gap", gp, "--slant", sl, "--wear", w, "--rows", 11, "--cols", "1,1", "--col", 60, "--seed", 11, "--steps", 10, "--threads", 8]); T[i, j] = [np.log(max(1e-4, float(q["marked_plain"]))), np.log(max(1e-2, float(q["blob"])))] if q else [-9, -9]
        want = np.log([f("marked_plain"), f("blob")]); u = np.linspace(0, len(gaps) - 1, 61); v = np.linspace(0, len(wears) - 1, 61); best = (1e9,)
        for x in u:
            for y in v:
                i, j = min(int(x), len(gaps) - 2), min(int(y), len(wears) - 2); p, q = x - i, y - j; t = (1 - p) * ((1 - q) * T[i, j] + q * T[i, j + 1]) + p * ((1 - q) * T[i + 1, j] + q * T[i + 1, j + 1]); e = ((t - want) ** 2 * [4, 1]).sum()
                if e < best[0]: best = (e, (1 - p) * gaps[i] + p * gaps[i + 1], (1 - q) * wears[j] + q * wears[j + 1], *np.exp(t))
        print(f"{m['scroll']}: gap {best[1]:.2f}, wear {best[2]:.2f}; marked {best[3]:.3f} (asked {f('marked_plain'):.3f}), blobs {best[4]:.2f} ({f('blob'):.2f} mm2)", flush=True)
        out.write("\t".join(map(str, [m["scroll"], round(h, 2), 1, round(best[1], 2), round(line, 2), round(col), round(cg), 34, round(sl, 1), 1.5, .34, .25, 35, .035, .02, .05, 0, 11, round(best[2], 2), ",".join(no) or "-"])) + "\n"); out.flush()
if __name__ == "__main__": main()
