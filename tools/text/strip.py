"""strip.py TEXT OUT --style NAME[:W],.. [--seed N] [--verse 1] [--set DIR --net FILE | --plain 1] [--hands TSV] [--letters DIR] [--wear 0..1 --grain 0..1] [--steps 16] [--cols A,B] [--HEIGHT, --gap, .. as src/script.c]
A text as an ink strip, for the next stage (docs/interfaces.md): OUT.ink (u8 [H][W], 18.724 um a pixel, 1 + 254 p, worn, in the look of the style's ink maps), OUT.pen (the same strokes whole, as the scribe left them), OUT.letters (which letter
stands where), OUT.txt. SCRIPT, INK2D: the two programs.
--style: hands of the table of measures (--hands), which are also hands of the set (--set) that the net takes its look from; several with weights: a blend. --look NAME: the net's look from another hand than the measures. --letters: a folder with
letter files of scribes: the one the table names in its column `letters`, or HAND.txt; without, ours. A blend writes with the letters of all its hands. --plain 1: no net, the worn strokes alone.
--wear: (else the table's column `wear`) how much of the strokes is gone, 0 none .. 1 nearly all; gaps and weak places lie in patches, longer along the lines than across, as fibres do. --grain (else the table's): 0 whole words and areas go, 1 crumbs of half a
millimetre, so that every letter keeps something. Wear is drawn apart from the writing: the same seed and another wear gives the same letters.
--loose S: (else the table's, else 0) the net holds to our strokes only while the noise is over S times the picture, and then goes on as the scroll's own strokes run: more of the scribe, less of our letters, and .pen is then only near what .ink shows."""
import os, subprocess, sys
import numpy as np
from scipy import ndimage as nd
U = .037448
def field(shape, sy, sx, seed):
    """smooth chance, mean 0, spread 1; sy, sx: its grain in cells"""
    f = np.random.default_rng(seed).standard_normal(shape, "f4"); f = nd.gaussian_filter(f, (sy, sx), mode="wrap", truncate=3); return f / f.std()
def worn(ln, wear, seed, lev, grain=.5):
    """lines and how strong the ink stands (x 254) for a map of bare lines: cells of 8 pixels, .3 mm"""
    h, w = ln.shape; c = ((h + 7) // 8, (w + 7) // 8); b = 2 * (1 - grain); f = 1.5 * grain * field(c, 1.6, 2.6, seed + 1) + .55 * b * field(c, 9, 16, seed + 2) + .35 * b * field(c, 40, 70, seed + 3); f /= f.std()
    t = np.quantile(f, wear) if wear > 0 else f.min() - 9; d = f - t; z = lambda a: nd.zoom(a, 8, order=1)[:h, :w]; keep = np.clip(z(d) * 6 + .5, 0, 1); s = np.clip(lev - .25 * np.exp(-np.maximum(d, 0) * 1.6) + .05 * field(c, 2, 2, seed + 4), .3, .92)
    return np.where(ln > 0, (ln * keep).astype("u1"), 0), (255 * z(s)).astype("u1"), keep
def scribe(style, table, folder, tmp):
    """the letters and the wear of a style, or of a blend: the forms of all its hands side by side, as many of each as its weight asks for"""
    T = [l.rstrip("\n").split("\t") for l in open(table, encoding="utf8") if l[0] not in "#\n"]; T = {r[0]: dict(zip(T[0], r)) for r in T[1:]}; W = [(s.split(":") + ["1"])[:2] for s in style.split(",")]; W = [(n, float(w) / sum(float(x[1]) for x in W)) for n, w in W]; wear, grain, loose = [sum(w * float(T.get(n, {}).get(k, d) or d) for n, w in W) for k, d in (("wear", 0), ("grain", .5), ("loose", 0))]; F = {}
    for n, w in W if folder else []:
        for nm in (T.get(n, {}).get("letters", "-"), n):
            if os.path.exists(f"{folder}/{nm}.txt"): F[n] = (w, [l.split(" ", 2) for l in open(f"{folder}/{nm}.txt", encoding="utf8") if l[0] not in "#\n"]); break
    if not F: return None, wear, grain, loose
    with open(tmp, "w", encoding="utf8", newline="\n") as f:
        for c in sorted({l[0] for _, v in F.values() for l in v}):
            k = 0
            for w, v in F.values():
                v = [l for l in v if l[0] == c]
                for l in v[:max(1, round(24 * w / sum(x[0] for x in F.values())))]: k += 1; f.write(f"{c} {k} {l[2]}")
    return tmp, wear, grain, loose
def main():
    a = sys.argv; text, out = a[1], a[2]; own = {"--set", "--net", "--plain", "--hands", "--letters", "--wear", "--grain", "--steps", "--cols", "--look", "--level", "--ground", "--um", "--threads", "--guide", "--loose"}; g = lambda k, d=None: a[a.index(k) + 1] if k in a else d; rest = []
    for i in range(3, len(a) - 1, 2):
        if a[i] not in own: rest += a[i:i + 2]
    S, N = os.environ["SCRIPT"], os.environ.get("INK2D"); style = g("--style", "plain"); seed = int(g("--seed", "1")); d = out + ".lay"; th = g("--threads", "4"); L, wear, grain, loose = scribe(style, g("--hands", "data/text/hands.tsv"), g("--letters"), out + ".scribe"); wear = float(g("--wear", wear)); grain = float(g("--grain", grain)); loose = float(g("--loose", loose))
    subprocess.run([S, "lay", text, d, *rest, *(["--hands", g("--hands")] if "--hands" in a else []), *(["--letters", L] if L else [])], check=True)
    if L: os.remove(L)
    mm = [float(v) for v in next(l for l in open(d + "/strip.txt", encoding="utf8") if l.startswith("mm ")).split()[1:]]; x0 = 0
    if "--cols" in a:   # only these columns of it, A to B
        A, B = map(int, g("--cols").split(",")); R = [l.split("\t") for l in open(d + "/letters.tsv", encoding="utf8")][1:]; X = {c: (min(float(r[7]) for r in R if int(r[4]) == c), max(float(r[9]) for r in R if int(r[4]) == c)) for c in {int(r[4]) for r in R}}; x0 = max(0, X[A][0] - 8); mm[1] = min(mm[1], X[min(B, max(X))][1] + 8) - x0
    h, w = [int(v / U) // 2 * 2 for v in mm]; ox = int(x0 / U) // 2 * 2
    pen = out + ".pen"; subprocess.run([S, "draw", d, pen, "--um", "18.724", "--org", f"0,{2 * ox}", "--n", f"{2 * h},{2 * w}", "--threads", th], check=True, stdout=subprocess.DEVNULL); p = np.memmap(pen, "u1", "r+", shape=(2 * h, 2 * w))
    for i in range(0, 2 * h, 512): p[i:i + 512] = 1 + np.round(p[i:i + 512] * (254 / 255.))
    p.flush(); ln = out + ".ln"; subprocess.run([S, "draw", d, ln, "--um", "37.448", "--what", "lines", "--org", f"0,{ox}", "--n", f"{h},{w}", "--threads", th], check=True, stdout=subprocess.DEVNULL); q = np.fromfile(ln, "u1").reshape(h, w); q, s, keep = worn(q, wear, seed * 10, float(g("--level", ".86")), grain); ink = np.memmap(out + ".ink", "u1", "w+", shape=(2 * h, 2 * w))
    if "--plain" in a:
        for i in range(0, h, 256): k = np.kron(keep[i:i + 256], np.ones((2, 2), "f4")); e = np.kron(s[i:i + 256], np.ones((2, 2), "f4")) / 255; ink[2 * i:2 * i + 512] = 1 + np.round(254 * (.24 + (e - .24) * k * (p[2 * i:2 * i + 512] - 1.) / 254))
    else:   # the net draws 30 cm at a time; neighbours share 1024 pixels and are cut in the middle, where both are the same
        q.tofile(ln); s.tofile(out + ".str"); M = np.memmap(ln, "u1", "r", shape=(h, w)); T = np.memmap(out + ".str", "u1", "r", shape=(h, w)); V = 1024; W = 8192; A = list(range(0, max(1, w - V), W - V)); look = g("--look", style)
        for n, i in enumerate(A):
            e = min(w, i + W) if i != A[-1] else w; t = [out + x for x in (".a", ".b", ".c")]; np.ascontiguousarray(M[:, i:e]).tofile(t[0]); np.ascontiguousarray(T[:, i:e]).tofile(t[1])
            subprocess.run([N, "draw", t[0], str(h), str(e - i), t[2], "--net", g("--net"), "--set", g("--set"), "--style", look, "--strength", t[1], "--seed", str(seed), "--steps", g("--steps", "16"), "--org", f"0,{ox + i}", "--threads", th, *(["--ground", g("--ground")] if "--ground" in a else []), *(["--guide", g("--guide")] if "--guide" in a else []), "--loose", str(loose)], check=True)
            m = np.fromfile(t[2], "u1").reshape(h, e - i); l = 0 if n == 0 else V // 2; r = e - i if i == A[-1] else e - i - V // 2; Z = nd.zoom((m.astype("f4") - 1) / 254, 2, order=3, mode="nearest", grid_mode=True)[:, 2 * l:2 * r]; ink[:, 2 * (i + l):2 * (i + r)] = 1 + np.round(254 * np.clip(Z, 0, 1)); [os.remove(x) for x in t]
        del T; os.remove(out + ".str")
    ink.flush(); del ink; os.remove(ln)
    with open(out + ".letters", "w", encoding="utf8", newline="\n") as f:
        f.write("# which letter stands where; x and y in pixels of the strip, 18.724 um\n")
        for n, l in enumerate(open(d + "/letters.tsv", encoding="utf8")):
            v = l.rstrip("\n").split("\t")
            if n and not (float(v[7]) >= x0 and float(v[9]) <= x0 + mm[1]): continue
            f.write("\t".join(v[:7] + (["%.1f" % ((float(c) - (x0 if k in (0, 2) else 0)) / U * 2) for k, c in enumerate(v[7:11])] if n else v[7:11]) + v[11:]) + "\n")
    open(out + ".txt", "w", encoding="utf8", newline="\n").write(f"made-up writing: no real scroll says this\num 18.724\nn {2 * h} {2 * w}\nhand {style}\nlike {g('--look', style)}\ntext {os.path.basename(text)}\nseed {seed}\nwear {wear}\ngrain {grain}\nloose {loose}\nnet {os.path.basename(g('--net', '-'))}\n"); [os.remove(f"{d}/{x}") for x in os.listdir(d)]; os.rmdir(d); print(out, 2 * h, 2 * w)
if __name__ == "__main__": main()
