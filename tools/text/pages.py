"""pages.py TEXTS HANDS SET N [--seed S] [--judge J]: N made pages in many hands as a set for src/ink2d.c, with every letter's place known: to teach a reader of letters, and to test it.
TEXTS: a folder of texts (tools/text/texts.py); HANDS: a folder of scribes' letters (tools/text/hands.py). SCRIPT, INK2D: the two programs. The pages of J of the hands (papyri by lot) are marked judge: no page to learn from is written by them.
Sizes, gaps, slants and pens are drawn wider than any scroll's own. SET/NAME.u8 the whole strokes, 37.448 um a pixel (1 none .. 255 ink), .ln bare lines, .let the letters (class y0 x0 y1 x1 sure), .win"""
import glob, os, subprocess, sys
from multiprocessing import Pool
import numpy as np
U = .037448; BETA = "ABGDEZHQIKLMNCOPRSTUFXYW"
def one(a):
    i, hand, text, use, seed, out = a; r = np.random.default_rng([seed, i]); nm = f"p{i:04d}"; d = f"{out}/{nm}.d"; q = lambda lo, hi: "%.4f" % r.uniform(lo, hi); h = r.uniform(1.5, 3.3)
    L = open(text, encoding="utf8").read().splitlines(); k = int(r.integers(0, max(1, len(L) - 30))); t = f"{out}/{nm}.txt"; open(t, "w", encoding="utf8").write("\n".join(L[k:k + 60]) + "\n"); verse = "odyssey" in text
    own = ["--letters", hand, "--shape", "0.01", "--wobble", ".008"] if hand else ["--shape", q(.02, .06), "--wobble", q(.01, .03)]
    subprocess.run([os.environ["SCRIPT"], "lay", t, d, "--seed", str(seed * 1000 + i), "--verse", str(int(verse)), "--height", "%.3f" % h, "--width", q(.8, 1.2), "--gap", "%.3f" % (h * r.uniform(.02, .16)), "--line", "%.3f" % (h * r.uniform(1.6, 3.)), "--col", "%.2f" % (h * r.uniform(22, 34)), "--cgap", q(6, 14), "--rows", str(int(r.integers(8, 16))),
                    "--slant", "%.2f" % r.normal(0, 4), "--lean", q(0, 3), "--pen", "%.3f" % r.uniform(.24, .55), "--contrast", q(0, .5), "--nib", q(0, 90), "--bob", q(.02, .12), "--tilt", "%.2f" % r.normal(0, .5), "--top", "5", "--foot", "5", "--margin", "5", *own], check=True, stdout=subprocess.DEVNULL)
    H, W = map(float, next(l for l in open(d + "/strip.txt") if l.startswith("mm ")).split()[1:3]); ny, nx = int(H / U) // 2 * 2, min(int(W / U), 5000) // 2 * 2; f = f"{out}/{nm}.u8"
    subprocess.run([os.environ["SCRIPT"], "draw", d, f, "--um", "37.448", "--org", "0,0", "--n", f"{ny},{nx}", "--threads", "1"], check=True, stdout=subprocess.DEVNULL); u = np.fromfile(f, "u1"); (1 + (u.astype("f4") * 254 / 255).round()).astype("u1").tofile(f)
    subprocess.run([os.environ["INK2D"], "thin", f, str(ny), str(nx), f"{out}/{nm}.ln", "--threads", "1"], check=True, stdout=subprocess.DEVNULL); B = []
    for l in open(d + "/letters.tsv", encoding="utf8"):
        v = l.split("\t")
        if v[0] == "n" or v[2] not in BETA: continue
        x0, y0, x1, y1 = (float(c) / U for c in v[7:11])
        if x1 < nx: B.append((BETA.index(v[2]), y0, x0, y1, x1))
    open(f"{out}/{nm}.let", "w", newline="\n").write("".join("%d %.1f %.1f %.1f %.1f 1\n" % b for b in B)); C = np.array([[(b[1] + b[3]) / 2, (b[2] + b[4]) / 2] for b in B]); w = [(y, x) for y in range(0, ny - 256, 48) for x in range(0, nx - 256, 48) if ((abs(C - [y + 128, x + 128]) < 110).all(1)).sum() >= 6]
    open(f"{out}/{nm}.win", "w", newline="\n").write("".join("%d %d 1\n" % c for c in w)); os.remove(t); [os.remove(f"{d}/{x}") for x in os.listdir(d)]; os.rmdir(d)
    return (nm, os.path.basename(hand)[:-4] if hand else "own", ny, nx, use) if w else None
def main():
    a = sys.argv; texts, hands, out, n = a[1], a[2], a[3], int(a[4]); g = lambda k, d: int(a[a.index(k) + 1]) if k in a else d; seed = g("--seed", 1); os.makedirs(out, exist_ok=True); r = np.random.default_rng(seed)
    H = sorted(glob.glob(hands + "/*.txt")); r.shuffle(H); J, L = H[:g("--judge", 0)], H[g("--judge", 0):]; T = sorted(glob.glob(texts + "/*.txt")); K = []
    for i in range(n):
        use = "judge" if J and i % 8 == 0 else "learn"; h = J[i // 8 % len(J)] if use == "judge" else None if i % 5 == 1 else L[int(r.integers(len(L)))]; K.append((i, h, T[int(r.integers(len(T)))], use, seed, out))
    with Pool(int(os.environ.get("JOBS", 4))) as q: R = [v for v in q.imap(one, K, chunksize=1) if v]
    open(out + "/pieces.tsv", "w", newline="\n").write("# name hand ny nx use\n" + "".join("\t".join(map(str, v)) + "\n" for v in R)); print(len(R), "pages,", len({v[1] for v in R}), "hands")
if __name__ == "__main__": main()
