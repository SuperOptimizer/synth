"""like.py teach HANDS TEXTS OUT.npz [--n 6] | test HANDS TEXTS FILE.npz | find FILE.npz MAPS SCROLLS.tsv [--free DIR] [--only A,B]
Which traced hand (HANDS/NAME.txt, tools/text/hands.py) writes most like the one on an ink map? Nothing is read: strokes are compared, line by line, all lines brought to the same letter height.
What is compared: how stroke edges lean at four heights of the line, how the marked share runs from head to foot, and how alike the writing is to itself moved a little along and up. teach: pages in every hand, with other words, spacing, slant, wear and pen each time, give what belongs
to a hand and what does not (a shared-scatter classifier). test: pages never seen. find: the plainest windows of several scrolls, each
in two halves of the strip. Ink maps differ from our pages in ways that have nothing to do with a hand, and far more than hands differ: what is common to all the scrolls is taken away first. Control: half a scroll has to find its own other half among all the scrolls.
SCRIPT: the program."""
import glob, os, subprocess, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image
from scipy import ndimage as nd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import measure as ME, prep, strip as ST
Image.MAX_IMAGE_PIXELS = None; U = .037448; HT, WD = ME.HT, ME.WD
def crops(p, k, every=160):
    """the lines of a map, from the windows that show lines: [(how plainly, crop of 32 rows, the hump's height 16 of them)]"""
    o = []
    for y in range(0, p.shape[0] - HT + 1, every):
        for x in range(0, p.shape[1] - WD + 1, WD):
            w = np.s_[y:y + HT, x:x + WD]
            if k[w].mean() < .6 or (p[w] > .6).mean() < .012: continue
            r = ME.window(p[w], k[w])
            if not r or not 1.2 < r[2] * U < 4: continue
            s, L, h = r[:3]; q = (np.clip((p[w] - .4) / .3, 0, 1) * k[w]).sum(1); c = np.angle((q * np.exp(2j * np.pi * np.arange(HT) / L)).sum()) / 2 / np.pi * L % L; z = 16 / h
            while c < HT - h:
                if c >= h:
                    a = p[y:y + HT, x:x + WD]; n = int(WD * z); g = np.meshgrid(c + (np.arange(32) - 15.5) / z, (np.arange(n) + .5) / z - .5, indexing="ij"); b = nd.map_coordinates(a, g, order=1, mode="nearest"); b = np.clip((b - .35) / .3, 0, 1)
                    if b.mean() > .06: o.append((s, b))
                c += L
    return o
def feats(C):
    F = []
    for b in C:
        gy, gx = np.gradient(nd.gaussian_filter(b, .8)); e = np.hypot(gx, gy); t = (np.degrees(np.arctan2(gy, gx)) % 180 // 15).astype(int) % 12; f = [np.bincount(t[z:z + 8].ravel(), e[z:z + 8].ravel(), 12) for z in range(0, 32, 8)]; f = np.concatenate(f); f = f / (f.sum() + 1e-6); v = b.mean(1); v = v / (v.sum() + 1e-6); d = b - b.mean(); n = (d * d).sum() + 1e-6
        A = [(d[max(0, dy):32 + min(0, dy), dx:] * d[max(0, -dy):32 - max(0, dy), :d.shape[1] - dx]).sum() / n for dx in range(0, 25, 3) for dy in range(-6, 7, 3) if (dx, dy) != (0, 0)]; F.append(np.concatenate([f * 8, v[::2] * 8, A]))
    return np.mean(F, 0)
def made(a):
    hand, text, seed, work = a; r = np.random.default_rng(seed); d = f"{work}/{os.path.basename(hand)[:-4]}-{seed}"; h = r.uniform(1.3, 2.2); S = os.environ["SCRIPT"]
    subprocess.run([S, "lay", text, d, "--letters", hand, "--height", f"{h:.2f}", "--line", f"{h * r.uniform(2.3, 3.2):.2f}", "--gap", f"{r.uniform(.2, .7):.2f}", "--slant", f"{r.uniform(-3, 5):.1f}", "--pen", f"{r.uniform(.55, .75):.2f}", "--rows", "16", "--col", "60", "--seed", str(seed)], check=True, stdout=subprocess.DEVNULL)
    mm = [float(v) for v in next(l for l in open(d + "/strip.txt", encoding="utf8") if l.startswith("mm ")).split()[1:]]; H, W = int(mm[0] / U) // 2 * 2, int(150 / U) // 2 * 2; subprocess.run([S, "draw", d, d + ".u", "--um", "37.448", "--org", "0,%d" % (int(r.integers(0, 4)) * 1800), "--n", f"{H},{W}", "--threads", "1"], check=True, stdout=subprocess.DEVNULL); u = np.fromfile(d + ".u", "u1").reshape(H, W)
    q, _, keep = ST.worn(u, r.uniform(0, .5), seed, .9); p = .22 + .68 * nd.gaussian_filter(u / 255. * keep, 1.5).astype("f4") + .03 * ST.field(u.shape, 4, 4, seed + 9); [os.remove(f"{d}/{x}") for x in os.listdir(d)]; os.rmdir(d); os.remove(d + ".u"); C = crops(p, np.ones(p.shape, bool)); C.sort(key=lambda c: -c[0])
    return os.path.basename(hand)[:-4], feats([c[1] for c in C[:200]]) if len(C) >= 10 else None
def pages(hands, texts, n, first, work):
    H = sorted(glob.glob(hands + "/POxy*.txt")); T = sorted(glob.glob(texts + "/*.txt")); T = [t for t in T if not t.endswith(".beta.txt")]; J = [(h, T[(i * 7 + k * 5 + first) % len(T)], first + i * 100 + k, work) for i, h in enumerate(H) for k in range(n)]; os.makedirs(work, exist_ok=True)
    with Pool(int(os.environ.get("JOBS", 4))) as q: return [r for r in q.imap(made, J, chunksize=4) if r[1] is not None]
def main():
    a = sys.argv; g = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    if a[1] in ("teach", "test"):
        f = a[4]; R = pages(a[2], a[3], int(g("--n", "6" if a[1] == "teach" else "2")), 1 if a[1] == "teach" else 500001, f + ".tmp"); os.rmdir(f + ".tmp"); N = np.array([r[0] for r in R]); X = np.array([r[1] for r in R])
        if a[1] == "teach":
            names = np.unique(N); M = np.array([X[N == n].mean(0) for n in names]); D = np.concatenate([X[N == n] - X[N == n].mean(0) for n in names]); S = D.T @ D / (len(D) - len(names)); S += .1 * np.diag(np.diag(S)) + 1e-6 * np.eye(len(S)); w, v = np.linalg.eigh(S); np.savez(f, names=names, W=v / np.sqrt(w), M=M); print(len(names), "hands,", len(X), "pages,", X.shape[1], "numbers a page"); return
        Z = np.load(f); d = np.linalg.norm((X[:, None] - Z["M"][None]) @ Z["W"], axis=2); o = np.argsort(d, 1); rk = np.array([int(np.flatnonzero(Z["names"][o[i]] == N[i])[0]) if N[i] in Z["names"] else 999 for i in range(len(N))]); print(f"{len(N)} pages never seen, {len(Z['names'])} hands: the right one first {np.mean(rk == 0):.2f}, among five {np.mean(rk < 5):.2f} (chance {1 / len(Z['names']):.3f}, {5 / len(Z['names']):.3f}); distance of the right hand {np.median(d[np.arange(len(N)), o[np.arange(len(N)), np.minimum(rk, d.shape[1] - 1)]]):.1f}"); return
    Z = np.load(a[2]); free = g("--free"); only = g("--only"); NM, X = [], []
    for l in open(a[4], encoding="utf8"):
        v = l.split()
        if l[0] == "#" or v[1] not in ("learn", "open", "sample") or (only and v[0] not in only.split(",")): continue
        if v[1] == "learn" and not (free and os.path.exists(f"{free}/{v[0]}.npy")): print(v[0], "left out: no list of its closed ground (--free)"); continue
        Q = [[], []]; F = sorted(glob.glob(f"{a[3]}/{v[0]}-*.png"))
        for i, f in enumerate(F):
            m = np.asarray(Image.open(f)); m = prep.open_ground(m, f, free, v[0]) if v[1] == "learn" else m; m = m[::-1, ::-1] if int(v[2]) else m; Q[i * 2 // len(F)] += crops(np.where(m > 0, (m.astype("f4") - 1) / 254, .22), m > 0)
        if min(map(len, Q)) < 20: print(v[0], "too few plain lines", *map(len, Q)); continue
        for q in Q: q.sort(key=lambda c: -c[0])
        NM.append(v[0]); X.append([feats([c[1] for c in q[:max(20, min(400, len(q) // 4))]]) for q in Q]); print(v[0], "lines taken", *[max(20, min(400, len(q) // 4)) for q in Q], flush=True)
    if len(NM) < 4: sys.exit("fewer than 4 scrolls: what is common to all maps cannot be told from a hand")
    X = np.array(X) @ Z["W"]; M = Z["M"] @ Z["W"]; X = X - X.mean((0, 1)); M = M - M.mean(0); D = lambda a, b: np.linalg.norm(a[:, None] - b[None], axis=2); own = D(X[:, 0], X[:, 1]); rk = [int((own[i] < own[i, i]).sum()) + 1 for i in range(len(NM))]
    print(f"control: half a scroll finds its own other half first among {len(NM)} in {np.mean(np.array(rk) == 1):.2f} (chance {1 / len(NM):.2f}); ranks", *rk); d = D(X.mean(1), M); h = [D(X[:, q], M) for q in (0, 1)]
    for i, n in enumerate(NM):
        o = np.argsort(d[i]); r = [int((h[1 - q][i] < h[1 - q][i, h[q][i].argmin()]).sum()) + 1 for q in (0, 1)]; print(f"{n}: own half {rk[i]}; nearest {', '.join('%s %.1f' % (Z['names'][j], d[i, j]) for j in o[:4])}, the middle hand {np.median(d[i]):.1f}; first of one half is number {r[0]} and {r[1]} of the other", flush=True)
    if "--save" in a: np.savez(g("--save"), names=NM, X=X)
if __name__ == "__main__": main()
