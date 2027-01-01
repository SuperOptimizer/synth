"""twice.py prep OUT NAME=LIST .. | twice.py say OUT | twice.py selftest      does a net say the same twice? Real and drawn boxes asked alike, no label needed

LIST: a file of box folders (box.txt, ct.u8; sides of 240 voxels and more). prep cuts the middle 240^3 of each box into two cubes of 192^3, the second 48 voxels further on along every axis: OUT/NAME/stack0.u8, stack1.u8, cubes one after another along z.
Then the net reads them, the same way both:   wsm tiles NET OUT/NAME/stack0.u8 $((192 * N)) 192 192 OUT/NAME/t0 --side 192 --overlap 0 --minfg 0      (and stack1.u8 to t1; `cube tiles` the same)
say: in the 144^3 both have read, the second's sign and zero are brought onto the first's (the middle of the difference), and then, by kind of ground (papyrus over 8 voxels: solid over .95, rich .80 to .95, loose):
  places   the share of papyrus over half a turn apart;
  steps    pairs of places 60 to 100 voxels apart: the share whose step in turns differs by over half a turn. This is the figure to go by, the first hangs on one zero for the whole cube.
Boxes with labels (ph.f32) get a third: how often the first reading's step is wrong, and how often the second disagrees where it is wrong and where it is right: what a disagreement is worth.
Errors: scrolls (the name up to its first _) drawn anew. Greys: a box's own `grey` line (drawn), else LEVELS, a file of STYLE AIR PAPYRUS (a style is the box's name without _rN or _sROLL_N).
WSM v3, 27 December 2026, steps: real scans at chance places 35 +- 5, 22 +- 3, 20 +- 3 % (solid, rich, loose; 92 boxes, 30 scrolls). A drawn set ought to come out there (docs/runs-december.md)."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import boxes
import glob, os, re, sys
import numpy as np
S, OFF, FULL = 192, 48, .81   # FULL: papyrus lies this far from a drawing's air to its sheets' grey (src/paint.c, drawn_greys)
def head(d):
    T = "".join(boxes.lines(d )).split("\n"); f = lambda k: next((l.split()[1:] for l in T if l.startswith(k + " ")), None); return [int(x) for x in f("n")[:3]], f("grey")
def cut(d, f, t, n, o, m): return np.array(np.memmap(d + "/" + f, t, "r", shape=tuple(n))[tuple(slice(x, x + m) for x in o)])
def org(n): return [(k - S - OFF) // 4 * 2 for k in n]
def greys(d, g, L):
    nm = os.path.basename(os.path.normpath(d))
    if re.search(r"_s\d+_\d+$", nm) and g and not os.path.exists(d + "/painted") and "\npainted " not in "".join(boxes.lines(d )): return float(g[0]), float(g[0]) + FULL * (float(g[1]) - float(g[0]))
    return L.get(re.sub(r"_(r\d+|s\d+_\d+)$", "", nm))
def turns(p): b = np.fromfile(p, "u1"); m = S // 2; assert b.size == 4 * m ** 3, p; return b[:2 * m ** 3].view("<i2").reshape(m, m, m) / np.float32(2048)
def onto(x, y, k):   # y's sign, and x less y with its middle at nothing, over the places k
    R = []
    for g in (1, -1): e = x - g * y; e = e - np.median(e[k]); R.append((float(np.abs(e)[k].mean()), g, e))
    return min(R, key=lambda r: r[0])[1:]
def compare(A, B, full, pap, ph=None, seed=0):   # A, B: the two readings where both have read; a row a kind of ground: cells, apart; steps, apart, wrong, both
    g, e = onto(A, B, pap); w = onto(A, ph, pap) if ph is not None else None; rng = np.random.default_rng(seed); out = []
    for m in (full > .95, (full > .8) & (full <= .95), full <= .8):
        m = m & pap; P = np.argwhere(m); x = [int(m.sum()), int((np.abs(e)[m] > .5).sum()), 0, 0, 0, 0]
        if len(P) > 2000:
            a, b = P[rng.integers(0, len(P), 6000)], P[rng.integers(0, len(P), 6000)]; z = 2 * np.sqrt(((a - b) ** 2).sum(1)); k = (z > 60) & (z < 100); a, b = tuple(a[k].T), tuple(b[k].T); f = lambda t: t[a] - t[b]
            no = np.abs(f(A) - g * f(B)) > .5; bad = np.abs(f(A) - w[0] * f(ph)) > .5 if w else np.zeros(len(no), bool); x[2:] = [int(k.sum()), int(no.sum()), int(bad.sum()), int((no & bad).sum())]
        out.append(x)
    return out
def one(a):
    from scipy.ndimage import gaussian_filter as G
    D, i, d, L = a; n, g = head(d); l = greys(d, g, L); lo, m = OFF // 2, (S - OFF) // 2
    if not l: return None
    o = org(n); A = turns(f"{D}/t0/t{i:07d}.bin")[lo:, lo:, lo:]; B = turns(f"{D}/t1/t{i:07d}.bin")[:m, :m, :m]; v = cut(d, "ct.u8", "u1", n, [x + OFF for x in o], 2 * m).astype("f4"); q = np.clip((v - l[0]) / (l[1] - l[0]) * 2 - .5, 0, 1)
    full = G(q, 8.)[::2, ::2, ::2]; pap = q.reshape(m, 2, m, 2, m, 2).mean((1, 3, 5)) > .5
    if pap.sum() < 5000: return None
    ph = cut(d, "ph.f32", "<f4", [k // 2 for k in n], [x // 2 + lo for x in o], m) if os.path.exists(d + "/ph.f32") else None; return os.path.basename(os.path.normpath(d)), ph is not None, compare(A, B, full, pap, ph, i)
def selftest():
    z, y, x = np.mgrid[:72, :72, :72].astype("f4"); ph = z / 8 + y / 40; full = np.where(x < 24, 1, np.where(x < 48, .9, .5)); pap = np.ones_like(full, bool); B = -(ph + 3.2); r = compare(ph, B, full, pap, ph)
    assert all(k[1] == 0 and k[3] == 0 and k[4] == 0 for k in r), r   # the other sign and zero are no difference
    A = ph + (x < 24) * (z > 36); r = compare(A, B, full, pap, ph); s = [k[3] / k[2] for k in r]; assert .3 < s[0] < .7 and s[1] == s[2] == 0 and r[0][4] == r[0][3] == r[0][5], r   # a turn too many in half of the solid ground
    print("selftest passed:", [round(k, 2) for k in s])
if __name__ == "__main__":
    A = sys.argv[1:]
    if A[:1] == ["selftest"]: selftest()
    elif A[:1] == ["prep"] and len(A) > 2:
        for a in A[2:]:
            nm, l = a.split("=", 1); L = open(l).read().split(); D = f"{A[1]}/{nm}"; os.makedirs(D, exist_ok=True); L = [d for d in L if min(head(d)[0]) >= S + OFF]; open(D + "/list", "w").write("".join(d + "\n" for d in L))
            with open(D + "/stack0.u8", "wb") as f, open(D + "/stack1.u8", "wb") as h:
                for d in L: n, _ = head(d); v = cut(d, "ct.u8", "u1", n, org(n), S + OFF); v[:S, :S, :S].tofile(f); v[OFF:, OFF:, OFF:].tofile(h)
            print(nm, len(L), "boxes", flush=True)
    elif A[:1] == ["say"] and len(A) == 2:
        from multiprocessing import Pool
        LV = {l.split()[0]: (float(l.split()[1]), float(l.split()[2])) for l in open(os.environ["LEVELS"]) if len(l.split()) > 2 and l[0] != "#"} if os.environ.get("LEVELS") else {}; rng = np.random.default_rng(1)
        for D in sorted(glob.glob(A[1] + "/*/list")):
            D = os.path.dirname(D); L = open(D + "/list").read().split()
            with Pool(int(os.environ.get("NP", 3))) as p: R = [r for r in p.imap(one, [(D, i, d, LV) for i, d in enumerate(L)]) if r]
            if not R: print(os.path.basename(D), "no box with known greys and papyrus"); continue
            X = np.array([r[2] for r in R], float); sc = np.array([r[0].split("_")[0] for r in R]); u = np.unique(sc); C = np.stack([X[sc == k].sum(0) for k in u]); b = C[rng.integers(0, len(u), (1000, len(u)))].sum(1); T = X.sum(0)
            pc = lambda k, i, j: "%4.1f +- %.1f" % (100 * T[k, i] / max(T[k, j], 1), 100 * (b[:, k, i] / np.maximum(b[:, k, j], 1)).std())
            for k, g in enumerate(("solid", "rich", "loose")):
                print("%-18s %-5s %3d boxes %2d scrolls %5.1f M cells | the two readings differ: places %s %%, steps %s %%" % (os.path.basename(D), g, len(R), len(u), T[k, 0] / 1e6, pc(k, 1, 0), pc(k, 3, 2)) + (" | the first is wrong: steps %s %%; the second differs from it in %.0f %% of these and in %.0f %% of the right ones" % (pc(k, 4, 2), 100 * T[k, 5] / max(T[k, 4], 1), 100 * (T[k, 3] - T[k, 5]) / max(T[k, 2] - T[k, 4], 1)) if all(r[1] for r in R) else ""), flush=True)
    else: sys.exit(__doc__)
