"""paintsame.py DRAWNLIST SET ..     has the painter filled an open gap or emptied a sheet? (docs/painter.md, "The second painter")
paintsame.py selftest

DRAWNLIST: a file of drawn box folders; SET: a folder with list.txt, the painted boxes in the same order. LINE=.002 (mm^3), SIGMA=3 (voxels), NP=3.
The painted picture is smoothed again and set beside the drawing's, both as shares between air and papyrus. The largest body of places that are open air in the drawing (under .35) and at least .3 more in the painted picture is a gap filled;
papyrus (over .65) that has lost as much is a sheet emptied. A box fails if either is over LINE. Planted by hand over 1.2 mm in 4 boxes, a sheet added in an open gap gave .004 to .046 mm^3 and one taken out .03 to .20; the same boxes as painted,
and 66 others at two blurs, stayed under .0007. A net's turns do not show such patches: it counts on evenly past them. Writes SET/same.txt, a line a box: name, filled, emptied, ok or FAILED."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import boxes
import os, sys, tempfile, numpy as np
from multiprocessing import Pool
from scipy.ndimage import gaussian_filter, label
S, LINE, FULL = float(os.environ.get("SIGMA", 3)), float(os.environ.get("LINE", .002)), .81   # FULL: as in src/paint.c, drawn_greys
def line(d, k): return next((l.split()[1:] for l in boxes.lines(d) if l.startswith(k + " ")), None)
def pic(d): return np.fromfile(d + "/ct.u8", "u1").reshape([int(v) for v in line(d, "n")[:3]]).astype("f4")
def share(v, a, p): return gaussian_filter(np.clip((v - a) / (p - a), 0, 1.5), S)[2::4, 2::4, 2::4]
def one(j):
    r, ds = j; g = [float(v) for v in line(r, "grey")[:2]]; um = float(line(r, "um")[0]); a = share(pic(r), g[0], g[0] + FULL * (g[1] - g[0])); o = []
    for d in ds:
        v = pic(d); b = share(v, 0., 100.); lo, hi = [np.median(b[m]) if m.sum() > 200 else None for m in (a < .12, a > .9)]   # the painted look's own two levels, where the drawing is all air and all papyrus
        x, y = a, b
        if lo is not None and hi is not None and hi > lo: y = (b - lo) / (hi - lo) * (np.median(a[a > .9]) - np.median(a[a < .12])) + np.median(a[a < .12])
        else: k = np.polyfit(b.ravel(), a.ravel(), 1); y = np.polyval(k, b)
        q = [np.bincount(label(m)[0].ravel())[1:].max(initial=0) * (4 * um / 1000) ** 3 for m in ((x < .35) & (y - x > .3), (x > .65) & (y - x < -.3))]; o.append(q)
    return o
def say(R, sets):
    L = [open(q + "/list.txt").read().split() for q in sets]; bad = 0
    if any(len(l) != len(R) for l in L): sys.exit("the lists are not of one length")
    with Pool(int(os.environ.get("NP", 3))) as p: A = np.array(p.map(one, [(r, [l[i] for l in L]) for i, r in enumerate(R)], 1))
    for k, q in enumerate(sets):
        a = A[:, k]; f = (a > LINE).any(1); bad += f.sum(); open(q + "/same.txt", "w").write("".join(f"{os.path.basename(d)}\t{x:.5f}\t{y:.5f}\t{'FAILED' if z else 'ok'}\n" for d, (x, y), z in zip(L[k], a, f)))
        print(f"{os.path.basename(q)}: {f.sum()} of {len(a)} boxes failed (over {LINE} mm3); gap filled: middle {np.median(a[:, 0]):.4f}, worst {a[:, 0].max():.4f}; sheet emptied: middle {np.median(a[:, 1]):.4f}, worst {a[:, 1].max():.4f}", flush=True)
    return bad
def selftest():
    t = tempfile.mkdtemp(); n = (96, 128, 128); z, y, x = np.indices(n); u = (y + .1 * x) / 30; f = np.abs(u - np.rint(u)); sheet = np.clip((.17 - f) * 30 / 2 + .5, 0, 1); rng = np.random.default_rng(1); near = (z - 48) ** 2 + (y - 64) ** 2 + (x - 64) ** 2 < 45 ** 2; w = np.rint(u[48, 64, 64])
    def put(k, s, a, p): d = f"{t}/{k}/X_s1_0"; os.makedirs(d); np.clip(a + (p - a) * s + rng.normal(0, 9, n), 1, 255).astype("u1").tofile(d + "/ct.u8"); open(d + "/box.txt", "w").write(f"um 9.6\norg 0 0 0\nn {n[0]} {n[1]} {n[2]}\nscroll made\ngrey 45 145\n"); open(f"{t}/{k}/list.txt", "w").write(d + "\n")
    put("r", sheet, 45, 126); put("as", sheet, 60, 110); put("more", np.where(near & (np.abs(u - w - .5) < .15), 1, sheet), 60, 110); put("less", np.where(near & (np.abs(u - w) < .5), 0, sheet), 60, 110); R = open(t + "/r/list.txt").read().split()
    r = [say(R, [f"{t}/{k}"]) for k in ("as", "more", "less")]; print("paintsame selftest", "ok" if r == [0, 1, 1] else "FAILED"); sys.exit(r != [0, 1, 1])
if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["selftest"]: selftest()
    if len(a) < 2: sys.exit(__doc__)
    sys.exit(bool(say(open(a[0]).read().split(), a[1:])))
