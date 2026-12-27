"""ground.py: is the ground of drawn or painted boxes like real papyrus? No critic, no card (docs/critic.md).

ground.py REAL SET [SET ..] --levels STYLES.tsv [--looks 1]      folders of boxes: SCAN_rN real, SCAN_sROLL_N ours; levels as `paint styles` or `critic levels` writes them; only looks that all folders have are compared; --looks 1: each look too

On the scale air 0, papyrus 1, in the middle of each box:
  dark   share of dark places inside sheets: under half way to papyrus after a blur of .7 voxels, more than 3 voxels inside what is papyrus once gaps of up to about 4 voxels are closed (so narrow gaps between pressed sheets count)
  grey   the middle grey of papyrus
  power  of the detail in solid ground against real, by wave; the square root of it is strength"""
import os, re, sys
import numpy as np
from scipy import ndimage as nd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cover as c
S6 = nd.generate_binary_structure(3, 1)
def one(d, l):
    u, *_ = c.load(d, 128); a = c.rel(u, l); m = (c.g(a, 1.5) > .5) & (u > 0)
    if m.mean() < .1: return None
    deep = nd.distance_transform_edt(nd.binary_closing(m, S6, iterations=2) | m) > 3
    return None if deep.sum() < 2000 else (float((c.g(a, .7)[deep] < .5).mean()), float(np.median(a[m])), c.stats((d, l, 192))[1])
def main():
    a = sys.argv[1:]; opt = {}
    while any(x.startswith("--") for x in a): i = next(i for i, x in enumerate(a) if x.startswith("--")); opt[a[i]] = a[i + 1]; del a[i:i + 2]
    if len(a) < 2 or "--levels" not in opt: sys.exit(__doc__)
    lv = c.levels(opt["--levels"]); near = {c.key(s): s for s in lv}; R = {}
    for i, D in enumerate(a):
        for b in sorted(os.listdir(D)):
            s = re.sub(r"_(r\d+|s\d+_\d+)$", "", b); p = os.path.join(D, b)
            if s == b or not all(os.path.exists(os.path.join(p, f)) for f in ("box.txt", "ct.u8")) or (s not in lv and c.key(s) not in near): continue
            r = one(p, lv[s if s in lv else near[c.key(s)]])
            if r: R.setdefault(c.key(s), {}).setdefault(i, []).append(r)
    n = len(a); K = [k for k in sorted(R) if len(R[k]) == n]
    if not K: sys.exit("no look that all folders have, with levels and enough ground")
    A, G = (np.array([[np.mean([q[j] for q in R[k][i]]) for i in range(n)] for k in K]) for j in (0, 1)); f = lambda v, p: " ".join(p % x for x in v)
    print(len(K), "looks; left out:", *([k for k in sorted(R) if k not in K] or ["none"])); print("columns: real,", ", ".join(os.path.basename(d.rstrip("/\\")) for d in a[1:]))
    if opt.get("--looks") == "1":
        for k, x, y in zip(K, A, G): print("  %-18s dark %s  grey %s" % (k, f(x, "%.3f"), f(y, "%.2f")))
    print("dark, median  ", f(np.median(A, 0), "%.3f"), " looks with less than real:", *(A[:, 1:] < A[:, :1]).sum(0)); print("grey, median  ", f(np.median(G, 0), "%.2f"), " mean distance from real:", f(np.abs(G[:, 1:] - G[:, :1]).mean(0), "%.2f"))
    w = 1 / c.EDGE; print("power against real, waves of", " ".join("%5s" % ("%.3g" % v) for v in w[:-1]), " voxels down to the next")
    for i in range(1, n):
        r = [np.mean([p for q in R[k][i] for p in q[2]], 0) / np.mean([p for q in R[k][0] for p in q[2]], 0) for k in K if any(q[2] for q in R[k][0]) and any(q[2] for q in R[k][i])]
        print("  %-24s   " % os.path.basename(a[i].rstrip("/\\"))[:24], f(np.median(r, 0)[1:len(w)], "%5.2f") if r else "no solid ground", "(%d looks)" % len(r))
if __name__ == "__main__": main()
