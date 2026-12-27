"""faces.py: does a painter paint too soft? Painted copies of real boxes against their originals, spot by spot, without a critic (docs/critic.md).

faces.py REAL COPY [COPY ..] --levels STYLES.tsv [--every 2]      folders of boxes of the same names, SCAN_rN; levels as `paint styles` or `critic levels` writes them

In the middle 128^3 of each box, after a blur of .7 voxels, on the scale air 0, papyrus 1: how steep the sheets' faces are, how much face there is, and the dark places inside sheets (gaps of up to about 4 voxels closed, more than 2 voxels inside): their share, number, size and grey."""
import os, sys
import numpy as np
from scipy import ndimage as nd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cover as c
S6 = nd.generate_binary_structure(3, 1)
WHAT = ["steepness of faces, middle", "steepness of faces, steepest tenth", "face per papyrus", "dark share inside sheets", "dark places in 10,000 voxels", "their middle size, voxels", "grey in them"]
def one(d, l):
    u, *_ = c.load(d, 128); f = c.g(c.rel(u, l), .7); m = f > .5
    if not .1 < m.mean() < .98: return None
    e = m & ~nd.binary_erosion(m, S6); G = np.sqrt(sum(x ** 2 for x in np.gradient(f)))[e]; ins = nd.distance_transform_edt(nd.binary_closing(m, S6, iterations=2) | m) > 2; d = ins & ~m; L, n = nd.label(d); z = np.bincount(L.ravel())[1:]; z = z[z >= 4]
    if not ins.any(): return None
    return [np.median(G), np.percentile(G, 90), e.sum() / m.sum(), d.sum() / ins.sum(), 1e4 * len(z) / ins.sum(), np.median(z) if len(z) else 0., f[d].mean() if d.any() else np.nan]
def main():
    a = sys.argv[1:]; opt = {}
    while any(x.startswith("--") for x in a): i = next(i for i, x in enumerate(a) if x.startswith("--")); opt[a[i]] = a[i + 1]; del a[i:i + 2]
    if len(a) < 2 or "--levels" not in opt: sys.exit(__doc__)
    lv = c.levels(opt["--levels"]); near = {c.key(s): s for s in lv}; T = [{} for _ in a]; boxes = 0
    for b in sorted(x for x in os.listdir(a[0]) if all(os.path.exists(os.path.join(d, x, "ct.u8")) for d in a))[::int(opt.get("--every", 2))]:
        s = b[:b.rfind("_r")]
        if s not in lv and c.key(s) not in near: continue
        r = [one(os.path.join(d, b), lv[s if s in lv else near[c.key(s)]]) for d in a]
        if None in r: continue
        boxes += 1
        for t, x in zip(T, r): t.setdefault(c.key(s), []).append(x)
    K = sorted(T[0])
    if not K: sys.exit("no box that all folders have, with levels and papyrus in it")
    M = [np.array([np.nanmean(t[s], 0) for s in K]) for t in T]; print(len(K), "looks,", boxes, "boxes. Copy over original, median over looks (looks where the copy has less):", ", ".join(os.path.basename(d.rstrip("/\\")) for d in a[1:]))
    with np.errstate(all="ignore"):
        for j, h in enumerate(WHAT): print("%-36s original %7.3f |" % (h, np.nanmedian(M[0][:, j])), "  ".join("%.2f (%d)" % (np.nanmedian(m[:, j] / M[0][:, j]), (m[:, j] < M[0][:, j]).sum()) for m in M[1:]))
if __name__ == "__main__": main()
