"""bigscore.py NAME=FILE.tsv..       the tables of `bignet window` side by side: share of pairs over half a turn off, by place and window side, and how much each differs from the first
Files made with the same LIST, --outer, --n, --rad and --seed hold the same places. A place is resampled whole, 1000 times (+- one error); differences are paired by place. --per K: places v and v + K, ... lie in one box and are drawn together"""
import sys, numpy as np
A = sys.argv[1:]; per = 0
if "--per" in A: i = A.index("--per"); per = int(A[i + 1]); del A[i:i + 2]
if not A: sys.exit(__doc__)
D = {}; order = []; places = []
for a in A:
    n, _, f = a.rpartition("="); h, *R = [l.rstrip("\n").split("\t") for l in open(f)]
    for r in R:
        v = dict(zip(h, r)); who = "distance" if v["who"] == "distance" else f"{n} {v['who'].split(':')[0]} {v['side']}"
        if who not in order: order.append(who)
        if v["place"] not in places: places.append(v["place"])
        D.setdefault((v["place"], who), {})[int(v["window"])] = {k: float(x) for k, x in v.items() if k not in ("window", "place", "side", "who")}
order.sort(key=lambda w: w == "distance"); rng = np.random.default_rng(0)
Q = (("off, 12 voxels", "off12", "n12"), ("off, 32", "off32", "n32"), ("off, 64", "off64", "n64"), ("next sheet wrong", None, "next_n"))
for p in places:
    W = [w for w in order if (p, w) in D]; V = sorted(set.intersection(*[set(D[p, w]) for w in W])); G = np.array([v % per if per else v for v in V]); U = np.unique(G)
    if not V: continue
    B = rng.integers(0, len(U), (1000, len(U))); M = np.stack([(B == i).sum(1) for i in range(len(U))], 1)[:, np.searchsorted(U, G)]; print(f"\n{p}: {len(V)} places in {len(U)} groups; share wrong, +- its error; behind it the difference to {W[0]}")
    print(" " * 24 + "".join(f"{q[0]:>32s}" for q in Q))
    for w in W:
        out = f"{w:24s}"
        for _, k, n in Q:
            g = lambda x: (np.array([(D[p, x][v][k] if k else D[p, x][v]["next_n"] - D[p, x][v]["next_right"]) for v in V]), np.array([D[p, x][v][n] for v in V])); (a, b), (a0, b0) = g(w), g(W[0])
            if b.sum() == 0: out += f"{'-':>32s}"; continue
            s = (M @ a) / np.maximum(M @ b, 1); s0 = (M @ a0) / np.maximum(M @ b0, 1); d = f" {a.sum() / b.sum() - a0.sum() / b0.sum():+.3f}+-{(s - s0).std():.3f}" if w != W[0] else ""
            out += f"{a.sum() / b.sum():.3f}+-{s.std():.3f}{d}".rjust(32)
        print(out)
