"""bigscore.py NAME=FILE.tsv..       the tables of `bignet window` side by side: share of pairs over half a turn off, by place and window side, and how much each differs from the first
Files made with the same LIST, --outer, --n, --rad and --seed hold the same places. A place is resampled whole, 1000 times (+- one error); differences are paired by place. --per K: places v and v + K, ... lie in one box and are drawn together.
--hard T: one more table, of the plain and crushed places where distance gets under T of the next sheets right. `window --uneven` gives " uneven" rows besides, its narrower and wider ones together. --only A-B: windows A to B alone (one scroll's, say)"""
import sys, numpy as np
A = sys.argv[1:]; per = 0; T = 0; lo = 0; hi = 1 << 30
if "--only" in A: i = A.index("--only"); lo, hi = map(int, A[i + 1].split("-")); del A[i:i + 2]
if "--hard" in A: i = A.index("--hard"); T = float(A[i + 1]); del A[i:i + 2]
if "--per" in A: i = A.index("--per"); per = int(A[i + 1]); del A[i:i + 2]
if not A: sys.exit(__doc__)
D = {}; order = []; places = []
for a in A:
    n, _, f = a.rpartition("="); h, *R = [l.rstrip("\n").split("\t") for l in open(f)]
    for r in R:
        v = dict(zip(h, r))
        if not lo <= int(v["window"]) <= hi: continue
        who = v["who"] if v["who"].startswith("distance") else f"{n} {v['who'].split(':')[0]} {v['side']}"
        if who not in order: order.append(who)
        if v["place"] not in places: places.append(v["place"])
        D.setdefault((v["place"], who), {})[int(v["window"])] = {k: float(x) for k, x in v.items() if k not in ("window", "place", "side", "who")}
for p in [p for p in places if p.endswith(" even")]:   # (window --uneven: narrower and wider together, the counts added up)
    q = p[:-4] + "uneven"; places.append(q)
    for w in order:
        for r in (p[:-4] + "narrower", p[:-4] + "wider"):
            for v, x in D.get((r, w), {}).items(): y = D.setdefault((q, w), {}).setdefault(v, dict.fromkeys(x, 0)); D[q, w][v] = {k: y[k] + x[k] for k in x}
if T:
    P = {(p, v): x for p in ("plain", "crushed") for v, x in D.get((p, "distance"), {}).items() if x["next_n"] > 0 and x["next_right"] < T * x["next_n"]}; places.append(h_ := f"distance under {T:g} right (plain and crushed)")
    for w in order: D[h_, w] = {v + (p == "crushed") * 1000 * max(per, 1): D[p, w][v] for p, v in P if v in D.get((p, w), {})}
order.sort(key=lambda w: w.startswith("distance")); rng = np.random.default_rng(0)
Q = (("off, 12 voxels", "off12", "n12"), ("off, 32", "off32", "n32"), ("off, 64", "off64", "n64"), ("next sheet wrong", None, "next_n"),
     ("not sure of the next", ("next_n", "sure_n"), "next_n"), ("wrong where sure", ("sure_n", "sure_right"), "sure_n"), ("wrong, else distance", ("next_n", "mixed_right"), "next_n"), ("turns counted / true", "kept", "turns"))
for p in places:
    W = [w for w in order if (p, w) in D]
    if not W: continue   # (a kind that no window has)
    V = sorted(set.intersection(*[set(D[p, w]) for w in W])); G = np.array([v % per if per else v for v in V]); U = np.unique(G)
    if not V: continue
    B = rng.integers(0, len(U), (1000, len(U))); M = np.stack([(B == i).sum(1) for i in range(len(U))], 1)[:, np.searchsorted(U, G)]; print(f"\n{p}: {len(V)} places in {len(U)} groups; share wrong, +- its error; behind it the difference to {W[0]}")
    Q_ = [q for q in Q if not isinstance(q[1], tuple) or all(q[1][1] in D[p, w][v] for w in W for v in V)]; print(" " * 24 + "".join(f"{q[0]:>32s}" for q in Q_))
    for w in W:
        out = f"{w:24s}"
        for _, k, n in Q_:
            g = lambda x: (np.array([(D[p, x][v][k[0]] - D[p, x][v][k[1]] if isinstance(k, tuple) else D[p, x][v][k] if k else D[p, x][v]["next_n"] - D[p, x][v]["next_right"]) for v in V]), np.array([D[p, x][v][n] for v in V])); (a, b), (a0, b0) = g(w), g(W[0])
            if b.sum() == 0: out += f"{'-':>32s}"; continue
            s = (M @ a) / np.maximum(M @ b, 1); s0 = (M @ a0) / np.maximum(M @ b0, 1); d = f" {a.sum() / b.sum() - a0.sum() / b0.sum():+.3f}+-{(s - s0).std():.3f}" if w != W[0] and b0.sum() > 0 else ""
            out += f"{a.sum() / b.sum():.3f}+-{s.std():.3f}{d}".rjust(32)
        print(out)
