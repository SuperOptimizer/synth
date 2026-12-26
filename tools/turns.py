"""turns.py DIR [NAME=]TILES .. [--json F] [--all]     how many turns a net counts from one traced fibre to the next that runs the same way across the sheets (truly one), and to the crossing layer half as far
DIR: the ladder's boxes (tools/ladder.py prep, and dirs.npz, which `score` leaves there); TILES: a net's folder with a folder of tiles a rung, as for `ladder.py score`.
It shows whether a net takes a sheet's two fibre layers for two sheets: then the first figure goes to 2 and the second to 1. Two fibres of one kind (H round the scroll, V along it), under 4 voxels apart along the sheet and .8 to 1.2 of the box's
usual spacing (data/ladder.tsv) across it; the crossing layer: one of each kind, .35 to .65 of it. The figure is the middle of |the phase's difference|. Every third tile from the second (25 of 75), as when it was first measured; --all: every tile.
Errors: the middle over blocks of 2 x 2 neighbouring tiles drawn anew 1000 times, the same draw for all nets; `less` is the difference to the first net with its paired error. In the JSON also `off`: the share of pairs not within half a turn of one. No part of docs/ladder.md's rule."""
import json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ladder as L
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
KIND = (("same", .8, 1.2, "next fibre the same way"), ("cross", .35, .65, "crossing layer"))
def count(d, r, it, every):
    n = tuple(int(r[c]) for c in ("nz", "ny", "nx")); org = np.array([int(r[c]) for c in "zyx"]); sp = float(r["spacing"]); dirs = L.ctdirs(d, n); F = np.load(d + "/fib.npz"); P = F["pts"] - org; fid = np.repeat(np.arange(len(F["off"]) - 1), np.diff(F["off"])); fam = F["fam"][fid] == "H"; X = {k[0]: [] for k in KIND}
    for t in L.tiles(it[0][1])[slice(None) if every else slice(1, None, 3)]:
        V = [L.phase(p, t[0]) for _, p in it]; h = V[0].shape[0]; o = t[4:7]; j = np.flatnonzero(((P >= o + 4) & (P < o + 2 * h - 5)).all(1))
        if len(j) < 100: continue
        N = dirs(P[j]); ph = np.stack([map_coordinates(x, ((P[j] - o) / 2 - .25).T, order=1, mode="nearest") for x in V], 1); q = cKDTree(P[j]).query_pairs(42, output_type="ndarray"); a, b = q.T; e = P[j[b]] - P[j[a]]; s = np.abs((e * N[a]).sum(1)); ok = (np.sqrt(np.maximum((e ** 2).sum(1) - s * s, 0)) < 4) & (fid[j[a]] != fid[j[b]]) & (np.abs((N[a] * N[b]).sum(1)) > .9)
        a, b, s = a[ok], b[ok], s[ok] / sp; dp = np.abs(ph[b] - ph[a]); same = fam[j[a]] == fam[j[b]]
        for k, lo, hi, _ in KIND: f = (same == (k == "same")) & (s >= lo) & (s < hi); X[k].append((t[1] * 10000 + t[2] // 2 * 100 + t[3] // 2, dp[f]))
    out = {}
    for k, *_ in KIND:
        B = {}; [B.setdefault(b, []).append(v) for b, v in X[k] if len(v)]; B = [np.concatenate(v) for v in B.values()]; A = np.concatenate(B); rng = np.random.default_rng(1); D = np.array([np.median(np.concatenate([B[i] for i in rng.integers(0, len(B), len(B))]), 0) for _ in range(1000)]); m = np.median(A, 0)
        out[k] = {"pairs": len(A), "blocks": len(B), "turns": m.tolist(), "err": D.std(0).tolist(), "less": (m - m[0]).tolist(), "lesserr": (D - D[:, :1]).std(0).tolist(), "two": (A > 1.5).mean(0).tolist(), "off": ((A <= .5) | (A >= 1.5)).mean(0).tolist(), "offerr": np.array([np.concatenate([(B[i] <= .5) | (B[i] >= 1.5) for i in rng.integers(0, len(B), len(B))]).mean(0) for _ in range(300)]).std(0).tolist()}
    return out
def main():
    a = sys.argv[1:]; js = None; every = "--all" in a; a = [v for v in a if v != "--all"]
    if "--json" in a: i = a.index("--json"); js = a[i + 1]; del a[i:i + 2]
    if len(a) < 2: sys.exit(__doc__)
    it = [((n.strip("=") or os.path.basename(p.rstrip("/"))), p) for n, _, p in (v.rpartition("=") for v in a[1:])]; J = {}
    for r in L.rows():
        have = [(n, f"{p}/{r['name']}") for n, p in it if os.path.isdir(f"{p}/{r['name']}")]
        if len(have) < len(it): continue
        J[r["name"]] = o = count(f"{a[0]}/{r['name']}", r, have, every)
        for k, _, _, t in KIND: x = o[k]; print(f"{r['name']:9s} {t:24s} {x['pairs']:6d} pairs, {x['blocks']:2d} blocks: " + "; ".join(f"{n} {m:.2f}+-{e:.2f}" + (f" ({d:+.2f}+-{f:.2f})" if i else "") + (f", over 1.5 at {100 * w:.0f} %" if k == "same" else "") for i, ((n, _), m, e, d, f, w) in enumerate(zip(have, x["turns"], x["err"], x["less"], x["lesserr"], x["two"]))), flush=True)
    if js: json.dump({"nets": [n for n, _ in it], **J}, open(js, "w"), indent=1)
if __name__ == "__main__": main()
