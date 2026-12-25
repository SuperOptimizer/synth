"""walk.py DIR TILES [TILES ..] [--json OUT]     breaks a centimetre: how often a sheet is lost along a traced fibre once a net's tiles have been made one field over the whole box
DIR: the ladder's boxes (DIR/RUNG/fib.npz: tools/ladder.py prep). TILES: a net's folder with a folder of tiles a rung; beside each, RUNG.f32, the field: `uw sync TILES/RUNG TILES/RUNG.f32 --whole --circ --umb none` (max's uw).
A fibre lies on one sheet, so the field should stay the same along it. It is followed point by point, 6 voxels a step, whole turns taken out of each step (the blended field has them where tiles meet); when it has drifted by more than half a turn
from where the walk was last set right, that is a break, and the walk is set right again there. Breaks over the length followed, fibres round the scroll (H) and along it (V).
It judges net and sync together, on fibres that a network traced, some of which jump sheets themselves; a flat field has no breaks at all, so read it beside `turns kept`. No part of docs/ladder.md's rule. Errors: blocks of 192 voxels of the box
drawn anew 1000 times, the same draw for all nets; `less` is the difference to the first net with its paired error."""
import json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
def rows(): L = [l.rstrip("\n").split("\t") for l in open(os.path.dirname(os.path.abspath(__file__)) + "/../data/ladder.tsv", encoding="utf-8") if l.strip() and l[0] != "#"]; return [dict(zip(L[0], r)) for r in L[1:]]
def walk(F, pts, off, fam, o):
    """breaks and steps followed, by block and family"""
    h = np.array(F.shape); c = pts - o; i = np.clip(np.floor(c / 2).astype(int), 0, h - 1); f = np.asarray(F[tuple(i.T)], "f8"); nb = [int(np.ceil(v * 2 / 192)) for v in h]; b = np.ravel_multi_index(tuple(np.minimum((c // 192).astype(int), np.array(nb) - 1).T), nb)
    B = np.zeros((2, np.prod(nb))); S = np.zeros_like(B)
    for k in range(len(off) - 1):
        a = slice(off[k], off[k + 1]); v = f[a]; q = b[a]; g = 0 if fam[k] == "H" else 1; d = np.diff(v); d -= np.round(d); s = 0.
        for j, x in enumerate(d):
            if x != x: s = 0.; continue
            s += x; S[g, q[j]] += 1
            if abs(s) > .5: B[g, q[j]] += 1; s = 0.
    return B, S
def main():
    a = sys.argv[1:]; js = None
    if "--json" in a: i = a.index("--json"); js = a[i + 1]; del a[i:i + 2]
    if len(a) < 2: sys.exit(__doc__)
    out = {}
    for r in rows():
        d = f"{a[0]}/{r['name']}"; z = np.load(d + "/fib.npz"); o = np.array([int(r[c]) for c in "zyx"]); h = [int(r[c]) // 2 for c in ("nz", "ny", "nx")]; um = float(r["um"]); rng = np.random.default_rng(0); D = None; first = None
        for t in a[1:]:
            p = f"{t}/{r['name']}.f32"
            if not os.path.exists(p): continue
            B, S = walk(np.memmap(p, "<f4", "r", shape=tuple(h)), z["pts"], z["off"], z["fam"], o); D = rng.integers(0, B.shape[1], (1000, B.shape[1])) if D is None else D; cm = S * 6 * um / 1e4
            v = B.sum(1) / cm.sum(1); w = np.stack([B[g][D].sum(1) / cm[g][D].sum(1) for g in (0, 1)]); first = (v, w) if first is None else first; n = os.path.basename(t.rstrip("/"))
            out.setdefault(r["name"], {})[n] = {"breaks_cm": v.tolist(), "err": w.std(1).tolist(), "less": (v - first[0]).tolist(), "lesserr": (w - first[1]).std(1).tolist(), "cm": cm.sum(1).tolist()}
            print(f"{r['name']:9s} {n:10s} breaks a cm: round {v[0]:.2f} +- {w[0].std():.2f}, along {v[1]:.2f} +- {w[1].std():.2f}; less the first: {v[0] - first[0][0]:+.2f} +- {(w[0] - first[1][0]).std():.2f}, {v[1] - first[0][1]:+.2f} +- {(w[1] - first[1][1]).std():.2f}   ({cm.sum(1)[0]:.0f}, {cm.sum(1)[1]:.0f} cm)", flush=True)
    if js: json.dump(out, open(js, "w"), indent=1)
if __name__ == "__main__": main()
