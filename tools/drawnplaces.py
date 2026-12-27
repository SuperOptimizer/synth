"""drawnplaces.py ROLL.scr [--n 9] [--side 256] [--um 9.6] [--seed 1] [--clear LIST]     places for boxes in a drawn roll, by chance and by the rule that chose the real ones (tools/places.py)
The roll is cut into chunks of 1024 voxels, laid at a random place over it; in chunks by chance one box of 384^3 each at a random place on the 128 grid, taken if three tenths of it and more are papyrus. What is given is the box of --side in the middle of it, or in a corner of it
where --side is larger: a line Z,Y,X (mm, render's --org) and the share of papyrus. The share is told from the sheet: its area times its thickness; against drawn boxes right in the mean, +- .13 for a single one. No card, no drawing.
Places picked by hand or by how much papyrus they hold are too solid: the sets of 26 December 2026 had .15 of their room in openings wider than 86 um, real places by chance .21, places by this rule .23.
--clear: a list of render's (DIR Z,Y,X NZ,NY,NX ..): no place meets one of its boxes. The same roll and seed give the same places."""
import argparse, sys, zlib, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
def load(f):   # the sheet's pieces: where, and how much papyrus, mm3, sorted by z; the roll's corners
    import pitch
    P, _, _, th, _ = pitch.load(f); nu, nv = (int(x) for x in np.fromfile(f, "<i8", 2, offset=16)); G = P.reshape(nu, nv, 3); a = np.linalg.norm(np.cross(G[1:, :-1] - G[:-1, :-1], G[:-1, 1:] - G[:-1, :-1]), axis=-1) * np.nan_to_num(th.reshape(nu, nv)[:-1, :-1]); C = G[:-1, :-1].reshape(-1, 3); a = a.ravel()
    ok = np.isfinite(a) & (a > 0) & (a < .1) & np.isfinite(C).all(1); C, a = C[ok], a[ok]; o = np.argsort(C[:, 0], kind="stable"); return C[o], a[o], C.min(0), C.max(0)
def share(C, a, z, side):
    i, j = np.searchsorted(C[:, 0], [z[0], z[0] + side]); m = ((C[i:j, 1:] > z[1:]) & (C[i:j, 1:] < z[1:] + side)).all(1); return float(a[i:j][m].sum() / side ** 3)
def places(roll, n, side, um, seed, clear=(), tries=40):
    C, a, lo, hi = roll; u = um / 1000; big, c = 384 * u, 1024 * u; r = np.random.default_rng([seed, zlib.crc32(b"drawnplaces")]); at = lo - r.random(3) * c * [0, 1, 1]; m = np.ceil((hi - at) / c).astype(int); K = np.array(list(np.ndindex(*m))); r.shuffle(K); out = []
    for k in K:
        o = at + k * c; w = np.array([min(c, hi[0] - o[0]), c, c])   # the roll's end cuts the last chunks short, as it does a scan's
        if w[0] < big: continue
        for _ in range(tries):
            z = o + np.floor(r.random(3) * ((w / u - 384) // 128 + 1)) * 128 * u; q = z + (big - side * u) / 2
            if any((abs(q + side * u / 2 - y) < (side * u + s) / 2).all() for y, s in clear): continue
            p = share(C, a, z, big)
            if p >= .3: out.append((q, p)); break
        if len(out) == n: break
    return out
if __name__ == "__main__":
    A = argparse.ArgumentParser(); A.add_argument("roll"); A.add_argument("--n", type=int, default=9); A.add_argument("--side", type=int, default=256); A.add_argument("--um", type=float, default=9.6); A.add_argument("--seed", type=int, default=1); A.add_argument("--clear", default=""); g = A.parse_args(); L = []
    for l in open(g.clear) if g.clear else []:
        q = l.split(); s = np.array([int(x) for x in q[2].split(",")]) * g.um / 1000; L.append((np.array([float(x) for x in q[1].split(",")]) + s / 2, s))
    O = places(load(g.roll), g.n, g.side, g.um, g.seed, L); [print(",".join(f"{x:.4f}" for x in z), f"{p:.2f}") for z, p in O]
    if len(O) < g.n: print(f"only {len(O)} of {g.n} places: the roll is too small", file=sys.stderr)
