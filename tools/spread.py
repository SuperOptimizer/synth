"""spread.py: widens a crushed scroll where its sheets lie closer than real ones do, and only there; or, with --turn, gives it a height of a turn of its own.
python spread.py IN.scr OUT.scr [--to .13] [--steep 2.5] [--most 1.7] [--list LIST NEWLIST].. [--um 9.6] [--look]
The crush lets pressed sheets give too much: they end 93 - 102 um from sheet to sheet, real ones lie 132 - 165 apart (docs/style-measured.md). Every point moves outwards along its radius from the scroll's axis:
r' = the sum of s dr, s = (`to` in mm / the spacing met round the place) to the power `steep`, 1 .. `most`; the spacing is the volume over the sheets' area in it, smoothed over about .3 mm across the sheets and 5 along them.
s is never under 1 and changes smoothly, so along each radius the order of all points stays: sheets that did not cross do not cross afterwards, and none comes closer to the next than it was, measured along the radius.
Thickness, turns and marks stay as they are.
python spread.py IN.scr OUT.scr --turn UM[,SD[,ALONG]] [--seed 1] ..: the whole scroll as many times as large as brings its turns to UM, middle over the scroll (as tools/scale.py: all lengths); then s = exp(SD x a smooth noise), over about ALONG mm (6) every way, with sheets and the air within them as much thicker: turns of many heights in one scroll.
--list: the boxes of a render list go along with the papyrus in their middle."""
import sys, argparse
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
A = argparse.ArgumentParser(); A.add_argument("inp"); A.add_argument("out"); A.add_argument("--to", type=float, default=.13); A.add_argument("--most", type=float, default=1.7); A.add_argument("--um", type=float, default=9.6)
A.add_argument("--steep", type=float, default=2.5); A.add_argument("--along", type=float, default=5); A.add_argument("--across", type=float, default=.25); A.add_argument("--list", nargs=2, action="append", default=[]); A.add_argument("--look", action="store_true"); A.add_argument("--turn", default=""); A.add_argument("--seed", type=int, default=1); a = A.parse_args()
H = np.dtype([("magic", "S8"), ("version", "<i8"), ("nu", "<i8"), ("nv", "<i8"), ("seed", "<u8"), ("step", "<f8"), ("hand", "<f8"), ("thick", "<f8"), ("lo", "<f8", 3), ("hi", "<f8", 3), ("name", "S64"), ("pad", "S80")])
b = bytearray(open(a.inp, "rb").read()); h = np.frombuffer(b, H, 1); nu, nv, step = int(h["nu"][0]), int(h["nv"][0]), float(h["step"][0]); n = nu * nv; assert H.itemsize == 256 and h["magic"][0].startswith(b"synscr")
X = np.frombuffer(b, "<f4", 3 * n, 256).reshape(n, 3); T = np.frombuffer(b, "<f4", n, 256 + 16 * n); S0 = 1.; turn = [float(v) for v in a.turn.split(",")] if a.turn else []
def height(X, T, k=6000):   # of a turn, mm, along the normal from points drawn by seed to the plane through the same sheet's points one turn on, the nearer side: middle over the scroll
    G = X.reshape(-1, nv, 3).astype("f8"); N = np.cross(np.gradient(G, axis=0), np.gradient(G, axis=1)).reshape(n, 3); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12; q = np.random.default_rng(1).choice(n, min(k, n), False); K = cKDTree(X); o = np.full(len(q), np.inf)
    for i, nb in enumerate(K.query_ball_point(X[q], 1.5 * step + .25, workers=4)):
        nb = np.array(nb); m = N[q[i]]; d = X[nb] - X[q[i]].astype("f8"); y = d @ m; e = np.linalg.svd(m[None])[2][1:]; flat = (np.linalg.norm(d - y[:, None] * m, axis=1) < 1.5 * step) & (abs(N[nb] @ m) > .9); u = T[nb] - T[q[i]]
        for sg in (1, -1):
            g = flat & (abs(u - sg) < .3)
            if g.sum() >= 4: o[i] = min(o[i], abs(np.linalg.lstsq(np.c_[np.ones(g.sum()), d[g] @ e.T], y[g], rcond=None)[0][0]))
    return np.median(o[np.isfinite(o)])
if turn:
    was = height(X, T); S0 = turn[0] * 1e-3 / was; assert .3 < S0 < 3, S0; f = np.frombuffer(b, "<f4", 6 * n, 256); f[:4 * n] *= S0; f[5 * n:] *= S0; step *= S0; h["step"][0] = step; h["thick"][0] *= S0; print(f"turns {was * 1e3:.0f} um in the middle: all lengths times {S0:.3f}")
z0, z1 = X[:, 0].min() - 1e-3, X[:, 0].max() + 1e-3; nz = max(int((z1 - z0) / 1.), 2); zz = lambda z: np.clip((z - z0) / (z1 - z0) * nz - .5, 0, nz - 1)
i = T < 1.5; k = np.clip(((X[i, 0] - z0) / (z1 - z0) * nz).astype(int), 0, nz - 1); w = np.maximum(np.bincount(k, minlength=nz), 1); c = np.stack([np.interp(np.arange(nz), np.flatnonzero(w > 9), (np.bincount(k, X[i, d], nz) / w)[w > 9]) for d in (1, 2)], 1); c = nd.gaussian_filter1d(c, 5, axis=0, mode="nearest")
axis = lambda z: np.stack([np.interp(zz(z), np.arange(nz), c[:, d]) for d in (0, 1)], 1)
NA, DR = 360, .1
def polar(P): q = P[:, 1:] - axis(P[:, 0]); return np.hypot(q[:, 0], q[:, 1]), np.arctan2(q[:, 0], q[:, 1]) % (2 * np.pi), q
r, th, q = polar(X.astype("f8")); nr = int(r.max() / DR) + 3
g = np.zeros((nz, NA, nr), "f4"); np.add.at(g, (np.clip(((X[:, 0] - z0) / (z1 - z0) * nz).astype(int), 0, nz - 1), (th / (2 * np.pi) * NA).astype(int) % NA, (r / DR).astype(int)), step * step)   # area
R = (np.arange(nr) + .5) * DR; vol = np.broadcast_to((z1 - z0) / nz * 2 * np.pi / NA * R * DR, g.shape).astype("f4").copy(); inside = np.maximum.accumulate((g > 0)[:, :, ::-1], 2)[:, :, ::-1]; vol *= inside
def smooth(v):   # along the sheets by `along` mm: in z and, at each radius, round the axis; across by `across`
    v = nd.gaussian_filter1d(nd.gaussian_filter1d(v, a.across / DR, axis=2, mode="nearest"), a.along / ((z1 - z0) / nz), axis=0, mode="nearest"); f = np.fft.rfft(v, axis=1); m = np.arange(f.shape[1])[:, None]; s = a.along / np.maximum(R, .5)[None, :]
    return np.fft.irfft(f * np.exp(-.5 * (m * s) ** 2)[None], NA, axis=1).astype("f4")
area, room = smooth(g), smooth(vol); D = room / np.maximum(area, 1e-9); s = np.where(area > 1e-6, np.clip((a.to / np.maximum(D, 1e-3)) ** a.steep, 1, a.most), 1).astype("f4"); s = np.where(room > 1e-6, s, 1)
if turn:   # a noise with no seam round the scroll: made in the plane and read on the grid of the polar one
    e = np.random.default_rng([a.seed, 77]); along = turn[2] if len(turn) > 2 else 6.; sd = turn[1] if len(turn) > 1 else 0.; m = int(2 * r.max() / .5) + 8; v = e.standard_normal((nz + 8, m, m)).astype("f4")
    v = nd.gaussian_filter(v, (along / ((z1 - z0) / nz) / 2, along / 1., along / 1.), mode="wrap"); v /= v.std(); t0 = (np.arange(NA) + .5) / NA * 2 * np.pi; Y0, X0 = np.sin(t0)[:, None] * R / .5 + m / 2, np.cos(t0)[:, None] * R / .5 + m / 2
    s = np.exp(sd * np.stack([nd.map_coordinates(v[k + 4], [Y0, X0], order=1, mode="nearest") for k in range(nz)])).astype("f4")
G = np.concatenate([np.zeros((nz, NA, 1), "f4"), np.cumsum(s, 2) * DR], 2)
def move(P):
    r, th, q = polar(P); C = np.stack([zz(P[:, 0]) , th / (2 * np.pi) * NA - .5, r / DR]); C[1] %= NA; E = np.concatenate([G, G[:, :1]], 1); r2 = nd.map_coordinates(E, C, order=1, mode="nearest"); f = np.where(r > 1e-6, r2 / np.maximum(r, 1e-6), 1); O = P.copy(); O[:, 1:] = axis(P[:, 0]) + q * f[:, None]; return O
Y = move(X.astype("f8")).astype("f4")
if turn:   # as thick as the room each sheet gets along its own normal: s of it along the radius, r' / r round the axis, 1 along it
    g3 = X.reshape(-1, nv, 3).astype("f8"); N = np.cross(np.gradient(g3, axis=0), np.gradient(g3, axis=1)).reshape(n, 3); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12; e1 = q / np.maximum(r, 1e-6)[:, None]; c1 = (N[:, 1:] * e1).sum(1); c2 = N[:, 1] * -e1[:, 1] + N[:, 2] * e1[:, 0]
    sp = nd.map_coordinates(np.concatenate([s, s[:, :1]], 1), [zz(X[:, 0].astype("f8")), (th / (2 * np.pi) * NA - .5) % NA, r / DR - .5], order=1, mode="nearest"); ro = np.hypot(*(Y[:, 1:] - axis(Y[:, 0])).T) / np.maximum(r, 1e-6)
    w = 1 / np.sqrt((c1 / sp) ** 2 + (c2 / np.maximum(ro, .1)) ** 2 + N[:, 0] ** 2 + 1e-12); f[3 * n:4 * n] *= w; f[5 * n:] *= w; print("height of a turn against the scroll's middle, 10/50/90 %: " + "/".join(f"{x:.2f}" for x in np.percentile(w, [10, 50, 90])))
def pitch(P, m=20000):
    r = np.random.default_rng(1); f = np.flatnonzero(np.isfinite(T)); i = r.choice(f, min(m, len(f)), replace=False); K = cKDTree(P[f]); d, k = K.query(P[i], 60, distance_upper_bound=.6, workers=4); k2 = np.minimum(k, len(f) - 1); u = np.where(np.isfinite(d), T[f][k2] - T[i][:, None], 9); return np.where((abs(abs(u) - 1) < .4), d, np.inf).min(1)
if a.look:
    p, q2 = pitch(X), pitch(Y); f = np.isfinite(p) & np.isfinite(q2); P = lambda v: "/".join(f"{x * 1000:.0f}" for x in np.percentile(v, [10, 50, 90])) if len(v) else "-"
    print(f"to the next turn, um (points .3 mm apart: a little long): before {P(p[f])}, after {P(q2[f])}; places under .11 before: {np.mean(p[f] < .11):.2f}, there {P(p[f & (p < .11)])} -> {P(q2[f & (p < .11)])}; places over .16: {P(p[f & (p > .16)])} -> {P(q2[f & (p > .16)])}; none within .6 mm {1 - np.isfinite(p).mean():.2f}")
print(f"stretch 10/50/90 %: " + "/".join(f"{x:.2f}" for x in np.percentile(s[inside], [10, 50, 90])) + f"; radius {r.max():.1f} -> {np.hypot(*(Y[:, 1:] - axis(Y[:, 0])).T).max():.1f} mm")
for old, new in a.list:
    L = [l.split() for l in open(old) if len(l.split()) > 2]; O = np.array([[float(v) for v in l[1].split(",")] for l in L]); hf = np.array([[float(v) for v in l[2].split(",")] for l in L]) * a.um * 5e-4; M = move((O + hf) * S0) - hf
    open(new, "w", newline="\n").write("".join(" ".join([l[0], ",".join(f"{v:.4f}" for v in m)] + l[2:]) + "\n" for l, m in zip(L, M)))
o = np.frombuffer(b, "<f4", 3 * n, 256).reshape(n, 3); o[:] = Y; h["lo"][0], h["hi"][0] = Y.min(0), Y.max(0)
open(a.out, "wb").write(b)
