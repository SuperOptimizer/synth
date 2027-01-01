"""rollink_check.py make NAME L_MM H_MM              a strip of blocks that no mirror image or turn maps on itself (an F here, a 7 there, by lot), for a sheet of that length
rollink_check.py read NAME ROLL.scr BOXES HAND      of the perfect spiral r = 1 + .21 T mm: what a reader at its middle sees, by geometry alone (no u, no v, no hand in the roll's file), against the strip"""
import sys
import numpy as np
UM = 18.724e-3
def make(name, L, h):
    H, W = int(h / UM), int(L / UM); a = np.full((H, W), 1, "u1"); g = np.random.default_rng(3); c = 16   # a letter: 5 x 3 fields of 16 pixels (.3 mm)
    F = np.array([[1, 1, 1], [1, 0, 0], [1, 1, 0], [1, 0, 0], [1, 0, 0]]), np.array([[1, 1, 1], [0, 0, 1], [0, 1, 0], [0, 1, 0], [0, 1, 0]])
    for x in range(c, W - 4 * c, 4 * c): a[c // 2:c // 2 + 5 * c, x:x + 3 * c] = np.where(np.kron(F[g.integers(2)], np.ones((c, c))) > 0, 255, 1)[:H - c // 2]
    a.tofile(name + ".pen"); a.tofile(name + ".ink"); open(name + ".txt", "w").write(f"um 18.724\nn {H} {W}\nhand none\n"); print("strip", a.shape)
def read(name, boxes, hand):
    t = dict(l.split(None, 1) for l in open(name + ".txt")); H, W = map(int, t["n"].split()); a = np.fromfile(name + ".pen", "u1").reshape(H, W); T = np.linspace(0, 4, 400001); r = 1 + .21 * T; u = np.r_[0, np.cumsum(np.hypot(.21, 2 * np.pi * (r[1:] + r[:-1]) / 2) * np.diff(T))]
    Z, C, V = [], [], []
    for b in open(boxes).read().split():
        B = {l.split()[0]: l.split()[1:] for l in open(b + "/box.txt") if l.strip()}; n = [int(v) // 2 for v in B["n"]]; o = [float(v) for v in B["org"]]; um = float(B["um"][0]) / 1e3; k = np.fromfile(b + "/ink.u8", "u1").reshape(n); m = np.fromfile(b + "/m.u8", "u1").reshape(n); w = np.fromfile(b + "/w.f32", "<f4").reshape(n)
        i = np.argwhere((m == 1) & (w < -.5 + 15 / 180)); z, y, x = (o[d] + (2 * i[:, d] + 1) * um for d in range(3)); rr = np.hypot(y, x); Z.append(z); th = hand * np.arctan2(y, x) / (2 * np.pi); C.append(np.interp(th + np.rint((rr + .09 - 1) / .21 - th), T, u)), V.append(k[tuple(i.T)])   # (the written face lies half a thickness, .09 mm, nearer the core than the middle)
    z, c, v = map(np.concatenate, (Z, C, V)); out = np.array([1., 0, 0]); up = np.array([0, 0, 1.]); right = np.cross(out, up)   # at angle 0, x right, y down, z away: right-handed
    on = np.array([0, hand, 0.]); up = 1 if right @ on < 0 else -1   # `on`: where the sheet runs to, going outwards; the reader wants it at the left
    top = 2.1 if up > 0 else 0.; row = (top - z if up > 0 else z - top) / UM - (2.1 / UM - H) / 2 - .5; col = (np.floor(u[-1] / .3) * .3 - c) / UM - .5;   # (the sheet is a whole number of steps of .3 mm long)
    q = (row > 0) & (row < H - 1) & (col > 0) & (col < W - 1) & (v > 0)
    R = np.rint(row[q]).astype(int), np.rint(col[q]).astype(int); s = v[q] > 128; f = lambda b: float((b[R] > 128).astype("f4")[s].mean() - (b[R] > 128).astype("f4")[~s].mean()); o = {"as written": f(a), "mirrored": f(a[:, ::-1]), "upside down": f(a[::-1]), "turned round": f(a[::-1, ::-1])}
    print(f"{q.sum()} cells, {s.mean():.3f} inked; ink on ink less ink on blank:", {k: round(v, 3) for k, v in o.items()}); ok = q.sum() > 2e4 and o["as written"] > .9 and max(v for k, v in o.items() if k != "as written") < .6; print("ok" if ok else "FAILED"); sys.exit(not ok)
if sys.argv[1] == "make": make(sys.argv[2], float(sys.argv[3]), float(sys.argv[4]))
else: read(sys.argv[2], sys.argv[4], int(sys.argv[5]))
