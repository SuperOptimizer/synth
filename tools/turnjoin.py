"""turnjoin.py BOX ..  [--procs 3] [--tiles v3]     the turns WSM v3 reads in a real box, cube by cube, as one field: BOX/turn.i8, from the overlapping cubes of `wsm tiles` in BOX/v3 (tiles*.tsv: idx gz gy gx oz oy ox; tNNNNNNN.bin: turn i16, 2048 a turn, band u8, papyrus u8, at half resolution)
turn.i8: three volumes one after the other, each z y x at half the box's resolution: cos and sin of 2 pi ph (127: 1; always of full length) and how sure they are (0 .. 127). ph as in a drawn box's ph.f32: whole on a sheet's middle, one more on the next sheet outwards.
A cube counts turns from its own start, most of them inwards, its whole number on the written face, .13 of a turn inwards of the sheet's middle (measured by a1's readings: .2 in drawn boxes by their labels, .1 in real ones by the grey). Joined: from the middle cube outwards, each onto what is there: which way
by the likeness of the slopes, by how much by the middle of the difference over the overlap (circular, faces weighing less); then every cube twice more against all others; one that is like none of them is left out. The way most cubes count and their mean zero are the box's.
sure = v3 calls it papyrus x the cubes that lie over each other agree (a quarter of a turn apart: 0; where only one cube answered: .6) x a turn takes between 6 and 60 voxels there."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import boxes
import glob, os, sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
def load(d, tiles):
    n = [int(x) for x in next(l for l in boxes.lines(d) if l.startswith("n ")).split()[1:4]]; L = [l.split() for f in sorted(glob.glob(f"{d}/{tiles}/tiles*.tsv")) for l in open(f) if l.strip() and l[0] != "#"]; out = []
    for l in L:
        b = np.fromfile(f"{d}/{tiles}/t{int(l[0]):07d}.bin", "u1"); m = round((len(b) / 4) ** (1 / 3)); assert len(b) == 4 * m ** 3, (d, l[0], len(b)); out.append((tuple(int(x) // 2 for x in l[4:7]), b[:2 * m ** 3].view("<i2").reshape((m,) * 3) / np.float32(2048), b[3 * m ** 3:].reshape((m,) * 3) > 0))
    return [x // 2 for x in n], out
def join(n, C):   # C: (first voxel, turns, papyrus) a cube; n and all in cells of 2 voxels. Unit vectors of ph, how sure, each cube's likeness to the others, how many cubes lie over a place
    m = C[0][1].shape[0]; h = np.minimum(np.arange(m) + .5, m - np.arange(m) - .5) / (m / 2); h = np.clip(h / .5, .05, 1); W = (h[:, None, None] * h[:, None] * h).astype("f4"); sl = lambda o: tuple(slice(x, x + m) for x in o)
    U = [np.exp(2j * np.pi * T).astype("c8") for _, T, _ in C]; Gr = [np.stack(np.gradient(T)).astype("f4") for _, T, _ in C]; Z = np.zeros(n, "c8"); Q = np.zeros(n, "f4"); S = np.zeros([3] + n, "f4"); sg, of = np.ones(len(C)), np.zeros(len(C), "c8")
    def fit(i):   # which way and by how much cube i goes onto what is there
        s = sl(C[i][0]); w = W * C[i][2] * (Q[s] > 0); w = w * (np.abs(Z[s]) > .5 * Q[s]); k = 1. if float((w * (S[(slice(None),) + s] * Gr[i]).sum(0)).sum()) >= 0 else -1.; u = U[i] if k > 0 else U[i].conj(); d = Z[s] / np.maximum(np.abs(Z[s]), 1e-6) * u.conj(); z = (w * d).sum()
        z = (w * d * (np.abs(np.angle(d * np.conj(z))) < np.pi / 2)).sum(); return k, z / max(abs(z), 1e-9), abs(z) / max(float(w.sum()), 1e-9), float(w.sum())   # once more without what lies over a quarter of a turn off
    def put(i, sign):
        s = sl(C[i][0]); w = W * C[i][2]; u = (U[i] if sg[i] > 0 else U[i].conj()) * of[i]; Z[s] += sign * w * u; Q[s] += sign * w; S[(slice(None),) + s] += sign * w * sg[i] * Gr[i]
    c0 = np.array(n) / 2 - m / 2; left = sorted(range(len(C)), key=lambda i: float(((np.array(C[i][0]) - c0) ** 2).sum())); of[left[0]] = 1; put(left.pop(0), 1); like = {}
    while left:   # the cube with most common ground next
        F = {i: fit(i) for i in left}; i = max(F, key=lambda i: F[i][2] * F[i][3]); sg[i], of[i] = F[i][:2]
        if F[i][3] == 0: of[i] = 1
        put(i, 1); left.remove(i)
    for _ in range(2):
        for i in range(len(C)):
            put(i, -1); k, z, q, w = fit(i); like[i] = q if w > 0 else np.nan
            if w > 0: sg[i], of[i] = k, z
            put(i, 1)
    num = np.zeros(n, "u1"); R = np.zeros(n, "c8"); P = np.zeros(n, "f4"); A = np.zeros(n, "f4"); B = np.zeros(n, "f4"); own = {i: float(np.clip((q - .4) / .3, 0, 1)) if q == q else 1. for i, q in like.items()}   # a cube unlike all others says nothing
    for i in range(len(C)): s = sl(C[i][0]); k = own[i]; num[s] += k > 0; R[s] += k * W * (U[i] if sg[i] > 0 else U[i].conj()) * of[i]; B[s] += k * W; A[s] += W; P[s] += k * W * C[i][2]
    A = np.maximum(A, 1e-9); r = np.abs(R) / np.maximum(B, 1e-9); agree = np.where(num > 1, np.clip((r - .7071) / .2929, 0, 1), .6); u = R / np.maximum(np.abs(R), 1e-6)
    way = 1. if sg.sum() >= 0 else -1.; mine = sg == way; z = of[mine].sum(); lock = abs(z) / mine.sum(); u = u * np.conj(z / max(abs(z), 1e-9)); u = (u.conj() if way > 0 else u) * np.exp(-2j * np.pi * .13)   # the box's zero: the mean of its cubes'. v3 counts inwards, ph outwards
    g2 = np.zeros(n, "f4")
    for x in range(3): e = [slice(None)] * 3; f = e.copy(); e[x] = slice(2, None); f[x] = slice(None, -2); p = [(0, 0)] * 3; p[x] = (1, 1); g2 += np.pad(np.angle(u[tuple(e)] * u[tuple(f)].conj()) / (8 * np.pi), p, mode="edge") ** 2   # turns a voxel of the box
    v = np.sqrt(g2); pace = np.clip((1 / 5 - v) / (1 / 5 - 1 / 6), 0, 1) * np.clip((v - 1 / 80) / (1 / 60 - 1 / 80), 0, 1); return u, agree * (P / A) * pace, like, num, mine.mean(), lock
def one(a):
    d, tiles = a; n, C = load(d, tiles); u, q, like, num, way, lock = join(n, C); np.concatenate([np.rint(127 * np.clip(x, -1, 1)).astype("i1").ravel() for x in (u.real, u.imag, q)]).tofile(d + "/turn.i8.part"); os.replace(d + "/turn.i8.part", d + "/turn.i8")
    v = np.fromfile(d + "/ct.u8", "u1").reshape([x for k in n for x in (k, 2)]).mean((1, 3, 5)); f = ((np.angle(u) / (2 * np.pi)) % 1 * 20).astype(int); k = q > .3
    g = np.array([v[k & (f == i)].mean() if (k & (f == i)).any() else 0 for i in range(20)]); z = (g * np.exp(2j * np.pi * (np.arange(20) + .5) / 20)).sum(); L = np.array([x for x in like.values() if x == x])
    return f"{os.path.basename(os.path.normpath(d))}\t{q.mean():.2f}\t{(q > .5).mean():.2f}\t{L.mean():.2f}\t{L.min():.2f}\t{way:.2f}\t{lock:.2f}\t{np.angle(z) / (2 * np.pi):+.2f}\t{abs(z) / 10 / max(g.mean(), 1e-6):.2f}"
if __name__ == "__main__":
    from multiprocessing import Pool
    A = sys.argv[1:]; opt = lambda k, d: (A.pop(A.index(k) + 1), A.remove(k))[0] if k in A else d; np_, t = int(opt("--procs", 3)), opt("--tiles", "v3")
    if not A: sys.exit(__doc__)
    print("box\tsure\tshare over .5\tcubes agree, mean\tworst cube\tcount one way\ttheir zeros agree\tbrightest at turn\tby how much", flush=True)
    with Pool(np_) as p:
        for x in p.imap(one, [(d, t) for d in A]): print(x, flush=True)
