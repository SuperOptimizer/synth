"""big24.py exact BOX.. DUMP N        windows of `bignet dump --cell 4 --grey 0 --cut 0 --hot 0` (no stretch): each a turned piece of one of the boxes, voxel for voxel, its turns those between the cells
   big24.py marks DUMP N USES        greyed, stretched, damaged windows: the scan against its own labels, the normals against the turns, the wide look against the window
   big24.py turns DUMP N KEEP          windows turned on the card (--keep): scan, turns, weights, normals' products, the mean normal and the wide look all by one turn
   big24.py way DUMP N KEEP            --way: in windows of an upright spiral, turned every way, f f' is one direction in the sheet: round the scroll on a sheet's inner side, along its axis on the outer
   big24.py near DUMP DUMP N USES      the same windows without and with --near 1: alike within the ball, nothing or another box beyond it, and no label counts there
   big24.py coarse DIR | enlarged DIR   a coarse and a fine folder of one place, 8.64 and 2.4 um, origins that fit no common lattice; after `bignet enlarge` the picture is the same waves at the same mm, the empty corner empty, `see` the lower
   big24.py same DUMP DUMP           two dumps alike but for the turn's rounding to 1 / 512 in a packed box"""
import sys, os, numpy as np
from itertools import product
c, A = sys.argv[1], sys.argv[2:]; rd = lambda d, i, u, k, t, s: np.fromfile(f"{d}/w{i:02d}.{k}{u or ''}.{'u8' if t == 'u1' else 'f32'}", t).reshape(s)
if c == "scanner":   # D0 as the scan is, D1 as other scanners see it
    n = int(A[2]); C, S = [], []; first = os.path.join(A[1], "w00."); K = {f.split(".", 1)[1] for f in os.listdir(A[0]) if f.startswith("w00.")}
    for i in range(n):
        for k in K:
            a, b = (np.fromfile(f"{d}/w{i:02d}.{k}", "u1") for d in A[:2])
            if not k.startswith("ct"): assert (a == b).all(), f"window {i}: {k} is another"
        s = round(len(np.fromfile(f"{A[0]}/w{i:02d}.ct.u8", "u1")) ** (1 / 3)); a, b = (np.fromfile(f"{d}/w{i:02d}.ct.u8", "u1").reshape(s, s, s).astype("f4") for d in A[:2]); assert (a != b).mean() > .3; q = slice(8, -8); a0 = a[q, q, q].ravel(); r = lambda *t: np.corrcoef(a0, np.roll(b, t, (0, 1, 2))[q, q, q].ravel())[0, 1]
        c0 = r(0, 0, 0); C.append(c0)
        for e in np.eye(3, dtype=int):   # the best place, by a parabola through three; along a sheet nothing says where it is
            u, v = r(*e) - c0, r(*-e) - c0
            if u + v < -.01: S.append((u - v) / (-2 * (u + v))); assert abs(S[-1]) < .12, f"window {i} is shifted by {S[-1]:.2f}"
    assert min(C) > .3; print(f"{n} windows as other scanners see them: alike to the scan by {min(C):.2f} to {max(C):.2f}, shifted by {np.abs(S).max():.2f} voxels at most ({len(S)} ways), labels the same"); sys.exit()
if c == "exact":
    N = int(A[-1]); D = A[-2]; B = []
    for b in A[:-2]: n = [int(v) for v in [l for l in open(f"{b}/box.txt") if l[:2] == "n "][0].split()[1:]]; B.append((np.fromfile(f"{b}/ct.u8", "u1").reshape(n), np.fromfile(f"{b}/ph.f32", "f4").reshape([v // 4 for v in n])))
    ways = set()
    for i in range(N):
        use = rd(D, i, 0, "use", "f4", (-1,)); S = round(os.path.getsize(f"{D}/w{i:02d}.ct.u8") ** (1 / 3)); H = S // 4; u = rd(D, i, 0, "ct", "u1", (S,) * 3); t = rd(D, i, 0, "t", "f4", (H,) * 3); hit = []
        for pm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
            f = tuple(slice(None, None, int(v)) for v in use[3:6]); v = u[f].transpose(np.argsort(pm)); w = t[f].transpose(np.argsort(pm))
            for k, (ct, ph) in enumerate(B):
                m = [a - S + 1 for a in ct.shape]
                for o in np.argwhere(ct[:m[0], :m[1], :m[2]] == v[0, 0, 0]):
                    if (ct[o[0], o[1], o[2]:o[2] + S] == v[0, 0]).all() and (ct[tuple(slice(a, a + S) for a in o)] == v).all(): hit.append((k, o, w, pm))
        assert len(hit) == 1, f"window {i} is no piece of a box"; k, o, w, pm = hit[0]; ways.add((pm, tuple(use[3:6]))); ph = B[k][1]; g = [(np.arange(H) * 4 + 1.5 + o[a] + .5) / 4 - .5 for a in range(3)]; q = 0
        for e in product((0, 1), repeat=3):
            x = 1; ix = []
            for a in range(3): l = np.minimum(np.floor(g[a]), ph.shape[a] - 2).astype(int); fr = g[a] - l; sh = [1, 1, 1]; sh[a] = H; ix.append(l + e[a]); x = x * np.reshape(fr if e[a] else 1 - fr, sh)
            q = q + x * ph[np.ix_(*ix)]
        r = w - q; m = np.isfinite(r) & (w != 0); r = r - np.round(np.median(r[m])); bad = abs(r[m] - np.round(r[m])).max(); assert m.mean() > .3 and bad < .01 and (abs(r[m]) < .01).mean() > .9, (i, bad)
    print(f"{N} windows, {len(ways)} ways round: pieces of the boxes to the voxel, turns to {bad:.5f}"); assert len(ways) > N / 2
if c == "marks":
    D, N, U = A[0], int(A[1]), int(A[2]); res = []; kinds = set()
    for i, s in product(range(N), range(U)):
        S = round(os.path.getsize(f"{D}/w{i:02d}.ct.u8") ** (1 / 3)); H = S // 4; g = lambda k, t, sh: rd(D, i, s, k, t, sh); u = g("ct", "u1", (S,) * 3); t = g("t", "f4", (H,) * 3); L = g("lab", "f4", (11,) + (H,) * 3); p = g("pap", "f4", (H,) * 3) > 0; h = g("hot", "f4", (H,) * 3)
        cm = u.reshape(H, 4, H, 4, H, 4).mean((1, 3, 5)); G = np.stack(np.gradient(t)); k = p.copy(); sn = u[::4, ::4, ::4] > 0; assert (L[0][~sn] == 0).all(), "an empty place counts"
        for a in range(3): k &= np.roll(p, 1, a) & np.roll(p, -1, a)
        k[[0, -1]] = 0; k[:, [0, -1]] = 0; k[:, :, [0, -1]] = 0; l = np.linalg.norm(G, axis=0); k &= l < .5; G = G / np.maximum(l, 1e-6); q = np.max([abs(L[5 + j] - G[a] * G[b])[k] for j, (a, b) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)))], 0)
        f = lambda m: cm[m & sn].mean(); kinds |= set(np.unique(h)); hot = [f(p & (h == v)) - f(~p & (h == v)) for v in (1, 2, 3) if (p & sn & (h == v)).sum() > 60 and (~p & sn & (h == v)).sum() > 60]; r = 1
        if os.path.exists(f"{D}/w{i:02d}.wide.u8"):
            w = np.fromfile(f"{D}/w{i:02d}.wide{s or ''}.u8", "u1"); W = round(w.size ** (1 / 3)); w = w.reshape((W,) * 3).astype(float); x = (S - 1) / 2 + 8 * (np.arange(W) - (W - 1) / 2); j = [a for a in range(W) if x[a] >= 4 and x[a] + 5 <= S]; b = lambda a: slice(int(x[a] - 3.5), int(x[a] + 4.5)); o = np.array([[[u[b(a), b(d), b(e)].mean() for e in j] for d in j] for a in j]); v = w[np.ix_(j, j, j)]; m = (v > 0) & (o > 20) & (np.array([[[h[tuple(int(x[y] // 4) for y in (a, d, e))] for e in j] for d in j] for a in j]) == 0); r = np.corrcoef(v[m], o[m])[0, 1]
        res.append((f(p & (h == 0)) - f(~p & (h == 0)), max(map(abs, hot), default=0), np.percentile(q, 98), r, len(hot)))
    R = np.array(res); print(f"{len(R)} windows: papyrus over gaps {R[:, 0].min():.0f} greys, {R[:, 1].max():.0f} at most in {int(R[:, 4].sum())} unreadable places; normals off by {R[:, 2].max():.2f}; the wide look follows the window: r {R[:, 3].min():.2f} at least"); assert R[:, 0].min() > 60 and R[:, 1].max() < 45 and R[:, 2].max() < .12 and R[:, 3].min() > .45 and R[:, 4].sum() > 5 and kinds == {0, 1, 2, 3}
if c == "way":
    D, N, U = A[0], int(A[1]), int(A[2]); QA = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)); ax = set()
    def mat(x):
        M = np.zeros((x.shape[1], 3, 3))
        for j, (a, b) in enumerate(QA): M[:, a, b] = M[:, b, a] = (x[j] - 128) / 127
        return M
    for i in range(N):
        for k in range(U):
            t = np.fromfile(f"{D}/w{i:02d}.kt{k}.f32", "f4"); L = np.fromfile(f"{D}/w{i:02d}.klab{k}.f32", "f4").reshape(18, -1); s = L[11] > 200; assert s.mean() > .05, "nothing is asked"; Q, F = mat(L[5:11][:, s]), mat(L[12:18][:, s]); f = t[s] - np.floor(t[s] + .5)
            z = int(np.argmin([Q[:, a, a].mean() for a in range(3)])); ax.add(z); Z = np.zeros((3, 3)); Z[z, z] = 1; W = np.where((f < 0)[:, None, None], np.eye(3) - Q - Z, Z); e = abs(F - W).max((1, 2)); assert np.percentile(e, 99) < .1, ("way", i, k, np.percentile(e, [50, 99])); assert .2 < (f < 0).mean() < .8 and abs(f).min() > .04
    print(f"{N * U} windows, the axis along {len(ax)} of three: the fibres' way right"); assert len(ax) > 1
if c == "near":
    D0, D1, N, U = A[0], A[1], int(A[2]), int(A[3]); kinds = set(); share = []
    for i, s in product(range(N), range(U)):
        S = round(os.path.getsize(f"{D0}/w{i:02d}.ct.u8") ** (1 / 3)); H = S // 4; g = lambda d, k, t, sh: rd(d, i, s, k, t, sh); u, v = (g(d, "ct", "u1", (S,) * 3) for d in (D0, D1)); a, b = (g(d, "lab", "f4", (11,) + (H,) * 3) for d in (D0, D1)); p, q = (g(d, "pap", "f4", (H,) * 3) for d in (D0, D1))
        x = g(D1, "use", "f4", (-1,)); y = g(D0, "use", "f4", (-1,)); assert (x[:-5] == y[:-5]).all() and y[-2] > 1e5, "the other draws have moved"; C, R, other = x[-5:-2], x[-2], x[-1]; kinds.add(int(other)); assert (C >= R - .01).all() and (C <= S - R + .01).all() and R <= S / 2 + .01
        e = lambda z: np.clip(8 * (1 - sum(np.reshape((z - C[k]) / R, [-1 if j == k else 1 for j in range(3)]) ** 2 for k in range(3))), 0, 1); m = e(np.arange(S) // 2 * 2 + .5); k = e(np.arange(H) * 4 + 1.5) > .999; share.append(k.mean())
        assert (u[m == 1] == v[m == 1]).all() and k.any() and not k.all(), "changed within the ball"; o = v[m < .49]; assert (other and (o > 0).mean() > .5 and (o != u[m < .49]).mean() > .5) or (not other and not o.any()), ("beyond the ball", other)
        assert not b[[0, 3, 4]][:, ~k].any() and not q[~k].any(), "learnt from beyond the ball"; c1 = k & (b[3] > 0); assert (abs(a - b)[:, c1] < 1e-4).all() and (p[c1] == q[c1]).all() and c1.sum() > .98 * (k & (a[3] > 0)).sum(), "other labels within it"   # (a cell on the rim whose first voxel is gone does not count)
    print(f"{N * U} windows seen within a ball of {min(share):.2f} to {max(share):.2f} of their cells; beyond it nothing or another box"); assert kinds == {0, 1}
if c == "same":
    w = 0; F = sorted(os.listdir(A[0])); assert F == sorted(os.listdir(A[1])) and F
    for f in F:
        t = "u1" if f.endswith("u8") else "f4"; a, b = (np.fromfile(f"{d}/{f}", t).astype(float) for d in A); d = a - b; w = max(w, abs(d - np.round(np.median(d))).max())
    print(f"{len(F)} arrays, apart by {w:.4f} at most"); assert w < .02
if c == "turns":
    D, N, U = A[0], int(A[1]), int(A[2]); ways = set(); QA = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
    for i in range(N):
        S = round(os.path.getsize(f"{D}/w{i:02d}.kct0.u8") ** (1 / 3)); H = S // 4; G = []
        for k in range(U):
            g = lambda n, t, s: np.fromfile(f"{D}/w{i:02d}.{n}{k}.{'u8' if t == 'u1' else 'f32'}", t).reshape(s); W = g("kwide", "u1", (-1,)) if os.path.exists(f"{D}/w{i:02d}.kwide{k}.u8") else np.zeros(1, "u1"); w = round(W.size ** (1 / 3))
            G.append((g("kct", "u1", (S,) * 3), g("kt", "f4", (H,) * 3), g("klab", "f4", (11,) + (H,) * 3), W.reshape((w,) * 3), g("kdir", "f4", (-1,))))
        u0, t0, l0, w0, d0 = G[0]
        for k in range(1, U):
            u, t, l, w, d = G[k]; hit = [(pm, fl) for pm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)) for fl in product((1, -1), repeat=3) if (u0.transpose(pm)[tuple(slice(None, None, f) for f in fl)] == u).all()]
            assert len(hit) == 1, (i, k, hit); pm, fl = hit[0]; T = lambda x: x.transpose(pm)[tuple(slice(None, None, f) for f in fl)]; ways.add(hit[0]); assert (T(t0) == t).all() and (T(w0) == w).all() and all((T(l0[j]) == l[j]).all() for j in range(5)), "labels turned another way"
            for j, (a, b) in enumerate(QA):
                p, q = pm[a], pm[b]; v = T(l0[5 + QA.index((min(p, q), max(p, q)))]); s = fl[a] * fl[b]; assert (l[5 + j] == (v if s > 0 else 256 - np.maximum(v, 1))).all(), ("normals", i, k, j)
            e = np.array([d0[pm[a]] * fl[a] for a in range(3)]); al = e @ (.33, .56, .76); assert abs(e - d[:3]).max() < 1e-6 and (d[3] > 0) == (al < 0) and (d[4] > 0) == (al > 0), "the mean normal"
    print(f"{N * (U - 1)} turns on the card, {len(ways)} ways: scan, labels, normals and wide look alike"); assert len(ways) > 3
if c in ("coarse", "enlarged"):
    D = A[0]; NC, NF, UC, OC, OF = (60, 56, 64), (128, 112, 136), 8.64, (1.234567, -2.5, .1), (1.3, -2.431, .176); wave = lambda z, y, x: 128 + 40 * np.cos(z * 60) + 40 * np.sin(y * 50 + 1) + 40 * np.cos(x * 55 + 2)   # (mm; the shortest is 12 coarse voxels long)
    mm = lambda n, u, o: np.meshgrid(*[o[a] + (np.arange(n[a]) + .5) * u / 1e3 for a in range(3)], indexing="ij", sparse=True); empty = lambda z, y, x: (z < 1.4) & (y < -2.35) & (x < .3)
if c == "coarse":
    for d, n, u, o, C in (("coarse", NC, UC, OC, 2), ("fine", NF, 2.4, OF, 4)):
        os.makedirs(f"{D}/{d}", exist_ok=True); m = tuple(v // C for v in n); open(f"{D}/{d}/box.txt", "w", newline="\n").write(f"um {u}\norg {o[0]:.6f} {o[1]:.6f} {o[2]:.6f}\nn {n[0]} {n[1]} {n[2]}\nscroll t\nseed 1\n" + (f"cell {C}\n" if C != 2 else ""))
        y = mm(m, u * C, o)[1]; (np.clip(120 + 1200 * (y + 2.3), 0, 255) if C == 2 else np.full((1, m[1], 1), 130.)).astype("u1").repeat(m[0], 0).repeat(m[2], 2).tofile(f"{D}/{d}/see.u8")
    p = mm(NC, UC, OC); np.where(empty(*p), 0, np.rint(wave(*p))).astype("u1").tofile(f"{D}/coarse/ct.u8")
if c == "enlarged":
    v = np.fromfile(f"{D}/fine/ct.u8", "u1").reshape(NF).astype(float); p = mm(NF, 2.4, OF); w = wave(*p); far = lambda s: ~empty(p[0] - s, p[1] - s, p[2] - s); full = far(.03) & far(-.03); e = np.abs(v - w)[full]
    y = mm(tuple(k // 4 for k in NF), 9.6, OF)[1][0, :, 0]; s = np.fromfile(f"{D}/fine/see.u8", "u1").reshape([k // 4 for k in NF]).astype(float); t = np.minimum(130, np.clip(120 + 1200 * (y + 2.3), 0, 255))
    assert e.max() < 5 and e.mean() < 1.2, (e.max(), e.mean()); assert (v == 0).any() and abs((v == 0).mean() - empty(*p).mean()) < .01 and not (v[full] == 0).any(); assert np.abs(s - t[None, :, None]).max() < 12, np.abs(s - t[None, :, None]).max()
    assert "scan 8.64\n" in open(f"{D}/fine/box.txt").read(); print(f"enlarged: the picture lies right, off by {e.mean():.2f} of 255, {e.max():.1f} at most")
