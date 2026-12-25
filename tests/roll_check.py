"""roll_check.py FILE.scr [--exact] [--broken]: what roll and breakup promise, measured on the points by code of its own. Exit 1 if anything fails.

--exact: every edge against every triangle near it (small scrolls: a million points take minutes). --broken: after breakup: only the exact test, on what papyrus is left."""
import os, sys
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
from look_scr import load

s = load(sys.argv[1]); x = s['x'].astype(np.float64); T = s['T'].astype(np.float64); nu, nv, st = s['nu'], s['nv'], s['step']; bad = []
def say(k, v, ok):
    print(f'{k} {v:.6g} {"ok" if ok else "FAILED"}')
    if not ok: bad.append(k)

def exact(x, q):
    """edges through triangles, both of papyrus that is there; those that share a point with the triangle or lie in its plane are left out"""
    ok = (q[:-1, :-1] & 1) == 0; idx = np.arange(nu * nv).reshape(nu, nv); a, b, c, d = (idx[:-1, :-1][ok], idx[1:, :-1][ok], idx[1:, 1:][ok], idx[:-1, 1:][ok])
    tri = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]); P = x.reshape(-1, 3)
    e = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1), axis=0)
    mt = P[tri].mean(1); me = P[e].mean(1); rt = np.linalg.norm(P[tri] - mt[:, None], axis=2).max(); re = np.linalg.norm(P[e[:, 0]] - P[e[:, 1]], axis=1).max() / 2
    kt = cKDTree(mt); n = 0
    for k in range(0, len(e), 50000):
        near = kt.query_ball_point(me[k:k + 50000], rt + re + 1e-9, workers=6)
        cnt = np.array([len(v) for v in near]); ei = np.repeat(np.arange(k, k + len(near)), cnt); ti = np.concatenate([np.asarray(v, int) for v in near if v])
        m = (tri[ti][:, :, None] != e[ei][:, None, :]).all((1, 2)); ei, ti = ei[m], ti[m]
        o, d_ = P[e[ei, 0]], P[e[ei, 1]] - P[e[ei, 0]]; v0 = P[tri[ti, 0]]; e1 = P[tri[ti, 1]] - v0; e2 = P[tri[ti, 2]] - v0
        h = np.cross(d_, e2); de = (e1 * h).sum(1); flat = abs(de) < 1e-6 * np.linalg.norm(d_, axis=1) * np.linalg.norm(np.cross(e1, e2), axis=1); de = np.where(flat, 1, de); w = o - v0; u = (w * h).sum(1) / de; g = np.cross(w, e1); v = (d_ * g).sum(1) / de; t = (e2 * g).sum(1) / de
        n += int((~flat & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1)).sum())
    return n

if '--exact' in sys.argv: n = exact(x, s['q']); say('crossings', n, n == 0)
if '--broken' not in sys.argv:
    du = np.linalg.norm(np.diff(x, axis=0), axis=2) / st - 1; dv = np.linalg.norm(np.diff(x, axis=1), axis=2) / st - 1
    say('length_err', du.mean(), abs(du.mean()) < 1e-3); say('worst_row_length_err', abs(du.mean(0)).max(), abs(du.mean(0)).max() < 1e-3)
    say('height_err', dv.mean(), abs(dv.mean()) < 1e-3); say('worst_edge', max(abs(du).max(), abs(dv).max()), max(abs(du).max(), abs(dv).max()) < .01)
    p, r, q = x[1:, :-1] - x[:-1, :-1], x[1:, 1:] - x[:-1, :-1], x[:-1, 1:] - x[:-1, :-1]
    ar = (np.linalg.norm(np.cross(p, r), axis=2) + np.linalg.norm(np.cross(r, q), axis=2)).sum() / 2 / ((nu - 1) * (nv - 1) * st * st) - 1; say('area_err', ar, abs(ar) < 1e-3)
    # the angle really wound, about the middle of the first turn at each height, against T
    one = int(np.searchsorted(T[:, nv // 2], 1.)); cen = x[:one].mean(0)[None, :, 1:]; a = np.unwrap(np.arctan2(x[..., 1] - cen[..., 0], x[..., 2] - cen[..., 1]), axis=0) / (2 * np.pi) * s['hand']
    w = (a - T); w -= w[:one].mean(0); say('T_against_angle', abs(w).max(), abs(w).max() < .25); say('T_rises', np.diff(T, axis=0).min(), np.diff(T, axis=0).min() > 0); say('T_starts', abs(T[0]).max(), abs(T[0]).max() == 0)
    # each point against the place one turn on, at the same height: how much room there is between the two sheets' faces
    n = np.cross(np.gradient(x, axis=0)[..., ::-1], np.gradient(x, axis=1)[..., ::-1])[..., ::-1] * s['hand']; n /= np.linalg.norm(n, axis=2, keepdims=True)
    rng = np.random.default_rng(0); room, rise = [], []; js = rng.choice(nv, min(nv, 40), False); z0 = x[0, :, 0]
    for j in js:
        i = np.nonzero(T[:, j] < T[-1, :].min() - 1.05)[0]
        if len(i) == 0: continue
        i = i[::max(1, len(i) // 4000)]; f = np.interp(T[i, j] + 1, T[:, j], np.arange(nu)); k = np.clip(f.astype(int), 0, nu - 2); f -= k
        jj = j - (x[k, j, 0] * (1 - f) + x[k + 1, j, 0] * f - x[i, j, 0]) / st   # the row that has slipped to this height
        m = (jj >= 0) & (jj <= nv - 1.001); i, f, k, jj = i[m], f[m], k[m], jj[m]; f = f + k; c = jj.astype(int); g = jj - c
        A = lambda F: sum(wa * wb * F[k + a_, c + b_].T for a_, wa in ((0, 1 - (f - k)), (1, f - k)) for b_, wb in ((0, 1 - g), (1, g))).T
        d = A(x) - x[i, j]; room.append((d * n[i, j]).sum(1) - (A(s['t']) + s['t'][i, j]) / 2); rise.append(A(T) - T[i, j])
    room = np.concatenate(room); rise = np.concatenate(rise)
    say('verso_faces_out', (n[:, :, 1:] * (x[..., 1:] - cen)).sum(2).min(), ((n[:, :, 1:] * (x[..., 1:] - cen)).sum(2) > 0).mean() > .999)
    say('T_step_between_turns', rise.mean(), abs(rise - 1).max() < .06)
    print('air between faces, mm: least %.4f, 1 %% %.4f, half %.4f, 99 %% %.4f; less than none at %.4f %%' % (room.min(), *np.percentile(room, (1, 50, 99)), 100 * (room < 0).mean()))
    say('faces_overlap_worst', room.min(), room.min() > -.012); say('faces_overlap_share', (room < 0).mean(), (room < 0).mean() < .002)
sys.exit(bool(bad))
