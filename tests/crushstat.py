# crushstat.py IN.scr OUT.scr [--ok]: what pressing did to the sheet: area, edges, turns untouched, spacing, tilt. --ok: exit 1 unless area is within 2 %, no edge over 5 % longer, T the same
import sys, struct, numpy as np
def load(p):
    b = open(p, 'rb').read(); nu, nv = struct.unpack('<2q', b[16:32]); h, _, th = struct.unpack('<3d', b[40:64]); n = nu * nv
    f = lambda o, c: np.frombuffer(b, '<f4', c, o)
    return dict(nu=nu, nv=nv, h=h, th=th, x=f(256, 3*n).reshape(nu, nv, 3).astype('f8'), t=f(256+12*n, n).reshape(nu, nv), T=f(256+16*n, n).reshape(nu, nv), press=f(256+24*n, n).reshape(nu, nv), q=np.frombuffer(b, 'u1', n, 256+28*n).reshape(nu, nv))
a, b = load(sys.argv[1]), load(sys.argv[2]); h = a['h']
def area(s):
    x = s['x']; k = (s['q'][:-1, :-1] & 1) == 0; d = x[1:, 1:] - x[:-1, :-1]; w = lambda e: np.linalg.norm(np.cross(e, d), axis=-1) / 2
    return (w(x[1:, :-1] - x[:-1, :-1]) + w(x[:-1, 1:] - x[:-1, :-1])) * k
A, B = area(a), area(b); ok = True
print(f"area {B.sum() / A.sum():.5f} of before; quads 1/50/99 %: {np.percentile(B[A > 0] / h**2, [1, 50, 99]).round(3)}")
ok &= abs(B.sum() / A.sum() - 1) < .02
for nm, ax in (('along', 0), ('across', 1)):
    e = np.linalg.norm(np.diff(b['x'], axis=ax), axis=-1) / np.maximum(h, np.linalg.norm(np.diff(a['x'], axis=ax), axis=-1))
    m = (a['q'] & 1) == 0
    e = e[m[:-1] if ax == 0 else m[:, :-1]] if (a['q'] & 1).any() else e
    i = np.unravel_index(e.argmax(), e.shape) if e.ndim == 2 else e.argmax()
    print(f"edges {nm}: 0/.1/50/99.9/100 % {np.percentile(e, [0, .1, 50, 99.9, 100]).round(4)}, longest at {tuple(map(int, np.atleast_1d(i)))}"); ok &= e.max() < 1.05
same = np.array_equal(a['T'], b['T']) and np.array_equal(a['q'], b['q']) and a['x'].shape == b['x'].shape; ok &= same
n = np.cross(np.gradient(b['x'], axis=0), np.gradient(b['x'], axis=1)); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-30
tilt = np.degrees(np.arcsin(np.abs(n[..., 0]).clip(0, 1)))
print(f"turns and marks {'untouched' if same else 'CHANGED'}; thickness 1/50/99 % {np.percentile(b['t'] / a['t'], [1, 50, 99]).round(3)}; lean of the sheet, degrees, 50/90/99/100 %: {np.percentile(tilt, [50, 90, 99, 100]).round(1)}")
k = [np.abs((np.diff(b['x'], 2, axis=i) * n[(slice(1, -1), slice(None)) if i == 0 else (slice(None), slice(1, -1))]).sum(-1)) / h**2 for i in (0, 1)]
print(f"bending 1/mm, 50/90 %: round {np.percentile(k[0], [50, 90]).round(2)}, along the scroll {np.percentile(k[1], [50, 90]).round(2)}")
N = np.cross(b['x'][1:, :-1] - b['x'][:-1, :-1], b['x'][:-1, 1:] - b['x'][:-1, :-1]); N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-30
N[(b['q'][:-1, :-1] & 1) > 0] = np.nan
f = np.degrees(np.arccos(np.concatenate([(np.take(N, range(1, N.shape[i]), i) * np.take(N, range(N.shape[i] - 1), i)).sum(-1).ravel() for i in (0, 1)]).clip(-1, 1)))
f = f[np.isfinite(f)]
print(f"fold between neighbouring quads: over 60 degrees {100 * (f > 60).mean():.2f} %, over 90 {100 * (f > 90).mean():.3f} %, most {f.max():.0f}"); ok &= (f > 90).mean() < 2e-3
sys.exit(1 if '--ok' in sys.argv and not ok else 0)
