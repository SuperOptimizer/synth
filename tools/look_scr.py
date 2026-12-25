"""look_scr: pictures of a .scr: cross-sections (one height), side cuts (one x), the outside and the flat sheet's marks.

    look_scr.py IN.scr OUT.png [--z MM ..] [--x MM ..] [--size PIXELS] [--box CY,CX,HALF] [--flat]

Sheets are drawn in their true thickness (grey: shade by turn; parted layers with their gap; red: crushed; green: fused; blue: flakes); missing papyrus is left out."""
import argparse, os, struct
import numpy as np
try: from PIL import Image, ImageDraw
except ImportError: pass   # load() needs only numpy

MISSING, CUTU, CUTV, FLAKE, FIN, FOUT, CRUSHED = 1, 2, 4, 8, 16, 32, 64

def load(p):
    with open(p, 'rb') as f:
        h = f.read(256)
        assert h[:7] == b'synscr1', 'not a .scr'
        ver, nu, nv, seed = struct.unpack('<qqqQ', h[8:40]); step, hand, thick = struct.unpack('<ddd', h[40:64])
        n = nu * nv; r = lambda t, c, s: np.fromfile(f, t, c).reshape(s)
        s = dict(nu=nu, nv=nv, seed=seed, step=step, hand=hand, thick=thick, lo=struct.unpack('<ddd', h[64:88]), hi=struct.unpack('<ddd', h[88:112]), name=h[112:176].split(b'\0')[0].decode())
        s['x'] = r('<f4', 3 * n, (nu, nv, 3)); s['t'] = r('<f4', n, (nu, nv)); s['T'] = r('<f4', n, (nu, nv)); s['ply'] = r('<f4', n, (nu, nv)); s['press'] = r('<f4', n, (nu, nv)); s['q'] = r('u1', n, (nu, nv))
    return s

def cut(s, axis, at):
    """the plane x[axis] = at through every triangle: segments [m, 2 ends, 3], and for each end its u, v index (float), and the quad"""
    x = s['x']; a = x[..., axis] - at + 1e-6
    out = []
    c = [(0, 0), (1, 0), (1, 1), (0, 1)]
    g = a > 0
    g4 = g[:-1, :-1].astype('u1') + g[1:, :-1] + g[1:, 1:] + g[:-1, 1:]
    qi, qj = np.nonzero((g4 > 0) & (g4 < 4))
    for tri in ((0, 1, 2), (0, 2, 3)):
        P = [(qi + c[k][0], qj + c[k][1]) for k in tri]; A = [a[p] for p in P]
        ends = []; hit = []
        for e, f in ((0, 1), (1, 2), (2, 0)):
            h = (A[e] > 0) != (A[f] > 0); w = np.where(h, A[e] / np.where(h, A[e] - A[f], 1), 0)[:, None]
            ends.append(np.concatenate([x[P[e]] * (1 - w) + x[P[f]] * w, P[e][0][:, None] * (1 - w) + P[f][0][:, None] * w, P[e][1][:, None] * (1 - w) + P[f][1][:, None] * w], 1)); hit.append(h)
        for k in range(3):
            m = hit[k] & hit[(k + 1) % 3]
            if m.any(): out.append(np.concatenate([ends[k][m], ends[(k + 1) % 3][m], qi[m, None], qj[m, None]], 1))
    return np.concatenate(out) if out else np.zeros((0, 12))

def normals(s, i, j):
    x = s['x']; i1 = np.minimum(i + 1, s['nu'] - 1); j1 = np.minimum(j + 1, s['nv'] - 1)
    n = np.cross((x[i1, j] - x[i1 - 1, j])[:, ::-1], (x[i, j1] - x[i, j1 - 1])[:, ::-1])[:, ::-1] * s['hand']
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)

def draw(s, axis, at, size, box):
    g = cut(s, axis, at); keep = [d for d in range(3) if d != axis]
    lo = np.array(s['lo'])[keep] - 1; hi = np.array(s['hi'])[keep] + 1
    if box: lo = np.array(box[:2]) - box[2]; hi = np.array(box[:2]) + box[2]
    sc = size / max(hi - lo) * 2
    im = Image.new('RGB', tuple(int(v) for v in ((hi - lo) * sc)[::-1]), (12, 12, 16)); d = ImageDraw.Draw(im)
    if len(g):
        i, j = g[:, 10].astype(int), g[:, 11].astype(int); q = s['q'][i, j]; m = (q & MISSING) == 0
        g, i, j, q = g[m], i[m], j[m], q[m]; n = normals(s, i, j)[:, keep]
        nl = np.maximum(np.linalg.norm(n, axis=1, keepdims=True), .15); n = n / nl / nl * nl   # the cut through a leaning sheet is wider
        t = s['t'][i, j]; p = s['ply'][i, j]; T = s['T'][i, j]
        a, b = g[:, [keep[0], keep[1]]], g[:, [5 + keep[0], 5 + keep[1]]]
        w = 1 / nl[:, 0]
        for lo_, hi_, tone in ((-(t + p) / 2, -p / 2, 0), (p / 2, (t + p) / 2, 25)):
            A = np.stack([a + n * (lo_ * w)[:, None], b + n * (lo_ * w)[:, None], b + n * (hi_ * w)[:, None], a + n * (hi_ * w)[:, None]], 1)
            A = ((A - lo) * sc)[:, :, ::-1]
            for k in range(len(A)):
                v = 110 + int(60 * (int(T[k]) % 2)) + tone; f = q[k]
                col = (90, 140, 255) if f & FLAKE else (v, v - 90, v - 90) if f & CRUSHED else (v - 70, v, v - 70) if f & (FIN | FOUT) else (v, v - 8, v - 20)
                d.polygon([tuple(z) for z in A[k]], fill=col)
    return im.resize((im.width // 2, im.height // 2), Image.LANCZOS)

def flat(s, size):
    """the marks on the sheet, cut into rows of 500 mm"""
    q = s['q'][:-1, :-1]; k = max(1, int(round(500 / s['step'] / size))); w = size * k
    im = np.full(q.shape + (3,), 170, 'u1'); im[(q & CRUSHED) > 0] = (200, 110, 90); im[(q & (FIN | FOUT)) > 0] = (90, 170, 90); im[(q & (CUTU | CUTV)) > 0] = (20, 20, 20); im[s['ply'][:-1, :-1] > 0] = (190, 190, 90); im[(q & FLAKE) > 0] = (90, 140, 255); im[(q & MISSING) > 0] = (0, 0, 0)
    rows = [np.pad(im[a:a + w], ((0, max(0, a + w - len(im))), (0, 3 * k), (0, 0)), constant_values=255) for a in range(0, len(im), w)][:12]
    a = np.concatenate(rows, 1)
    return Image.fromarray(a.transpose(1, 0, 2)).resize((a.shape[0] // k, a.shape[1] // k), Image.BOX)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('scr'); ap.add_argument('out'); ap.add_argument('--z', type=float, nargs='*', default=None); ap.add_argument('--x', type=float, nargs='*', default=None)
    ap.add_argument('--size', type=int, default=900); ap.add_argument('--box'); ap.add_argument('--flat', action='store_true'); o = ap.parse_args()
    s = load(o.scr); box = [float(v) for v in o.box.split(',')] if o.box else None
    if o.z is None and o.x is None and not o.flat: o.z = [(s['lo'][0] + s['hi'][0]) / 2]; o.x = [(s['lo'][2] + s['hi'][2]) / 2]
    ims = [draw(s, 0, z, o.size, box) for z in o.z or []] + [draw(s, 2, x, o.size, box) for x in o.x or []]
    if o.flat: ims.append(flat(s, o.size))
    W = Image.new('RGB', (sum(i.width + 6 for i in ims), max(i.height for i in ims)), (255, 255, 255)); x = 0
    for i in ims: W.paste(i, (x, 0)); x += i.width + 6
    W.save(o.out); print(o.out, W.size)
