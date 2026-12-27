"""onfield.py: a scroll file whose sheets lie where a field of turns has them, so that render can draw our papyrus on the shape of a real place.
python onfield.py CUBES.tsv OUT.scr OUT.tsv [--ph DIR] [--step .1] [--thick .111] [--fill .86] [--smooth 1] [--apart 3]
CUBES.tsv, a line each: NAME FIELD UM MIDDLE SIGN [FILLED]. FIELD: a net's tile, 96^3 numbers <i2 of 1/2048 turn, value i at voxel 2 i + .5 of the picture (192^3 voxels of UM um); MIDDLE: where in the field's own turn a sheet's middle lies;
SIGN: 1 if the field grows outwards, else -1; FILLED: 96^3 bytes, 0 .. 255: how much of a turn is papyrus there, as the cube's own picture has it.
Each cube's field, smoothed by SMOOTH of its voxels and carried on past the cube, is cut at every whole turn: one surface a sheet, as a height over a plane across the mean way outwards, points STEP mm apart, the same
grid for all sheets of a cube. Heights over one point of the plane come in the order of the turns, so no two sheets cross. Where the field falls back along a ray, or a sheet leans over 60 degrees, there is none (SQ_MISSING); so a cube with a fold through its middle is lost.
A sheet is FILL of its turn thick there, THICK mm at most; with FILLED it is so much of its turn, .15 to .96, up to .3 mm. The cubes lie APART mm from each other along z. OUT.tsv: NAME, the cube's corner for render (z,y,x mm), sheets, share of the sheets' points in the cube that are missing.
--ph: writes DIR/NAME/ph.f32, 96^3, the turns it was cut from (whole on a sheet's middle, outwards), NaN where the nearest sheet is missing."""
import argparse, os
import numpy as np
from scipy import ndimage as nd
H = np.dtype([("magic", "S8"), ("version", "<i8"), ("nu", "<i8"), ("nv", "<i8"), ("seed", "<u8"), ("step", "<f8"), ("hand", "<f8"), ("thick", "<f8"), ("lo", "<f8", 3), ("hi", "<f8", 3), ("name", "S64"), ("pad", "S80")])
PAD, EDGE = 9, 14   # how far past the cube: the field, in its voxels; the sheets, in the picture's


def field(path, middle, sign, smooth):   # carried on evenly past the cube
    V = np.fromfile(path, np.uint8)[:2 * 96 ** 3].view("<i2").reshape(96, 96, 96) / 2048.
    return np.pad(sign * (nd.gaussian_filter(V, smooth) - middle), PAD, mode="reflect", reflect_type="odd")


def sheets(V, um, step, fill, thick, filled=None):   # turns k, places X [k, s, z, 3] in the picture's voxels, thickness mm, bad, and the field's voxels whose sheet is there
    G = np.gradient(V); at = lambda F, p: nd.map_coordinates(F, (p / 2 - .25 + PAD).reshape(-1, 3).T, order=1, mode="nearest").reshape(p.shape[:-1])
    D = np.stack([g[PAD:-PAD:2, PAD:-PAD:2, PAD:-PAD:2].ravel() for g in G], 1); m = np.linalg.eigh(D.T @ D)[1][:, 2]; m *= np.sign((D @ m).sum())   # the sheets' main way across, towards more turns
    f = np.array([1., 0, 0]) - m[0] * m; f = f / np.linalg.norm(f) if np.linalg.norm(f) > .2 else np.cross(m, [0, 0, 1.]) / np.hypot(m[0], m[1]); e = np.cross(f, m)   # e x f = m; f as near to z as may be
    d = step * 1000 / um; far = lambda a: abs(a).sum() * (96 + EDGE); nz, ns = (int(np.ceil(2 * far(a) / d)) + 1 for a in (f, e)); h = np.arange(-far(m), far(m) + .25, .5); z, s = ((np.arange(n) - (n - 1) / 2) * d for n in (nz, ns))
    base = 96 + s[:, None, None] * e + z[None, :, None] * f; P = base[:, :, None] + h[:, None] * m; W = at(V, P); W[((P < -EDGE - 1) | (P > 192 + EDGE + 1)).any(-1)] = np.nan
    ks = np.arange(np.floor(np.nanmin(W)), np.ceil(np.nanmax(W)) + 1); a, b = W[:, :, :-1], W[:, :, 1:]; X, T, B = [], [], []
    for k in ks:
        up = (a < k) & (b >= k); i = up.argmax(2)[..., None]; lo, hi = np.take_along_axis(a, i, 2)[..., 0], np.take_along_axis(b, i, 2)[..., 0]; bad = (up.sum(2) != 1) | ((a >= k) & (b < k)).any(2)
        x = base + (h[i[..., 0]] + .5 * np.where(bad, 0, (k - lo) / np.where(hi > lo, hi - lo, 1)))[..., None] * m; g = np.stack([at(q, x) for q in G]); l = np.sqrt((g ** 2).sum(0)); bad |= (g * m[:, None, None]).sum(0) < .5 * l
        high = 2 / np.maximum(l, 1e-3) * um * 1e-3; X.append(x); T.append(np.minimum(fill * high, thick) if filled is None else np.minimum(high * nd.map_coordinates(filled, (x / 2 - .25).reshape(-1, 3).T, order=1, mode="nearest").reshape(l.shape).clip(.15, .96), .3)); B.append(bad)
    X, T, B = map(np.array, (X, T, B)); c = np.stack(np.meshgrid(*[np.arange(96) * 2 + .5] * 3, indexing="ij"), -1); v = V[PAD:-PAD, PAD:-PAD, PAD:-PAD]; near = lambda q, n: np.clip(np.rint(q / d + (n - 1) / 2).astype(int), 0, n - 1)
    k = np.clip(np.rint(v).astype(int) - int(ks[0]), 0, len(ks) - 1); there = ~B[k, near((c - 96) @ e, ns), near((c - 96) @ f, nz)]
    return ks, X, T, B, np.where(there, v, np.nan).astype("<f4")


def main():
    A = argparse.ArgumentParser(); A.add_argument("cubes"); A.add_argument("out"); A.add_argument("tsv"); A.add_argument("--ph")
    for k, v in (("step", .1), ("thick", .111), ("fill", .86), ("smooth", 1.), ("apart", 3.)): A.add_argument("--" + k, type=float, default=v)
    a = A.parse_args(); rows, head = [], ["name\tcorner\tsheets\tmissing"]; nv = 0
    for c, l in enumerate(open(a.cubes)):
        name, path, um, mid, sign, *so = l.split(); um = float(um); so = np.fromfile(so[0], "u1").reshape(96, 96, 96) / 255. if so else None; ks, X, t, bad, ph = sheets(field(path, float(mid), int(sign), a.smooth), um, a.step, a.fill, a.thick, so); org = np.array([c * a.apart, 0., 0.]); inside = ((X > 0) & (X < 192)).all(-1)
        keep = [i for i in range(len(ks)) if (~bad[i]).sum() > 60]; nv = max(nv, X.shape[2])
        for i in keep: rows.append((org + (X[i] + .5) * um * 1e-3, t[i], 40 + ks[i], bad[i]))
        head.append(f"{name}\t{org[0]:.4f},{org[1]:.4f},{org[2]:.4f}\t{len(keep)}\t{np.isnan(ph).mean():.4f}"); print(head[-1].replace("\t", "  "), flush=True)
        if a.ph: os.makedirs(f"{a.ph}/{name}", exist_ok=True); ph.tofile(f"{a.ph}/{name}/ph.f32")
    nu = sum(r[0].shape[0] + 1 for r in rows); X = np.zeros((nu, nv, 3), "<f4"); t = np.full((nu, nv), a.thick, "<f4"); T = np.zeros((nu, nv), "<f4"); q = np.ones((nu, nv), "u1"); i = 0
    for x, th, k, bad in rows:   # a sheet's own run of u, and a row of nothing after it
        n, m = bad.shape; X[i:i + n, :m] = x; X[i + n, :m] = x[-1]; X[i:i + n + 1, m:] = X[i:i + n + 1, m - 1:m]; t[i:i + n, :m] = th; T[i:i + n + 1] = k
        q[i:i + n - 1, :m - 1] = bad[:-1, :-1] | bad[1:, :-1] | bad[:-1, 1:] | bad[1:, 1:]; i += n + 1
    h = np.zeros(1, H); h["magic"], h["version"], h["nu"], h["nv"], h["seed"], h["step"], h["hand"], h["thick"], h["name"] = b"synscr1", 1, nu, nv, 7, a.step, -1, a.thick, b"onfield"; h["lo"], h["hi"] = X.reshape(-1, 3).min(0), X.reshape(-1, 3).max(0); zero = np.zeros((nu, nv), "<f4")
    with open(a.out, "wb") as f:
        for v in (h, X, t, T, zero, zero, q): f.write(v.tobytes())
    open(a.tsv, "w", newline="\n").write("\n".join(head) + "\n"); print(f"{nu} x {nv} points, {len(rows)} sheets")


if __name__ == "__main__": main()
