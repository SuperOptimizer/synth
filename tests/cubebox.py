"""cubebox.py OUT NZ NY NX PITCH CY CX SEED [WAVE [CELL [WIDE]]]: a box folder (docs/interfaces.md) of a plain wound sheet about the axis (CY, CX), voxels, its radius waved by WAVE voxels: the cube net's test needs no other program"""
import sys, os, numpy as np
o = sys.argv[1]; nz, ny, nx = map(int, sys.argv[2:5]); P, cy, cx = map(float, sys.argv[5:8]); seed = int(sys.argv[8]); A = float(sys.argv[9]) if len(sys.argv) > 9 else 0.; CE = int(sys.argv[10]) if len(sys.argv) > 10 else 2; W = int(sys.argv[11]) if len(sys.argv) > 11 else 0; rng = np.random.default_rng(seed); f = rng.uniform(0, 6.28, 4)
def field(z, y, x):   # T: turns from the core; a: the angle in turns, its step on the row left of the axis
    r = np.hypot(y - cy, x - cx) + A * np.sin(z / 41 + f[0]) * np.sin(y / 37 + f[1]) + A * np.sin(x / 53 + f[2] + z / 97); a = np.arctan2(y - cy, x - cx) / 2 / np.pi; return r / P, a
g = lambda n, s: np.meshgrid(*[np.arange(0, v, s, dtype=np.float32) + (s - 1) / 2 for v in n], indexing="ij"); n = (nz, ny, nx)
z, y, x = g(n, 1); r, a = field(z, y, x); u = r - a; d = abs(u - np.rint(u)); ct = 150 * np.clip((.3 - d) * P + .5, 0, 1) + 40 + 14 * rng.normal(size=n).astype("f4"); ct[np.hypot(y - cy, x - cx) < 1.5 * P] = 40
os.makedirs(o, exist_ok=True); w = lambda k, v, t: np.ascontiguousarray(v).astype(t).tofile(f"{o}/{k}"); w("ct.u8", np.clip(ct, 1, 255), "u1")
z, y, x = g(n, CE); r, a = field(z, y, x); ph = r - a; core = np.hypot(y - cy, x - cx) < 1.5 * P; ph[core] = np.nan; d = ph - np.rint(ph); pap = abs(d) < .3
gr = np.stack(np.gradient(r)); gr /= np.linalg.norm(gr, axis=0); w("ph.f32", ph, "f4"); w("T.f32", ph + a, "f4"); w("n.i8", np.rint(127 * np.moveaxis(gr, 0, -1)), "i1"); w("m.u8", pap, "u1"); w("see.u8", np.full(ph.shape, 255), "u1")
w("w.f32", np.where(pap, d / .6, np.nan), "f4"); w("uv.f32", np.where(pap, np.stack([np.pi * P * (np.rint(ph) + a) ** 2, z]), np.nan).transpose(1, 2, 3, 0) * 9.6e-3, "f4")   # mm along the sheet and up it
open(f"{o}/box.txt", "w", newline="\n").write(f"um 9.6\norg 0 0 0\nn {nz} {ny} {nx}\nscroll test-spiral\nseed {seed}\n")
if CE != 2: open(f"{o}/box.txt", "a", newline="\n").write(f"cell {CE}\n")
if W:   # the wide look: W^3 voxels of 8 of the box's, the same scroll about the box's middle; no noise
    z, y, x = np.meshgrid(*[(v - 1) / 2 + 8 * (np.arange(W, dtype=np.float32) - (W - 1) / 2) for v in n], indexing="ij"); r, a = field(z, y, x); u = r - a; w("wide.u8", np.clip(150 * np.clip((.3 - abs(u - np.rint(u))) * P / 8 + .5, 0, 1) + 40, 1, 255), "u1"); open(f"{o}/box.txt", "a", newline="\n").write(f"wide {W}\n")
