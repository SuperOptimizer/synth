"""newscan_check.py DIR: tools/newscan.py on a made-up scan and its "new reconstruction", moved by a known shift and stretched a little, sharper and with other noise; nothing is fetched. A box from another place has to be refused"""
import os, sys, numpy as np
from scipy import ndimage as nd
sys.path.insert(0, "tools"); import newscan as N, realbox as R
O = sys.argv[1]; g = np.random.default_rng(1); S = (420, 330, 330); w = nd.gaussian_filter(g.normal(0, 1, S).astype("f4"), 1.2); w = 110 + 30 * w / w.std(); w += 25 * np.sin(np.arange(S[0])[:, None, None] / 9 + np.arange(S[1])[None, :, None] / 14)
sh, sl = np.array([21.3, -4.6, 2.2]), .002; G = np.meshgrid(*[np.arange(n, dtype="f4") for n in S], indexing="ij", sparse=True); at = np.array([110, 70, 80]); n = (160,) * 3; mid = at + 79.5
# new = old + sh + sl (z - mid) along z: so the new scan's voxel p shows the old one's q
q = [(G[0] - sh[0] + sl * mid[0]) / (1 + sl), G[1] - sh[1], G[2] - sh[2]]; new = nd.map_coordinates(w, np.stack(np.broadcast_arrays(*q)), order=3, mode="nearest"); u8 = lambda v, s: (v + g.normal(0, s, v.shape)).clip(1, 255).astype("u1"); new = u8(new, 4); old = u8(nd.gaussian_filter(w, .5), 4)
def fetch(z, lv, o, m, out):
    f = 2 ** lv; v = new if lv == 0 else new[:S[0] // f * f, :S[1] // f * f, :S[2] // f * f].reshape(S[0] // f, f, S[1] // f, f, S[2] // f, f).mean((1, 3, 5)); r = np.zeros(m, v.dtype); a = [(max(p, 0), min(p + k, s)) for p, k, s in zip(o, m, v.shape)]; r[tuple(slice(x - p, y - p) for (x, y), p in zip(a, o))] = v[tuple(slice(x, y) for x, y in a)]; os.makedirs(out, exist_ok=True); return r
N.fetch = fetch; R.table = lambda f: [dict(scroll="P", volume="NEW-9.0um", note="new of OLD: x")]
def box(d, v): os.makedirs(d, exist_ok=True); v.tofile(d + "/ct.u8"); open(d + "/box.txt", "w").write(f"um 9.0\nn 160 160 160\nreal P/OLD-9.0um level 0\nat {' '.join(map(str, at))}\n"); p = at + g.uniform(0, 159, (50, 3)); np.savez(d + "/fib.npz", pts=p, off=np.arange(2)); return p
c = tuple(slice(a, a + 160) for a in at); p = box(O + "/a", old[c]); C, r, k, e = N.again(O + "/a", O + "/new/a", 16)
f = np.load(O + "/new/a/fib.npz"); b = {l.split()[0]: l.split()[1:] for l in open(O + "/new/a/box.txt")}; a2 = np.array([int(v) for v in b["at"]]); want = p + sh; want[:, 0] += sl * (p[:, 0] - mid[0]); off = np.abs(f["pts"] - want).max(); same = np.array_equal(np.fromfile(O + "/new/a/ct.u8", "u1").reshape(n), new[tuple(slice(v, v + 160) for v in a2)])
print(f"  shift found {C.round(2)}, made {sh}; points along fibres within {off:.2f} voxels, likeness {r:.2f}, {k} of 27 pieces; cut at whole voxels: {same}"); assert np.abs(C - sh).max() < .1 and off < .2 and same and np.abs(a2 - at - sh).max() < .6
box(O + "/b", old[::-1, ::-1][c])
try: N.again(O + "/b", O + "/new/b", 16); sys.exit("  a box from elsewhere was taken")
except ValueError as x: print("  a box from elsewhere is refused:", x)
