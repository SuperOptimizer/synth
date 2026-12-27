"""axis_check.py: tools/axis.py finds the middle line of a spiral that leans and has holes; a box's text gets it once"""
import os, sys, tempfile, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import axis
step, pitch = .3, .21; u = np.arange(0, 700) * step; z = (np.arange(0, 80) + .5) * step; r = np.sqrt(1 + pitch * u / np.pi); th = 2 * np.pi * (r - 1) / pitch; T = np.repeat((th / (2 * np.pi))[:, None], len(z), 1).astype("f4")
lean = (.05, -.12); y0, x0 = 2., -3.; x = np.stack([np.repeat(z[None], len(u), 0), y0 + lean[0] * z + (r * np.sin(th))[:, None], x0 + lean[1] * z + (r * np.cos(th))[:, None]], 2).astype("f4"); x[3:16, ::7] = np.nan
s = dict(x=x, T=T, step=step); org, n, um = [9.6, -4.8, 4.8], [1088] * 3, 2.4; a = np.array(axis.line(s, org, n, um)); zz = np.array([org[0], org[0] + n[0] * um / 1e3])
want = np.ravel([[(y0 + lean[0] * q - org[1]) * 1e3 / um, (x0 + lean[1] * q - org[2]) * 1e3 / um] for q in zz]); off = abs(a - want).max(); assert off < 45, (a, want)   # (.1 mm: a turn of a spiral is no circle)
far = np.array(axis.line(s, [40, -4.8, 4.8], n, um)); assert np.all(np.isfinite(far)) and np.allclose(far[:2], far[2:])   # beyond the sheet: the nearest middle, upright
with tempfile.TemporaryDirectory() as d:
    p = d + "/box.txt"; open(p, "w").write("um 2.4\norg 9.6 -4.8 4.8\nn 1088 1088 1088\nscroll test\nseed 7\n"); axis.write(s, [d]); t = open(p).read(); axis.write(s, [d]); assert open(p).read() == t and t.count("axis ") == 1
    assert np.allclose([float(v) for v in t.split("axis ")[1].split()], a, atol=.06)
print(f"axis ok: {off:.1f} voxels off at most")
