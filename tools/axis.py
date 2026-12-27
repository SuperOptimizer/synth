"""axis.py SCROLL.scr BOX ..     writes a roll's middle line into its boxes' box.txt: `axis Y0 X0 Y1 X1`, voxels of the picture, in the box's first plane and in the one past its last; mostly outside the box

For nets that may be told which way is outwards. The line is a straight one through the middles of the innermost turn, height by height, over the box's height and .5 mm more on each side: a rolled scroll's middle wanders by
millimetres over its length, but little over a box of 2.6 mm. Where the innermost turn is gone at that height, the innermost that is there stands in. A box that has the line already keeps it."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from boxes import lines
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from look_scr import load

def line(s, org, n, um):
    """-> y0 x0 y1 x1, voxels from the box's corner"""
    x, T = s["x"], s["T"]; h = n[0] * um / 1e3; mid = org[0] + h / 2; rows = np.isfinite(x[..., 0]) & np.isfinite(T)
    for more in (.5, 1, 2, 4, 8, 16, 1e9):
        near = rows & (abs(x[..., 0] - mid) < h / 2 + more)
        if near.any():
            m = near & (T < T[near].min() + 1); z = np.floor(x[..., 0][m] / s["step"]); k, c = np.unique(z, return_counts=True); k = k[c > .5 * c.max()]   # a middle for each height at which most of the turn is there
            if len(k) >= 4: break
    else: raise SystemExit("axis.py: no sheet")
    c = np.array([x[m][z == i].mean(0) for i in k]); f = np.linalg.lstsq(np.stack([np.ones(len(c)), c[:, 0] - mid], 1), c[:, 1:], rcond=None)[0]
    if more > .5: f[1] = 0   # far from the box a slope says nothing about it
    at = lambda z: (f[0] + f[1] * z - np.array(org[1:])) * 1e3 / um
    return [*at(-h / 2), *at(h / 2)]

def write(s, boxes):
    for d in boxes:
        p = os.path.join(d, "box.txt"); t = "".join(lines(d)); L = {l.split()[0]: l.split()[1:] for l in t.split("\n") if l.split()}
        if "axis" in L: continue
        a = line(s, [float(v) for v in L["org"]], [int(v) for v in L["n"]], float(L["um"][0]))
        with open(p, "w", newline="\n") as f: f.write(t.rstrip("\n") + "\naxis " + " ".join(f"{v:.1f}" for v in a) + "\n")

if __name__ == "__main__":
    if len(sys.argv) < 3: raise SystemExit(__doc__)
    write(load(sys.argv[1]), sys.argv[2:])
