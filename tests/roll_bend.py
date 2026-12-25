"""roll_bend.py IN.scr OUT.scr: a rolled scroll through a smooth warp that cannot make it cross: sheets lean, lie close and double back, as after pressing. Thickness and pressure follow the room left. For testing breakup"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
from look_scr import load
s = load(sys.argv[1]); x = s['x'].astype(np.float64); r = max(abs(v) for v in s['hi'][1:])
def bend(p):
    p = p.copy(); p[..., 2] += .35 * r * np.sin(p[..., 1] / r * 4.2); p[..., 0] += .35 * r * np.sin(p[..., 2] / r * 2.5); p[..., 1] += .15 * r * np.sin(p[..., 0] / r * 2 + p[..., 2] / r * 3); return p
n = np.cross(np.gradient(x, axis=0), np.gradient(x, axis=1)); n /= np.linalg.norm(n, axis=2, keepdims=True); y = bend(x)
m = np.cross(np.gradient(y, axis=0), np.gradient(y, axis=1)); m /= np.linalg.norm(m, axis=2, keepdims=True)
f = np.clip(abs(((bend(x + .05 * n) - y) * m).sum(2)) / .05, .05, 1.)   # how much of the room across the sheet is left
raw = bytearray(open(sys.argv[1], 'rb').read()); k = s['nu'] * s['nv']
raw[256:256 + 12 * k] = y.astype('<f4').tobytes(); raw[256 + 12 * k:256 + 16 * k] = (s['t'] * f).astype('<f4').tobytes(); raw[256 + 24 * k:256 + 28 * k] = np.maximum(0, 1 - f).astype('<f4').tobytes()
open(sys.argv[2], 'wb').write(raw); print('room left: least %.3f, mean %.3f' % (f.min(), f.mean()))
