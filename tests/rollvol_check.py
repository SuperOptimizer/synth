"""rollvol_check.py VOLUME BOXES HAND: of a perfect spiral r = 1 + .21 T mm about the origin (tests/mkscr.c)"""
import json, os, sys
import numpy as np
try: from compression.zstd import decompress
except ImportError: import zstandard; decompress = lambda b: zstandard.ZstdDecompressor().decompress(b, 1 << 26)
d, boxes, hand = sys.argv[1], open(sys.argv[2]).read().split(), int(sys.argv[3]); B = [{l.split()[0]: l.split()[1:] for l in open(b + "/box.txt") if l.strip()} for b in boxes]; lo = np.min([[float(v) for v in b["org"]] for b in B], 0); um = float(B[0]["um"][0]) / 1e3
L = np.loadtxt(d + "/line.txt"); off = np.abs(L[:, 1:] * um + lo[1:]).max(); ok = off < .05; print(f"middle line off by {off * 1e3:.0f} um at most")
n = e = air = bad = 0; worst = 0.; kinds = np.zeros(8, int)
for f in sorted(os.listdir(d + "/wind.d")):
    if f[0] != "z": continue
    b = open(f"{d}/wind.d/{f}", "rb").read(); h = np.frombuffer(b, "<i8", 8); cy, cx = -(-h[2] // 64), -(-h[3] // 64); E = np.r_[0, np.frombuffer(b, "<i8", cy * cx, 64)]; b = b[64 + 8 * cy * cx:]
    for c in range(cy * cx):
        if E[c + 1] == E[c]: continue
        r = decompress(b[E[c]:E[c + 1]]); M = 64 ** 3; q = np.frombuffer(r, "u1", 3 * M, 4); s = (q[:M].astype("u2") | q[M:2 * M].astype("u2") << 8).view("i2").astype("i8").reshape(64, 64, 64); k = q[2 * M:].reshape(64, 64, 64)
        s[0, 0, 0] = np.frombuffer(r, "<i4", 1)[0]; s[:, 0, 0] = np.cumsum(s[:, 0, 0]); s[:, :, 0] = np.cumsum(s[:, :, 0], 1); W = np.cumsum(s, 2) / 256
        z, y, x = np.indices(W.shape); Y = lo[1] + ((c // cx * 64 + y) * 2 + 1) * um; X = lo[2] + ((c % cx * 64 + x) * 2 + 1) * um; want = (np.hypot(Y, X) - 1) / .21
        kinds += np.bincount(k.ravel() & 7, minlength=8); p = k == 1; g = np.abs(W - want)[p]; n += p.sum(); e += (g > .06).sum(); worst = max(worst, g.max() if g.size else 0); q = (k == 2) & (want > .6) & (want < 2.4); air += q.sum(); bad += (np.abs(W - want)[q] > .15).sum()
ok &= n > 3e4 and e == 0 and bad < 2e-3 * air; print(f"{n} cells of papyrus, {e} of them over .06 of a turn off, the worst {worst:.3f}; {air} cells of air between sheets, {bad} over .15 off; kinds {kinds.tolist()}")
Z = json.load(open(d + "/ct/.zarray")); i = len(boxes) // 2; c = [int(round((float(v) - l) / um)) // 128 for v, l in zip(B[i]["org"], lo)]; v = np.fromfile(boxes[i] + "/ct.u8", "u1").reshape([int(k) for k in B[i]["n"]])[:128, :128, :128]; p = d + "/ct/" + ".".join(map(str, c))
got = np.frombuffer(decompress(open(p, "rb").read()), "u1").reshape(128, 128, 128) if os.path.exists(p) else np.zeros_like(v); same = (got == v).all(); print("the picture's chunk is the box's:", same, Z["shape"])
j = open(d + "/list.txt").read().split(); ok &= bool(same) and int(j[4]) == hand; print("ok" if ok else "FAILED"); sys.exit(not ok)
