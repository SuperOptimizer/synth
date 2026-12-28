"""turnjoin_check.py DIR: tools/turnjoin.py on a made-up box: sheets round an axis outside it, read by 27 overlapping cubes, each with its own whole number of turns, some counting the other way, one wrong, noise of .03 turn; and with no papyrus in one corner"""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools")); import turnjoin as J
d = sys.argv[1]; os.makedirs(d + "/v3", exist_ok=True); N, m, g = 96, 48, np.random.default_rng(1); z, y, x = np.mgrid[:N, :N, :N] * 2. + .5; ph = np.hypot(y + 700, x + 500) / 16.4 + .4 * np.sin(z / 40)   # at half resolution; whole on a sheet's middle, outwards
open(d + "/box.txt", "w").write("um 9.6\norg 0 0 0\nn 192 192 192\nscroll made\n"); np.clip(110 + 60 * np.cos(2 * np.pi * ph), 1, 255).astype("u1").repeat(2, 0).repeat(2, 1).repeat(2, 2).tofile(d + "/ct.u8"); L = ["# idx gz gy gx oz oy ox"]
for i, c in enumerate(np.ndindex(3, 3, 3)):
    o = [24 * k for k in c]; s = tuple(slice(k, k + m) for k in o); T = -(ph[s] + .13) + int(g.integers(-5, 6)) - np.round(-ph[s].mean()) + g.normal(0, .03, (m,) * 3); T = -T if i in (3, 20) else T   # v3: inwards, whole .13 of a turn inwards of the middle; two cubes the other way round
    if i == 11: T = g.normal(0, 3, (m,) * 3)
    fg = np.ones((m,) * 3, "u1"); fg[tuple(k < 12 for k in np.ogrid[s])[0] & (np.ogrid[s][1] < 12) & (np.ogrid[s][2] < 12)] = 0
    np.concatenate([np.rint(T * 2048).clip(-32768, 32767).astype("<i2").view("u1").ravel(), np.zeros(m ** 3, "u1"), fg.ravel()]).tofile(f"{d}/v3/t{i:07d}.bin"); L.append("\t".join(map(str, (i, *c, *[2 * k for k in o]))))
open(d + "/v3/tiles-z000-003.tsv", "w").write("\n".join(L) + "\n"); print("  " + J.one((d, "v3")).replace("\t", "  ")); c, s, q = np.fromfile(d + "/turn.i8", "i1").reshape(3, N, N, N).astype(float) / 127; e = np.abs(np.angle((c + 1j * s) * np.exp(-2j * np.pi * ph))) / (2 * np.pi); k = q > .5
print(f"  sure in {100 * k.mean():.0f} % of the box: off by {e[k].mean():.3f} of a turn on average, {np.percentile(e[k], 99.9):.3f} at 99.9 %; not sure: {e[~k].mean():.3f}; length of (cos, sin) {np.hypot(c, s).min():.2f} to {np.hypot(c, s).max():.2f}; sure where there is no papyrus: {q[:12, :12, :12].max():.2f}")
assert k.mean() > .5 and e[k].mean() < .03 and np.percentile(e[k], 99.9) < .12 and abs(np.hypot(c, s) - 1).max() < .02 and q[:12, :12, :12].max() == 0
