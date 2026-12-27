"""across_check.py: tools/across.py on a wound sheet of known thickness, .6 of a turn of 14 voxels: 81 um wide, no seam, no second layer, alike with itself again one turn on"""
import os, sys, subprocess, tempfile, numpy as np
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D + "/../tools"); import across
with tempfile.TemporaryDirectory() as d:
    subprocess.check_call([sys.executable, D + "/cubebox.py", d + "/a", "192", "192", "192", "14", "-60", "40", "1", "2"]); who, o, v, n, ac = across.one(d + "/a")
k = o[:, 1] == 2; w = np.median(o[k, 2]); p = np.median(o[:, 0]); b = int(np.argmax(n)); a = ac[b] / ac[b][0]
assert who == "drawn" and len(o) > 1000 and k.mean() > .95 and abs(p - 134.4) < 4 and abs(w - 80.6) < 5, (who, len(o), k.mean(), p, w); assert (o[k, 3] > .25).mean() < .02 and abs(o[k, 4].mean()) < .02, (o[k, 3].mean(), o[k, 4].mean())
assert a[40] > .4 and a[20] < -.4, a[::4]; print(f"across ok: a step of {p:.0f} um, the sheet {w:.0f} wide, alike with itself {a[20]:+.2f} half a turn on and {a[40]:+.2f} a whole one")
