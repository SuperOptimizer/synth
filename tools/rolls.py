"""rolls.py words SEED            what a roll of a training set is made with, drawn by its seed: two lines, the words for `roll` and for `crush` (beside --seed)
rolls.py press SEED C.scr   the words for the second `crush` (beside those of the first and --again ROLLED); C.scr: what the first one made. Seeds in data/pressed.tsv take the words from there
rolls.py line DIR SEED          one line for DIR/rolls.tsv from what lies in DIR/SEED (made by tools/rolls.sh): size, loads, spacing, lean, thickness, longest edge, crossings
rolls.py head                   the names of its columns
Rolls differ in size, in how far apart the loosened faces keep the sheets (pad 1.25 - 1.6: sheets that touch lie 132 to 165 um apart in real scrolls, whole ones are 107 um thick) and in how uneven that is; every eighth is 80 mm high, the others 40."""
import os, random, re, sys
HEAD = "seed radius high pad uneven points turns loads lean_load near_10 near_50 near_90 half_50 half_90 touching papyrus_50 lean_50 lean_90 over_45 longest crossings verdict".split()
def draw(seed):
    r = random.Random(f"rolls {seed}"); return dict(radius=round(r.uniform(12, 16), 1), high=80 if seed % 8 == 0 else 40, pad=round(r.uniform(1.25, 1.6), 2), uneven=round(r.uniform(.35, .55), 2))
def size(f, pad):   # of a crushed roll: the area of its section by the outline's hull, mm2, the sheet's length, mm, how thick it lies with the air that is kept at its faces, mm, and the way in which it is narrowest, degrees as crush counts them
    import numpy as np; from scipy.spatial import ConvexHull
    b = np.fromfile(f, "u1"); nu, nv = (int(k) for k in np.frombuffer(b, "<i8", 2, 16)); n = nu * nv; X = np.frombuffer(b, "<f4", 3 * n, 256).reshape(nu, nv, 3); t = float(np.frombuffer(b, "<f4", n, 256 + 12 * n).mean()) if n else 0
    c = [X[:, int(nv * k), 1:].astype(float) for k in (.25, .5, .75)]; a = np.radians(np.arange(0, 180, 2)); w = np.mean([np.ptp(x[::3] @ np.stack([np.sin(a), np.cos(a)]), axis=0) for x in c], 0)
    return float(np.mean([ConvexHull(x[::3]).volume for x in c])), float(np.mean([np.linalg.norm(np.diff(x, axis=0), axis=1).sum() for x in c])), t * pad, 2. * int(w.argmin())
def flat(seed, area, long, thick, narrow):   # the second press: between plates, slowly, after the short waves have gone out of the sheet. The first press leaves every sheet with waves of 1 to 2 mm and touching sheets too thin; real ones run straight for millimetres and turn at few creases
    r = random.Random(f"press {seed}"); u = lambda a, b, n=2: round(r.uniform(a, b), n); least = min(r.uniform(.155, .185), .87 * area / long); room = .95 - long * max(least, thick) / area; m = min(max(room / .13, .3), .7)
    face = lambda share, at, wedge: f"side={share * m:.3f}:angle={at % 360:.0f}:wedge={wedge:.0f}:ra=0:rb=0:crinkle=0"   # the sheets as thick as they shall lie fill up to .87 of the section, and the plates push to .95, but take no more than a tenth of it: further they only ripple
    k = r.choices(["flatter", "three", "oval"], [60, 8, 32])[0]; a = narrow + r.gauss(0, 10)   # sections: the short side is .5 to .8 of the long one; the first press leaves .6 to .8. Pressed another way, rounder again, sheets are too long for their flanks and ripple; by three plates a little
    if k == "three": w = [face(u(.08, .12, 3), a + t + r.uniform(-12, 12), r.uniform(45, 65)) for t in (0, 120, 240)]
    elif k == "oval": w = [f"shrink={.055 * m:.3f}:crinkle=0"]
    else: w = [face(u(.16, .26), a, r.uniform(-25, 25)), face(u(.05, .11), a + r.uniform(75, 105), r.uniform(-28, 28))]
    if r.random() < .3: w.append(f"side={u(.05, .1)}:angle={(narrow + r.choice([0, 180]) + r.gauss(0, 20)) % 360:.0f}:ra={u(10, 25, 0):.0f}:rb={u(20, 60, 0):.0f}:crinkle=0")   # another scroll's edge
    return k, f"--most {u(1, 1.2)} --least {least:.3f} --rigid 6 --yield .5 --iron {u(3, 4, 1)} --loads settle=1e-9:steps=100:crinkle=0,{','.join(w)}"
def pressed(): return dict(l.rstrip("\r\n").split("\t") for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data/pressed.tsv")) if l[0].isdigit())
def line(d, seed):
    import numpy as np
    H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import pitch
    w = draw(seed); p = os.path.join(d, str(seed)); f = p + "/P.scr"; log = open(p + "/crush.txt").read() + open(p + "/press.txt").read(); said = open(p + "/cross.txt").read(); m = re.search(r"^crossings (\d+)", said, re.M); cross = int(m[1]) if m else -1
    loads = re.findall(r"^load \d+: (\w+) ([\d.]+), angle (\d+)", log, re.M); P, N, T, t, _ = pitch.load(f); l = np.degrees(np.arcsin(np.clip(abs(N[:, 0]), 0, 1))); l = l[np.isfinite(l)]
    D, wd, s, g, r, half, co = pitch.pitch(f, w["pad"]); nu, nv = (int(k) for k in np.fromfile(f, "<i8", 2, offset=16)); X = P.reshape(nu, nv, 3); Y = pitch.load(p + "/R.scr")[0].reshape(nu, nv, 3); q = np.fromfile(f, "u1", nu * nv, offset=256 + 28 * nu * nv).reshape(nu, nv) & 1; h = float(np.fromfile(f, "<f8", 1, offset=40)[0])
    far = max((np.linalg.norm(np.diff(X, axis=a), axis=-1) / np.maximum(h, np.linalg.norm(np.diff(Y, axis=a), axis=-1)))[(q == 0)[:-1] if a == 0 else (q == 0)[:, :-1]].max() for a in (0, 1))
    a, b, c = np.percentile(r, [10, 50, 90]); ok = cross == 0 and far < 1.05
    return [seed, w["radius"], w["high"], w["pad"], w["uneven"], nu * nv, f"{np.nanmax(T) - np.nanmin(T):.1f}", ";".join(f"{k}={float(v):.3g}@{e}" for k, v, e in loads), "+".join(f"{float(v):.0f}" for k, v, _ in loads if k == "lean") or "0", *(f"{x:.2f}" for x in (a, b, c, *np.percentile(half, [50, 90]), s.mean())), f"{np.median(wd):.0f}", *(f"{x:.1f}" for x in np.percentile(l, [50, 90])), f"{(l > 45).mean():.3f}", f"{far:.3f}", cross, "good" if ok else "thrown out"]
if __name__ == "__main__":
    a = sys.argv[1:]; sys.stdout.reconfigure(newline="\n")   # rolls.sh reads the last word of a line
    if a[:1] == ["words"]: w = draw(int(a[1])); print(f"--radius {w['radius']} --mm-high {w['high']} --pad {w['pad']}\n--pad {w['pad']} --uneven {w['uneven']}")
    elif a[:1] == ["press"]: print(pressed().get(a[1]) or flat(int(a[1]), *size(a[2], draw(int(a[1]))["pad"]))[1])
    elif a[:1] == ["line"]: print("\t".join(map(str, line(a[1], int(a[2])))))
    elif a[:1] == ["head"]: print("\t".join(HEAD))
    else: sys.exit(__doc__)
