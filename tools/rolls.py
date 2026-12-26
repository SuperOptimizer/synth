"""rolls.py words SEED            what a roll of a training set is made with, drawn by its seed: two lines, the words for `roll` and for `crush` (beside --seed)
rolls.py line DIR SEED          one line for DIR/rolls.tsv from what lies in DIR/SEED (made by tools/rolls.sh): size, loads, spacing, lean, thickness, longest edge, crossings
rolls.py head                   the names of its columns
Rolls differ in size, in how far apart the loosened faces keep the sheets (pad 1.25 - 1.6: sheets that touch lie 132 to 165 um apart in real scrolls, whole ones are 107 um thick) and in how uneven that is; every eighth is 80 mm high, the others 40."""
import os, random, re, sys
HEAD = "seed radius high pad uneven points turns loads lean_load near_10 near_50 near_90 half_50 half_90 touching papyrus_50 lean_50 lean_90 over_45 longest crossings verdict".split()
def draw(seed):
    r = random.Random(f"rolls {seed}"); return dict(radius=round(r.uniform(12, 16), 1), high=80 if seed % 8 == 0 else 40, pad=round(r.uniform(1.25, 1.6), 2), uneven=round(r.uniform(.35, .55), 2))
def line(d, seed):
    import numpy as np
    H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import pitch
    w = draw(seed); p = os.path.join(d, str(seed)); f = p + "/C.scr"; log = open(p + "/crush.txt").read(); said = open(p + "/cross.txt").read(); m = re.search(r"^crossings (\d+)", said, re.M); cross = int(m[1]) if m else -1
    loads = re.findall(r"^load \d+: (\w+) ([\d.]+), angle (\d+)", log, re.M); P, N, T, t, _ = pitch.load(f); l = np.degrees(np.arcsin(np.clip(abs(N[:, 0]), 0, 1))); l = l[np.isfinite(l)]
    D, wd, s, g, r, half, co = pitch.pitch(f, w["pad"]); nu, nv = (int(k) for k in np.fromfile(f, "<i8", 2, offset=16)); X = P.reshape(nu, nv, 3); Y = pitch.load(p + "/R.scr")[0].reshape(nu, nv, 3); q = np.fromfile(f, "u1", nu * nv, offset=256 + 28 * nu * nv).reshape(nu, nv) & 1; h = float(np.fromfile(f, "<f8", 1, offset=40)[0])
    far = max((np.linalg.norm(np.diff(X, axis=a), axis=-1) / np.maximum(h, np.linalg.norm(np.diff(Y, axis=a), axis=-1)))[(q == 0)[:-1] if a == 0 else (q == 0)[:, :-1]].max() for a in (0, 1))
    a, b, c = np.percentile(r, [10, 50, 90]); ok = cross == 0 and far < 1.05
    return [seed, w["radius"], w["high"], w["pad"], w["uneven"], nu * nv, f"{np.nanmax(T) - np.nanmin(T):.1f}", ";".join(f"{k}={float(v):.3g}@{e}" for k, v, e in loads), "+".join(f"{float(v):.0f}" for k, v, _ in loads if k == "lean") or "0", *(f"{x:.2f}" for x in (a, b, c, *np.percentile(half, [50, 90]), s.mean())), f"{np.median(wd):.0f}", *(f"{x:.1f}" for x in np.percentile(l, [50, 90])), f"{(l > 45).mean():.3f}", f"{far:.3f}", cross, "good" if ok else "thrown out"]
if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["words"]: w = draw(int(a[1])); print(f"--radius {w['radius']} --mm-high {w['high']} --pad {w['pad']}\n--pad {w['pad']} --uneven {w['uneven']}")
    elif a[:1] == ["line"]: print("\t".join(map(str, line(a[1], int(a[2])))))
    elif a[:1] == ["head"]: print("\t".join(HEAD))
    else: sys.exit(__doc__)
