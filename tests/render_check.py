"""render_check.py CHECK DIR..: what tests/render.sh asks of the renderer's boxes"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from look_box import read  # noqa: E402

bad = 0


def say(name, ok, text):
    global bad
    bad += not ok
    print(f"{name}: {'ok' if ok else 'FAILED'} ({text})")


def middles(r):
    s = r["um"] * 1e-3
    return np.meshgrid(*[r["org"][d] + (2 * np.arange(r["size"][d] // 2) + 1) * s for d in range(3)], indexing="ij")


def wrap(a):
    return a - np.round(a)


def spiral(box, hand=1, r0=1.0, pitch=.21, turns=12, thick=.18, step=.3):
    """labels against the formula T = (r - r0) / pitch"""
    r = read(box)
    z, y, x = middles(r)
    R, a = np.hypot(y, x), np.mod(np.arctan2(float(hand) * y, x) / (2 * np.pi), 1)
    T, near = (R - r0) / pitch, r["T"]
    inn = (T > .8) & (T < turns - 1.2)   # clear of both ends of the sheet
    e = np.abs(near - T)[inn]
    say("spiral T", not np.isnan(e).any() and e.max() < .02, f"largest error {np.nanmax(e):.4f}, middle {np.nanmedian(e):.5f}, nan {np.isnan(e).sum()}")
    e = np.abs(wrap(r["ph"] - (T - a)))[inn]
    say("spiral ph", e.max() < .02, f"{e.max():.4f}")
    e = np.abs(wrap((r["T"] - r["ph"]) - a))[inn]
    say("spiral T - ph = angle", e.max() < .02, f"{e.max():.4f}")
    out = ((R > r0 + pitch * turns + .15) | (R < r0 - .15))
    if out.any():
        say("spiral outside", np.isnan(r["T"][out]).mean() > .995, f"no turn at {100 * np.isnan(r['T'][out]).mean():.2f} % of {out.sum()}")
    on = (r["m"] & 1) > 0
    k = np.floor(T - a + .5)
    d = (R - r0) - pitch * (k + a)   # from the nearest middle
    say("spiral sheet", (on[inn] == (np.abs(d) < thick / 2)[inn]).mean() > .985, f"{100 * (on[inn] == (np.abs(d) < thick / 2)[inn]).mean():.2f} % of cells")
    e = np.abs(r["w"] - d / thick)[inn & on]
    say("spiral w", np.nanmax(e) < .02, f"{np.nanmax(e):.4f}")
    # arc length of the spiral up to turn t
    t = np.linspace(0, turns, 200001)
    q = np.sqrt(pitch ** 2 + (2 * np.pi * (r0 + pitch * t)) ** 2)
    U = np.concatenate([[0], np.cumsum((q[1:] + q[:-1]) / 2 * np.diff(t))])
    e = np.abs(r["uv"][..., 0] - np.interp(k + a, t, U))[inn & on]
    f = np.abs(r["uv"][..., 1] - z)[inn & on]
    say("spiral uv", e.max() < .02 and f.max() < .002, f"u {e.max():.4f} mm, v {f.max():.5f} mm")
    c = (r["n"][..., 1] * y + r["n"][..., 2] * x)[inn] / R[inn] / 127
    say("spiral n", c.min() > .98, f"least cosine to outwards {c.min():.4f}")


def same(a, b, dz=0, dy=0, dx=0, ct=True):
    """box b is the part of a at dz dy dx"""
    A, B, o = read(a), read(b), (dz, dy, dx)
    for k in ("ct", "T", "ph", "uv", "w", "n", "m", "see"):
        if k not in A or k not in B or (k == "ct" and not ct):
            continue
        h = 1 if k == "ct" else 2
        s = tuple(slice(o[d] // h, (o[d] + B["size"][d]) // h) for d in range(3))
        say(f"same {k}", np.array(A[k][s]).tobytes() == np.array(B[k]).tobytes(), f"{os.path.basename(a)}, {os.path.basename(b)}")


def coarse(fine, wide, lim):
    """labels at 2.4 um averaged against those at 9.6 um"""
    A, B = read(fine), read(wide)
    n = B["T"].shape
    f = np.array(A["T"]).reshape(n[0], 4, n[1], 4, n[2], 4)
    e = np.abs(f.mean((1, 3, 5)) - B["T"])
    e = e[~np.isnan(e)]
    say("9.6 um T = 2.4 um T averaged", np.percentile(e, lim) < .02 and len(e) > .2 * B["T"].size, f"{lim} %: {np.percentile(e, lim):.4f}, largest {e.max():.4f}, {len(e)} cells")


def fold(box, pitch=.21, thick=.18, leg=6):
    """a sheet of turn 5 folded on itself: between its legs the turn stays the sheet's own"""
    r = read(box)
    z, y, x = middles(r)
    c = (x > 1) & (x < leg - 1)
    f = thick / 2 / pitch
    for n, lo, hi, s in (("verso to verso", 0, 1, -1), ("recto to recto", 1, 2, 1)):
        g = c & (y > lo * pitch + thick / 2 + .002) & (y < hi * pitch - thick / 2 - .002)
        t = r["T"][g]
        lift = np.abs(t - 5)
        say(f"fold, {n}", len(t) > 0 and not np.isnan(t).any() and np.abs(lift - f).max() < .04, f"turn 5 {t.min() - 5:+.3f} .. {t.max() - 5:+.3f} in the gap, at the faces {f:.3f}")
    for k in range(3):
        g = c & (np.abs(y - k * pitch) < .01)
        say(f"fold, leg {k}", np.abs(r["T"][g] - 5).max() < .1, f"{np.abs(r['T'][g] - 5).max():.3f}")
    up = np.isnan(r["T"][c & ((y < -.2) | (y > 2 * pitch + .2))])
    say("fold, outside", up.mean() > .95, f"{100 * up.mean():.1f} %")


def marks(box, r0=1.0, pitch=.21):
    r = read(box)
    z, y, x = middles(r)
    R, a = np.hypot(y, x), np.mod(np.arctan2(y, x) / (2 * np.pi), 1)
    k = np.floor((R - r0) / pitch - a + .5)
    T, d = k + a, np.abs(R - r0 - pitch * (k + a))
    zz = (z > 1.95) & (z < 2.55)
    m = r["m"]

    def at(t0, t1, deep=.05):
        return zz & (T > t0 + .04) & (T < t1 - .04) & (d < deep)
    g = at(5, 5.15)
    say("hole", ((m[g] & 129) == 128).all() and np.isnan(r["uv"][g]).all() and np.abs(r["T"][g] - (R[g] - r0) / pitch).max() < .03, f"{g.sum()} cells: missing, the turn stays")
    g = at(5.3, 5.5)
    say("fused", ((m[g] & 13) == 13).all(), f"{g.sum()} cells")
    seam = zz & (np.abs(R - r0 - pitch * (a + 5.5)) < .004) & (a > .34) & (a < .46)
    say("fused, no seam", ((m[seam] & 1) == 1).all() and r["see"][seam].max() == 0, f"{seam.sum()} cells between the two faces are papyrus, see 0")
    g = at(5.65, 5.85, .012)
    say("parted", ((m[g] & 17) == 16).all() and np.isnan(r["w"][g]).all() and not np.isnan(r["T"][g]).any(), f"{g.sum()} cells: air inside the sheet, with a turn")
    g = at(7, 7.15)
    say("flake", ((m[g] & 65) == 65).all() and np.isnan(r["T"][g]).all(), f"{g.sum()} cells: papyrus, no turn")
    g = at(7.3, 7.5)
    say("crushed", ((m[g] & 33) == 33).all(), f"{g.sum()} cells")
    g = zz & (T > 7.65) & (T < 7.85) & (d < .05) & (np.abs(z - 2.4) < .0097)
    say("crack", ((m[g] & 1) == 0).mean() > .5, f"{100 * ((m[g] & 1) == 0).mean():.0f} % of its line is open")


def lost(box, r0=3.0, pitch=.5, thick=.05):
    """where a sheet is missing the air is not to be asked for a turn, but close to the next sheet that is there; between sheets that are there it is"""
    r = read(box)
    z, y, x = middles(r)
    R, a = np.hypot(y, x), np.mod(np.arctan2(y, x) / (2 * np.pi), 1)
    k = np.floor((R - r0) / pitch - a)
    up = (R - r0) / pitch - a - k   # 0 at one turn's middle, 1 at the next one's
    zz = (z > 2.0) & (z < 2.5)
    see, on = np.array(r["see"]), (r["m"] & 1) > 0
    gone = zz & (a > .03) & (a < .12) & ~on
    far = np.minimum(np.where(k == 5, 9, up), np.where(k == 4, 9, 1 - up)) * pitch - thick / 2   # mm from the nearest sheet that is there
    g = gone & ((k == 4) | (k == 5)) & (far > .13)
    say("beside a lost sheet: cannot be told", g.sum() > 200 and see[g].max() == 0, f"{g.sum()} cells, see at most {see[g].max() if g.any() else -1}")
    g = gone & (k == 4) & (far < .03)
    say("close to the sheet that is left", g.sum() > 50 and see[g].min() > 120, f"{g.sum()} cells, see at least {see[g].min() if g.any() else -1}")
    g = zz & (a > .17) & (a < .19) & ~on & ((k == 4) | (k == 5))
    say("between two sheets", g.sum() > 200 and see[g].min() > 150, f"{g.sum()} cells, see at least {see[g].min() if g.any() else -1}")


def by_cell(r):
    c = np.array(r["ct"]).astype(np.float32)
    return c.reshape(c.shape[0] // 2, 2, c.shape[1] // 2, 2, c.shape[2] // 2, 2).mean((1, 3, 5))


def look(box):
    r = read(box)
    h, on = by_cell(r), (r["m"] & 1) > 0
    say("grey", h[on].mean() > h[~on].mean() + 25, f"papyrus {h[on].mean():.0f}, air {h[~on].mean():.0f}")


def turns(*boxes):
    """the turn is not to be read from the grey: one place of one spiral with several seeds. The turns' mean greys differ from each other, over the seeds, no more than one turn does from seed to seed"""
    g = []
    for b in boxes:
        r = read(b)
        h, on, k = by_cell(r), (r["m"] & 1) > 0, np.floor(np.nan_to_num(r["T"], nan=-9))
        g.append([h[on & (k == t)].mean() for t in range(2, 9)])
    g = np.array(g)
    F = len(g) * g.mean(0).var(ddof=1) / g.var(0, ddof=1).mean()
    say("grey by turn", F < 5.5, f"F(6, {7 * (len(g) - 1)}) = {F:.2f}; by chance over 5.5 once in 1000; turns' means spread by {g.std(1).mean():.1f} grey")


if __name__ == "__main__":
    a = sys.argv[2:]
    {"spiral": spiral, "same": lambda *p: same(p[0], p[1], *[int(v) for v in p[2:5]], ct="noct" not in p), "coarse": lambda p, q, l: coarse(p, q, float(l)), "fold": fold, "marks": marks, "lost": lost, "look": look, "turns": turns}[sys.argv[1]](*a)
    sys.exit(bad > 0)
