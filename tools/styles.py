"""styles.py targets M.json OUT.json            the figures of tools/measure.py over a scan's boxes made one set a style: M.json's names are STYLE_xN; middle of the boxes that have the figure. Boxes named in data/critic-leave.txt (the holder is in them) are left out here and by `air`
styles.py fit OUT.json UM WORK [STYLE..] [--rounds 3] [--write styles] [--at ROLL.scr LIST] [--dials a,b,..]    the style files whose drawn boxes measure like the real ones, for every style of OUT.json at about UM (2.4 or 9.6)
styles.py check UM WORK [--n 3]                 the same search on styles drawn at random, whose dials are known: how well each dial is found again

styles.py air STYLES BOX..                      `noise`, how much open air is grained, straight from the cleanest open air of the cleanest of a scan's boxes (folders STYLE_rN), written into STYLES/STYLE.txt. The fit takes it from two boxes, and where
                                                those have no air to speak of it is a guess: in 13 of 31 scans that came out two to nine times too clean

How: one scroll (roll, crush, breakup; made in WORK) is drawn in three boxes with the starting style and with each dial moved by itself; that gives how every figure answers to every dial. For each style the dials are then
solved for (least squares, each figure in units of how well it is known, each dial held weakly to its start), the scroll drawn with them, and what is still off put into the next solution.
--at: drawn in the boxes of LIST instead (tools/presslist.py's list.txt), two thirds of them loose and the rest solid, say, with what goes by the box from the files that LIST names. Without solid places the light tail of solid papyrus is not seen: fitted so, `fibres` came out
three times too strong. --dials: only these are moved, the others stay where they start.
Only the look is fitted: grey, scanner, texture. How a sheet lies (roll, crush, breakup) is not a style's business, nor is the thickness of the sheet.
Needs out/render, out/roll, out/crush, out/breakup. GPU: a prefix for the renderer, a lock say; BATCH: how many seconds of drawing it may hold at a time (100). JOBS: how many boxes are measured at once (3)."""
import json, os, subprocess, sys, time, numpy as np
from concurrent.futures import ProcessPoolExecutor
H = os.path.dirname(os.path.abspath(__file__)); X = ".exe" if os.name == "nt" else ""; OUT = os.path.abspath(H + "/../out"); sys.path.insert(0, H)
import measure
from critic import left_out
NAN = float("nan")
# dial: start at 2.4 and at 9.6 um, low, high, kind (l: by factors, s: a share), step for the slopes, how weakly it is held
DIALS = {"air": (42, 47, 5, 90, "n", 4, 40), "sheet": (165, 160, 90, 255, "n", 12, 60), "blur": (1.5, .6, .3, 3.5, "l", .2, .6), "fringe": (.4, 1, .02, 3, "l", .4, .8), "fringe_wide": (2.2, 2.1, .6, 6, "l", .25, .4), "noise": (3, 4.5, .3, 12, "l", .3, 2),
         "noise_sheet": (6, 3, .5, 25, "l", .4, .7), "noise_wide": (1.5, .7, .3, 3, "l", .2, 1), "hollow": (.6, .54, .1, .92, "s", .6, .7), "fuzz": (.3, .3, .03, .9, "s", .7, .7), "fibre_dense": (1.05, 1.05, .6, 1.8, "l", .15, .15), "grain_rate": (8, 35, .2, 200, "l", .7, 3), "cell_wide": (40, 40, 12, 90, "l", .35, .5), "cell_high": (16, 16, 6, 40, "l", .35, .5), "rough": (12, 12, 3, 30, "l", .5, .4),
         "streak": (1.7, .5, .05, 6, "l", .4, .7), "noise_fine": (.75, .7, .02, 4, "l", .4, .8), "noise_fine_wide": (.9, .9, .3, 2, "l", .25, .5),
         "mottle": (.3, .38, .01, 1.5, "l", .5, .8), "stand": (.4, .4, .05, .95, "s", .7, .6), "cloud": (.4, .4, .05, .95, "s", .7, .6), "lines": (.9, .9, .1, 3, "l", .4, .5), "plies": (.6, .54, .05, 2, "l", .5, .6), "slit": (.35, .31, .05, .9, "s", .7, .5),
         "holes": (1.6, 1, .05, 4, "l", .3, .5), "fibres": (.8, .55, .05, 4, "l", .35, .5), "plates": (.4, .34, .05, 3, "l", .4, .7), "solid": (.6, .26, .02, 1, "l", .6, .7), "press_deep": (.3, .35, .02, 1.5, "l", .4, .6), "press_slits": (6, 8, 0, 14, "n", 2, 3), "slit_high": (15, 17, 6, 40, "l", .3, .5)}   # (at 9.6 um near what vctomo's scans came to)
KEPT = "tube .4\nsizes .5\npress_way .2\ncrooked 1\n"   # what no figure tells: found by eye and by the leak test (docs/style.md)
DRAWN = "press .4\npress_gap 65\ntouch .7\n"   # what goes by the box (tools/presslist.py): here one value for all
# figure: how, and how well it is known (one unit of the misfit)
FIGS = {"air": ("n", 2), "pap": ("n", 4), "in_10": ("n", 5), "in_90": ("n", 5), "bright": ("b", .6), "n_air": ("l", .15), "a2": ("l", .3), "a3": ("l", .7), "a4": ("l", .7), "p_sd": ("l", .12), "p2": ("l", .3), "p3": ("l", .7), "p4": ("l", .7), "tx_t": ("l", .06), "tx_n": ("l", .08), "e_wide": ("l", .1), "e_dip": ("n", .03), "e_over": ("n", .05),
        "g1_10": ("l", .15), "g1_50": ("l", .1), "g1_90": ("l", .12), "g2_10": ("l", .15), "g2_50": ("l", .1), "g2_90": ("l", .12), "g3_10": ("l", .2), "g3_50": ("l", .12), "g3_90": ("l", .15), "g4_50": ("l", .15), "g4_90": ("l", .2), "gb_10": ("n", 2.5), "gb_90": ("n", 2.5),
        "in_dark": ("b", .3), "in_light": ("b", .5), "in_1": ("n", .06), "u1": ("l", .12), "u2": ("l", .08), "u3": ("l", .08), "u4": ("l", .12), "sl_dark": ("l", .15), "sl_3": ("l", .3), "sl_long": ("l", .15)}
ORG = {9.6: ("256,256,256", ("-1,-5,-.6", "3,2,-3", "-6,-1.2,1")), 2.4: ("256,384,384", ("0,-4.4,.2", "3.5,2.6,-2.4", "-5,-.6,1.6"))}   # beside a pocket; packed; in between
def fwd(k, v): c = DIALS[k][4]; return v if c == "n" else np.log(v) if c == "l" else np.log(v / (1 - v))
def inv(k, x): c = DIALS[k][4]; return float(x if c == "n" else np.exp(x) if c == "l" else 1 / (1 + np.exp(-x)))
def figs(r): return np.array([NAN if not np.isfinite(r.get(k, NAN)) or h == "l" and r[k] <= 0 else r[k] if h == "n" else np.log(r[k] + .1) if h == "b" else np.log(r[k]) for k, (h, _) in FIGS.items()])
def text(x, um, note=""): return f"# {note}\n" * bool(note) + f"um {um}\n" + "".join(f"{k} {inv(k, v):.4g}\n" for k, v in zip(DIALS, x)) + f"cell_long {inv('cell_wide', x[list(DIALS).index('cell_wide')]) * 10 / 3:.4g}\n" + KEPT   # (a cell's length does not show in any figure: kept in proportion)
INSIDE = ("in_dark", "in_light", "in_1", "u1", "u2", "u3", "u4")
def solid(L): k = sorted(r.get("void", NAN) for r in L); t = k[max(1, len(L) // 3) - 1]; return [r if r.get("void", NAN) <= t else {q: v for q, v in r.items() if q not in INSIDE} for r in L]   # drawn boxes: how uneven papyrus is inside is asked of the third with least air alone. The others have a few cubes or none, by a hair: the middle would jump between two kinds of ground
def middle(L): return {k: float(np.median(v)) for k in FIGS if L[0]["um"] < 3 or k not in ("p_sd", "p2", "p3", "p4") for v in [[r[k] for r in L if np.isfinite(r.get(k, NAN))]] if v}
def one(d): return measure.measure(d, 256, 12000, True)
AT = []   # --at: the roll, and its places: where, how large, what goes by the box
def draw(S, um, work, more={}):   # S: name -> dials. Draws and measures; name -> figures
    os.makedirs(work, exist_ok=True); scr = work + "/s.scr"; n, org = ORG[um]; P = [(o, n, DRAWN) for o in org]; J = []
    if AT: scr, P = AT
    if not os.path.exists(scr):
        env = dict(os.environ, SYNTH_THREADS="4", MCUDA_SASS="driver"); pre = os.environ.get("GPU", "").split(); run = lambda c, *pre: subprocess.run([*pre, *c.split()], check=True, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        run(f"{OUT}/roll{X} {work}/s0.scr --seed 77 --like any --turns 24 --mm-high 24 --thick .145 --pitch .17"); run(f"{OUT}/crush{X} {work}/s0.scr {work}/s1.scr --seed 77 --floor .8 --pad 1.35 --loads side=.3,shrink=.1,squeeze=.002,pocket=.4:z=.06", *pre); run(f"{OUT}/breakup{X} {work}/s1.scr {scr} --seed 3")
    for nm, x in S.items():
        d = f"{work}/{nm}"; os.makedirs(d, exist_ok=True); t = text(x, um) + more.get(nm, "") + ("" if AT else DRAWN)
        if os.path.exists(d + "/fig.json") and open(d + "/style.txt").read() == t: continue
        open(d + "/style.txt", "w", newline="\n").write(t); open(d + "/list", "w", newline="\n").write("".join(f"{d}/b{i} {o} {n} {d}/b{i}.txt\n" for i, (o, n, k) in enumerate(P))); [open(f"{d}/b{i}.txt", "w", newline="\n").write(t + k * bool(AT)) for i, (_, _, k) in enumerate(P)]; J.append(nm)
        if os.path.exists(d + "/fig.json"): os.remove(d + "/fig.json")
    todo = list(J); pool = ProcessPoolExecutor(int(os.environ.get("JOBS", "3"))) if J else None; late = []   # the drawn boxes are measured while the next are drawn
    def write(q, R):
        json.dump([f.result() for f in R], open(f"{work}/{q}/fig.json", "w")); [os.remove(f"{work}/{q}/b{j}/ct.u8") for j in range(len(P)) if q not in os.environ.get("KEEP", "").split()]
    while todo:   # a script a hold of the lock: goes on until its time is up
        open(work + "/go.sh", "w", newline="\n").write("t=$(date +%s)\n" + "".join(f"[ $(($(date +%s) - t)) -lt {os.environ.get('BATCH', '100')} ] || exit 0\n{OUT}/render{X} {scr} --um {um} --list {work}/{q}/list --style {work}/{q}/style.txt --fray 1 --labels 0 > {work}/{q}/log 2>&1 && : > {work}/{q}/drawn\n".replace("\\", "/") for q in todo))
        [os.path.exists(f"{work}/{q}/drawn") and os.remove(f"{work}/{q}/drawn") for q in todo]; subprocess.run([*os.environ.get("GPU", "").split(), "sh", work + "/go.sh"], check=True); left = [q for q in todo if not os.path.exists(f"{work}/{q}/drawn")]
        if len(left) == len(todo): sys.exit(f"nothing was drawn: see {work}/{todo[0]}/log")
        done = [q for q in todo if q not in left]; todo = left
        late += [(q, [pool.submit(one, f"{work}/{q}/b{i}") for i in range(len(P))]) for q in done]
        while late and (not todo or all(f.done() for f in late[0][1])): write(*late.pop(0))
        print(f"{len(done)} drawn, {len(todo)} to go", flush=True)
    if pool: pool.shutdown()
    return {nm: figs(middle(solid(json.load(open(f"{work}/{nm}/fig.json"))))) for nm in S}
MOVED = set(DIALS)
class Search:
    def __init__(s, um, work, more=""):   # more: lines set alike in the start and in every step from it
        s.um, s.work = um, work; s.x0 = np.array([fwd(k, v[0 if um < 3 else 1]) for k, v in DIALS.items()]); st = np.array([v[5] for v in DIALS.values()]); s.hold = np.array([v[6] for v in DIALS.values()]); s.tol = np.array([v[1] for v in FIGS.values()]); s.lo, s.hi = (np.array([fwd(k, v[i]) for k, v in DIALS.items()]) for i in (2, 3))
        s.hold[[k not in MOVED for k in DIALS]] = 1e-6; S = {"start": s.x0} | {"d-" + k: s.x0 + st * (np.arange(len(st)) == i) for i, k in enumerate(DIALS) if k in MOVED}; F = draw(S, um, work, {q: more for q in S}); s.f0 = F["start"]; s.J = np.nan_to_num(np.array([(F["d-" + k] - s.f0) / st[i] if k in MOVED else s.f0 * 0 for i, k in enumerate(DIALS)]).T)
    def solve(s, want, x, f, J):   # the dials whose figures, by the slopes from (x, f), come nearest to want
        g = np.isfinite(want) & np.isfinite(f); A = np.r_[J[g] / s.tol[g, None], np.diag(1 / s.hold)]; free = np.ones(len(x), bool); y = x.copy()
        for _ in range(len(x)):
            b = np.r_[(want - f)[g] / s.tol[g] - (J[g] / s.tol[g, None])[:, ~free] @ (y - x)[~free], (s.x0 - x) / s.hold]; b[g.sum():][~free] = 0; q = np.linalg.lstsq(A[:, free], b, rcond=None)[0]; y[free] = x[free] + q; o = (y < s.lo) | (y > s.hi); y = np.clip(y, s.lo, s.hi)
            if not (o & free).any(): break
            free &= ~o
        return y
    def fit(s, W, rounds, more={}):   # W: name -> wanted figures; more: name -> lines that are set and not looked for
        X = {q: s.x0.copy() for q in W}; F = {q: s.f0 for q in W}; J = {q: s.J.copy() for q in W}; best = {q: (s.miss(s.f0, w), s.x0, s.f0) for q, w in W.items()}
        for r in range(rounds):
            Y = {q: s.solve(w, best[q][1], best[q][2], J[q]) for q, w in W.items()}; Y = {q: best[q][1] + np.clip(y - best[q][1], -1.5 * s.span(), 1.5 * s.span()) for q, y in Y.items()}; G = draw({f"{q}-{r}": y for q, y in Y.items()}, s.um, s.work, {f"{q}-{r}": m for q, m in more.items()})
            for q, w in W.items():
                y, f, (m, xb, fb) = Y[q], G[f"{q}-{r}"], best[q]; dx = (y - xb) / s.hold; e = np.nan_to_num(f - fb - J[q] @ (y - xb)); J[q] = J[q] + np.outer(e, dx / s.hold) / max(dx @ dx, 1e-9); n = s.miss(f, w)   # (Broyden: the slopes made to agree with what the step did)
                if n < m: best[q] = (n, y, f)
            print(f"round {r}: misfit " + ", ".join(f"{q} {b[0]:.2f}" for q, b in best.items()), flush=True)
        return best
    def span(s): return np.array([v[5] for v in DIALS.values()]) * 2
    def miss(s, f, w): g = np.isfinite(w) & np.isfinite(f); d = ((f - w) / s.tol)[g]; return float((np.minimum(abs(d), 6) ** 2).mean() ** .5)
def clean(d):   # grey: the spread inside pieces of 12^3 voxels that lie all in air, middle of the quietest tenth; crumbs and strands are in the others. Air is told on the smoothed box: the noise itself may be wide
    v = np.asarray(measure.boxof(d)[0]).astype(np.float32); G = measure.nd.gaussian_filter(v, 1.5); T = measure.otsu(np.bincount(G[v > 0].ravel()[::7].astype(np.uint8), minlength=256)); lo, hi = np.median(G[(G < T) & (v > 0)]), np.median(G[G >= T]); n = [k // 12 for k in v.shape]
    cut = lambda x: x[:n[0] * 12, :n[1] * 12, :n[2] * 12].reshape(n[0], 12, n[1], 12, n[2], 12).transpose(0, 2, 4, 1, 3, 5).reshape(-1, 1728); p = cut(v)[cut(G).max(1) < lo + .45 * (hi - lo)]; p = p[(p > 0).mean(1) > .9]; s = p.std(1); s = s[s > .3]; return float(np.median(s[s <= np.percentile(s, 10)])) if len(s) >= 30 else NAN
def quiet(styles, boxes):
    boxes = [d for d in boxes if os.path.basename(d.rstrip("/")) not in left_out()]
    with ProcessPoolExecutor(int(os.environ.get("JOBS", 3))) as P: C = dict(zip(boxes, P.map(clean, boxes)))
    for f in sorted(os.listdir(styles)):
        c = [v for d, v in C.items() if os.path.basename(d.rstrip("/")).rsplit("_r", 1)[0] == f[:-4] and np.isfinite(v)]; T = open(os.path.join(styles, f)).read().split("\n"); old = next((l for l in T if l.startswith("noise ")), None)
        if not c or old is None: print(f"{f[:-4]:28s} no clean air: left alone"); continue
        new = f"noise {min(c) / 1.05:.4g}"; open(os.path.join(styles, f), "w", newline="\n").write("\n".join(new if l == old else l for l in T)); print(f"{f[:-4]:28s} {old} -> {new[6:]} ({len(c)} boxes)")   # 1.05: what drawn boxes show over their dial
def main():
    if sys.argv[1:2] == ["air"]: return quiet(sys.argv[2], sys.argv[3:])
    A = sys.argv[1:]; op = lambda k, d: A.pop(A.index(k) + 1) if k in A else d; rounds, wr, n = int(op("--rounds", 3)), op("--write", H + "/../styles"), int(op("--n", 3)); d = op("--dials", ""); d and (MOVED.clear(), MOVED.update(d.split(","))); assert MOVED <= set(DIALS), MOVED - set(DIALS)
    if "--at" in A:
        i = A.index("--at"); a, b = A[i + 1:i + 3]; del A[i:i + 3]; own = lambda f: "".join(l for l in open(f) if l.strip() and l[0] != "#" and l.split()[0] not in DIALS and l.split()[0] not in ("um", "cell_long") + tuple(KEPT.split()[::2])); AT[:] = a, [(o, z, own(f)) for o, z, f in (l.split()[1:4] for l in open(b) if l.strip())]
    A = [a for a in A if not a.startswith("--")]
    if A[:1] == ["targets"] and len(A) == 3:
        M = json.load(open(A[1])); G = {}
        for k in M.keys() & left_out(): print(k, "left out: the holder is in it"); del M[k]
        for k, r in M.items(): G.setdefault(k.rsplit("_", 1)[0], []).append(r)
        bare = {k: [r["bare"] for r in v if np.isfinite(r.get("bare", NAN))] for k, v in G.items()}; json.dump({k: dict(um=v[0]["um"], boxes=len(v), set={"muddle": round(float(np.clip((np.median(bare[k]) - 16) / 103, .04, .5)), 3)} if bare[k] and v[0]["um"] > 3 else {}, **middle(v)) for k, v in G.items()}, open(A[2], "w"), indent=1); print(len(G), "styles")
    elif A[:1] == ["fit"] and len(A) >= 4:
        T = json.load(open(A[1])); um = float(A[2]); T = {k: v for k, v in T.items() if (v["um"] < 3) == (um < 3) and (len(A) == 4 or k in A[4:])}; line = lambda d: "".join(f"{a} {b:.4g}\n" for a, b in d.items()); more = {k: line(v.get("set", {})) for k, v in T.items()}; s = Search(um, A[3], line({q: float(np.median([v["set"][q] for v in T.values() if q in v.get("set", {})])) for q in sorted({q for v in T.values() for q in v.get("set", {})})})); B = s.fit({k: figs(v) for k, v in T.items()}, rounds, more); os.makedirs(wr, exist_ok=True)
        for k, (m, x, f) in B.items():
            w = figs(T[k]); off = [f"{q} {(a - b) / t:+.1f}" for q, a, b, t in zip(FIGS, f, w, s.tol) if np.isfinite(a - b) and abs(a - b) > 1.5 * t]
            open(f"{wr}/{k}.txt", "w", newline="\n").write(f"# fitted by tools/styles.py to {T[k]['boxes']} boxes measured at {T[k]['um']:.2f} um; misfit {m:.2f} (1: as near as the figures are known)" + (f"; still off, in those units: {', '.join(off)}" if off else "") + ("" if "n_air" in T[k] else "\n# no open air in the boxes: noise, noise_wide and fringe are guesses, and air may be darker") + "\n" + text(x, T[k]["um"]) + more[k]); print(f"{k}: misfit {m:.2f}; off: {', '.join(off) or 'nothing'}")
    elif A[:1] == ["check"] and len(A) == 3:
        um = float(A[1]); s = Search(um, A[2]); rng = np.random.default_rng(5); K = {f"known{i}": np.clip(s.x0 + rng.uniform(-1, 1, len(s.x0)) * s.span() * .8, s.lo, s.hi) for i in range(n)}; W = draw(K, um, A[2]); B = s.fit(W, rounds); bad = 0
        print(f"{'dial':12s}" + "".join(f"{'true':>9s}{'found':>8s}" for _ in K) + "   middle error, share of the range it was drawn from")
        for i, k in enumerate(DIALS): e = np.median([abs(B[q][1][i] - K[q][i]) for q in K]) / (1.6 * s.span()[i]); print(f"{k:12s}" + "".join(f"{inv(k, K[q][i]):9.3g}{inv(k, B[q][1][i]):8.3g}" for q in K) + f"   {e:.2f}")
        m = [b[0] for b in B.values()]; print("misfit", [round(v, 2) for v in m]); sys.exit(max(m) > 1.5)
    else: sys.exit(__doc__)
if __name__ == "__main__": main()
