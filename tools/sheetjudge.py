"""sheetjudge.py: do ink readers find in a made sheet the ink that was asked for (docs/sheet.md, with the marks)?

  plan TESTS OUT --from 4,8,16,32,inf --mid 16 [--guide 1] [--ladder G:X,..] [--shape 0] [--seed 1]    TESTS: lines "A B", BANK@WINDOW each: the scan and the window whose ink it is to show. OUT.jobs for `sheet make`, OUT.tsv what each piece is. --guide: G or G:X, as `sheet make` takes it; --ladder: several, each at every noise, for a choice on kept-back windows of the learning scrolls. --decoys 1: each pair also gets the strokes of the next pair's A as decoys (`sheet make --keep`)
  read OUT.raw OUT [--nets v5,small,v3,v4,st] [--dir f]                    the readers on every piece: OUT.NET.u8, u8 [n][H][W], 1 + 254 p, 0 not read. INKSDK: nwc's program, WEIGHTS: the folder with the readers' files
  score OUT OUT.raw [--by scroll]                                          the table of docs/sheet.md
  threads OUT OUT.raw [--by scroll]                                        how far the papyrus' threads run, made against real, and how much of the scan is still there (no net)
  pics OUT OUT.raw DIR [--net v5] [--rows N]                               pictures: for every test the ladder side by side, CT over the reader's map over what was asked

A piece: u8 [H][W][32], then u8 [5][H][W] (V3, V4, Studio, mask, hand), H = W = 640; the maps of a made piece are the ink that was asked for."""
import os, subprocess, sys, tempfile, time
import numpy as np
P, NL, CH = 640, 32, 5; A = P * P; REC = A * (NL + CH)
# profile, file, options, layers taken (the written face is layer 16), pixels of room round a piece
NET = dict(v5=("reader5@v5", "reader-v5.pt", ["--prec", "16bit"], (6, 27)), small=("ink2d@small-2.8m", "ink2d-small-2.8m.safetensors", [], (8, 25)), v3=("ink_9um@reader-v3", "reader-v3.pth", [], (8, 25)),
           v4=("ink_9um@reader-v4", "reader-v4.pth", ["--prec", "16bit"], (8, 25)), st=("studio@softloss-20261023", "studio.safetensors", ["--prec", "mixed"], (8, 24)))
def opts(a, d):
    o = dict(d); r = []
    i = 0
    while i < len(a):
        if a[i].startswith("--"): o[a[i][2:]] = a[i + 1]; i += 2
        else: r.append(a[i]); i += 1
    return r, o
def plan(tests, out, o):
    J, T = [], []; seen = set()
    def add(kind, a, b, ink, style, fr, g, s, inv): J.append(f"{a} {ink}{'+' + dec[a, b] if kind != 'real' and dec.get((a, b)) else ''} {style} {fr} {g} {s} {inv} {int(o['seed']) + len(J)}"); T.append(f"{len(T)}\t{kind}\t{a}\t{b}\t{fr}\t{g}\t{s}\t{inv}\t{(kind != 'real' and dec.get((a, b))) or '-'}")
    Q = [l.split()[:2] for l in open(tests) if l.strip() and l[0] != "#"]; dec = {}
    if o["decoys"] != "0":   # the next A that is of neither pair's windows
        for i, (a, b) in enumerate(Q): dec[a, b] = next((q[0] for q in Q[i + 1:] + Q[:i] if q[0] not in (a, b)), None)
    for a, b in Q:
        st = o["style"]
        for w in (a, b):
            if w not in seen: seen.add(w); add("real", w, w, "self", "own", 0, 1, 0, 0)
        for f in o["from"].split(","):
            for g in (o["ladder"] or o["guide"]).split(","): add("other", a, b, b, st, f, g, o["shape"], 0)
        if o["ladder"]: continue
        m = o["mid"]; add("self", a, b, "self", st, m, o["guide"], o["shape"], 0); add("blank", a, b, "blank", st, m, o["guide"], o["shape"], 0); add("untold", a, b, "none", st, m, 1, o["shape"], 0); add("turned", a, b, b, st, m, o["guide"], o["shape"], 1)
    open(out + ".jobs", "w").write("\n".join(J) + "\n"); open(out + ".tsv", "w").write("i\tkind\ta\tb\tfrom\tguide\tshape\tinvert\tdecoys\n" + "\n".join(T) + "\n"); print(len(J), "pieces")
def pieces(raw): n, r = divmod(os.path.getsize(raw), REC); assert not r, raw; return np.memmap(raw, "u1", "r", shape=(n, REC))
def ct(p): return np.asarray(p[:A * NL]).reshape(P, P, NL)
def maps(p): return np.asarray(p[A * NL:]).reshape(CH, P, P)
def read(raw, out, o):
    R = pieces(raw)
    for net in o["nets"].split(","):
        if os.path.exists(f"{out}.{net}.u8"): continue
        pr, w, x, (a, b) = NET[net]; t0 = time.time(); M = np.zeros((len(R), P, P), "u1"); d = o["dir"]
        with tempfile.TemporaryDirectory(dir="/dev/shm" if os.path.isdir("/dev/shm") else None) as t:
            sdk = subprocess.Popen([os.environ["INKSDK"], "run", pr, "--ckpt", os.environ["WEIGHTS"] + "/" + w, "--dir", d, "--u8", "--jobs", "-", *x], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(f"{out}.{net}.err", "w"), text=True); os.mkdir(t + "/o")
            for i, p in enumerate(R):
                v = ct(p)[..., a:b].transpose(2, 0, 1); np.ascontiguousarray(v).tofile(t + "/v"); sdk.stdin.write(f"{t}/v {b - a} {P} {P} {t}/o\n"); sdk.stdin.flush()
                while not (l := sdk.stdout.readline()).startswith("inksdk: done"):
                    if not l or l.startswith("inksdk: failed"): raise SystemExit(f"{net} ended on piece {i}: {l}")
                M[i] = np.fromfile(t + ("/o/forward.u8" if d == "f" else "/o/reverse.u8"), "u1").reshape(P, P)
            sdk.stdin.close(); sdk.wait()
        M.tofile(f"{out}.{net}.u8"); print(f"{net}: {len(R)} pieces in {time.time() - t0:.0f} s", flush=True)
def ink_of(m):   # the mean of the three readers: 1 ink, 0 blank, 2 neither or unknown (on blank ground the mean says .24)
    k = (m[:3] > 0).all(0) & (m[3] > 0); q = (m[:3].astype("f4").sum(0) - 3) / 762; return np.where(k & (q >= .5), 1, np.where(k & (q <= .3), 0, 2)).astype("u1")
def hist(v, l): ok = v > 0; return np.stack([np.bincount(v[ok & (l == c)], minlength=256) for c in (0, 1)]).astype("f8")
def auc(h):   # h [..][2][256]: blank, ink
    b, i = h[..., 0, :], h[..., 1, :]; nb, ni = b.sum(-1), i.sum(-1); c = np.cumsum(b, -1) - b / 2
    with np.errstate(all="ignore"): return (i * c).sum(-1) / (nb * ni)
def table(out): L = [l.rstrip("\n").split("\t") for l in open(out + ".tsv")]; return [dict(zip(L[0], l)) for l in L[1:]]
def spread(H, f, n=400):   # windows drawn again
    g = np.random.default_rng(1); H = np.stack(H); w = g.multinomial(len(H), np.full(len(H), 1 / len(H)), n).astype("f8"); return float(np.nanstd(f(np.tensordot(w, H, 1))))
def score(out, raw, o):
    T, R = table(out), pieces(raw); assert len(T) == len(R); real = {t["a"]: i for i, t in enumerate(T) if t["kind"] == "real"}; L = [ink_of(maps(p)) for p in R]; W = lambda l: np.roll(l[::-1, ::-1], 40, 1)
    K = {}
    for i, t in enumerate(T): K.setdefault((t["a"].split("/")[-1].split("@")[0] if o["by"] == "scroll" and t["kind"] != "real" else "all", t["kind"], t["from"] + ("" if t["kind"] in ("real", "untold") else " " + t["guide"])), []).append(i)
    lev = lambda h: float((h[1] * np.arange(256)).sum() / max(h[1].sum(), 1) - 1) / 254
    print("net\tscans\tkind\tfrom\tn\tasked\t+-\tits ceiling\tturned\tleft of A\tA on A\tlevel on ink\tin real\ton decoys")
    for net in o["nets"].split(","):
        if not os.path.exists(f"{out}.{net}.u8"): continue
        M = np.memmap(f"{out}.{net}.u8", "u1", "r", shape=(len(R), P, P))
        for (s, kind, fr), I in K.items():
            H, C, U, Q, Z, D = [], [], [], [], [], []
            for i in I:
                t = T[i]; b, a = real[t["b"]], real[t["a"]]; v = np.asarray(M[i]); new = kind in ("other", "turned", "untold", "blank"); want = L[b] if new else L[a]; v0 = np.asarray(M[a])
                H.append(hist(v, want)); C.append(hist(np.asarray(M[b if new else a]), want)); U.append(hist(v, W(want))); own = np.where(want == 0, L[a], 2) if new else L[a]; Q.append(hist(v, own)); Z.append(hist(v0, own)); c = t.get("decoys", "-")
                if c in real: D.append(hist(v, np.where((want == 0) & (L[a] == 0), L[real[c]], 2)))   # redrawn, told blank, and never inked, against ground of the same kind that was left alone
            f = lambda X: float(auc(np.sum(X, 0)))
            print(f"{net}\t{s}\t{kind}\t{fr}\t{len(I)}\t{f(H):.3f}\t{spread(H, auc):.3f}\t{f(C):.3f}\t{f(U):.3f}\t{f(Q):.3f}\t{f(Z):.3f}\t{lev(np.sum(H, 0)):.3f}\t{lev(np.sum(C, 0)):.3f}\t{f'{f(D):.3f}' if D else '-'}")
def threads(out, raw, o):   # the eight layers under the written face, their mean; less what is wider than 6 px, so that strokes and shades do not count; its likeness with itself some way along the threads (level or upright, the better one; 8 px of slope allowed)
    from scipy.ndimage import gaussian_filter as gf
    T, R = table(out), pieces(raw); real = {t["a"]: i for i, t in enumerate(T) if t["kind"] == "real"}; LAG = (16, 48, 128); K, F = {}, {}
    def fine(p):
        v = ct(p)[..., 9:17].astype("f4"); k = v > 0; n = k.sum(-1); ok = n > 3; a = (v * k).sum(-1) / np.maximum(n, 1); w = ok.astype("f4"); lo = gf(a * w, 6) / np.maximum(gf(w, 6), 1e-3); return np.where(ok, gf(np.where(ok, a - lo, 0), .8), 0), ok
    def run(x, ok):
        f = lambda u: np.fft.rfft2(u, (2 * P, 2 * P)); X, M = f(x), f(ok.astype("f4")); c = np.fft.irfft2(abs(X) ** 2) / np.maximum(np.fft.irfft2(abs(M) ** 2), 1e3); c /= c[0, 0]; j = np.arange(-8, 9); return [max(c[j, l].max(), c[l, j].max()) for l in LAG]
    for i, t in enumerate(T): K.setdefault((t["a"].split("/")[-1].split("@")[0] if o["by"] == "scroll" else "all", t["kind"], t["from"] + ("" if t["kind"] in ("real", "untold") else " " + t["guide"])), []).append(i)
    print("scans\tkind\tfrom\tn\t" + "\t".join(f"like itself {l} px on" for l in LAG) + "\tcontrast against the scan's\tlike the scan in place")
    for (s, kind, fr), I in K.items():
        Q = []
        for i in I:
            x, ok = fine(R[i]); r = real[T[i]["a"]]
            if r not in F: F[r] = fine(R[r])
            y, oy = F[r]; k = ok & oy; Q.append(run(x, ok) + [x[k].std() / max(y[k].std(), 1e-6), np.corrcoef(x[k], y[k])[0, 1]])
        print(f"{s}\t{kind}\t{fr}\t{len(I)}\t" + "\t".join(f"{v:.3f}" for v in np.mean(Q, 0)))
def pics(out, raw, d, o):
    from PIL import Image, ImageDraw, ImageFont
    os.makedirs(d, exist_ok=True); T, R = table(out), pieces(raw); M = np.memmap(f"{out}.{o['net']}.u8", "u1", "r", shape=(len(R), P, P)) if os.path.exists(f"{out}.{o['net']}.u8") else None; real = {t["a"]: i for i, t in enumerate(T) if t["kind"] == "real"}; G = {}
    for i, t in enumerate(T):
        if t["kind"] != "real": G.setdefault((t["a"], t["b"]), []).append(i)
    S = 320; pad = 8; top = 46; dark = lambda m: np.where(m > 0, np.clip((m.astype("f4") - 51) / (216 - 51), 0, 1) * 255, 0).astype("u1")   # .2 (the readers on blank ground) white, .85 black
    zoom = lambda a: np.asarray(Image.fromarray(a).resize((S, S), Image.BOX))
    def face(p, g=None):   # the mean of the eight layers under the written face
        v = ct(p)[..., 9:17].astype("f4"); k = v > 0; a = (v * k).sum(-1) / np.maximum(k.sum(-1), 1); g = g or np.percentile(a[a > 0], (1, 99)) if (a > 0).any() else (0, 1); return (np.clip((a - g[0]) / max(g[1] - g[0], 1), 0, 1) * 255).astype("u1"), g
    def side(p): v = ct(p)[P // 2, :, :].T; return np.repeat(v, 3, 0)[:, ::2]   # a cut across the sheet, three times as high
    for n, ((a, b), I) in enumerate(G.items()):
        if n >= int(o["rows"]): break
        I = [real[a]] + I + [real[b]]; hs = [S, 96, S, S]; W = len(I) * (S + pad) + pad; im = Image.new("L", (W, top + sum(hs) + 4 * pad + 20), 255); dr = ImageDraw.Draw(im)
        for c, i in enumerate(I):
            t = T[i]; x = pad + c * (S + pad); y = top; name = "REAL scan A" if c == 0 else "REAL scan B" if c == len(I) - 1 else {"other": f"MADE UP: A, B's ink, noise {t['from']}", "self": f"MADE UP: A, its own ink, noise {t['from']}", "blank": f"MADE UP: A, told no ink, noise {t['from']}", "untold": f"MADE UP: A, told nothing, noise {t['from']}", "turned": f"MADE UP: A, B's ink, noise found, {t['from']}"}[t["kind"]]
            dr.text((x, 6), name, fill=0); dr.text((x, 22), t["a"].split("/")[-1], fill=90)
            f, _ = face(R[i]); im.paste(Image.fromarray(zoom(f)), (x, y)); y += S + pad; im.paste(Image.fromarray(side(R[i])[:96]), (x, y)); y += 96 + pad
            if M is not None: im.paste(Image.fromarray(zoom(255 - dark(np.asarray(M[i])))), (x, y))
            y += S + pad; m = maps(R[i]); q = (m[:3].astype("f4").mean(0)); im.paste(Image.fromarray(zoom(255 - dark(q))), (x, y))
        dr.text((pad, im.size[1] - 16), f"rows: the papyrus under its written face; a cut across the sheet, 3 x as high; {o['net']}'s ink on it; the ink it was told (for real scans: the three readers' own)", fill=0); im.save(f"{d}/made-{os.path.basename(out)}-{n:02d}.png"); print(f"{d}/made-{os.path.basename(out)}-{n:02d}.png", im.size)
if __name__ == "__main__":
    a, o = opts(sys.argv[2:], {"from": "4,8,16,32,inf", "guide": "1", "shape": "0", "seed": "1", "mid": "16", "ladder": "", "style": "own", "decoys": "0", "nets": "v5,small,v3,v4,st", "dir": "f", "by": "all", "net": "v5", "rows": "6"}); c = sys.argv[1]
    plan(*a, o) if c == "plan" else read(*a, o) if c == "read" else score(*a, o) if c == "score" else threads(*a, o) if c == "threads" else pics(*a, o) if c == "pics" else sys.exit(__doc__)
