"""ladder.py prep DIR [NAME..]              what is known of the development boxes of data/ladder.tsv, beside their CT (realbox.py ladder DIR): DIR/NAME/fib.npz, traced fibres; DIR/NAME/sheets.npz, sheets followed by people
ladder.py score DIR [NAME=]TILES.. [--only RUNG,..] [--json F]    every rung for every net, the rule of docs/ladder.md. TILES: a folder with one folder of `wsm tiles` / `cube tiles` files a rung (TILES/RUNG); the first is the one the others are set against
ladder.py verdict F.json                      the rule of docs/ladder.md on a score's file: every net against the first, rung by rung, then the ladder. `score` prints it too
ladder.py test                                the score on made-up fibres and phases whose answers are known

fib.npz (the format of max's tools/wsmintile.py): pts z y x in the box's level, off, fam H or V, a point every 6 voxels, fibres of 120 voxels and longer: Qual's AFV V2 as run and published by SharpMeow
(huggingface.co/datasets/SharpMeow/SCROLL-afv-fibers, CC BY-NC 4.0): a net's traces. They judge only: never shown to a net of ours, never kept in this repo.
sheets.npz: pts z y x, w: the winding each point lies on: the published segments of PHerc0139 and PHerc1667, traced and mended by people (Vesuvius Challenge open data); not those that go round more than once under one number.
Tiles: side 192, overlap 38, from the box's corner, the same for every net: they are compared tile by tile."""
import glob, json, os, re, shutil, sqlite3, struct, sys, urllib.error, urllib.parse, urllib.request, xml.etree.ElementTree as ET, numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import map_coordinates
H = os.path.dirname(os.path.abspath(__file__)); S3 = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
def rows(): L = [l.rstrip("\n").split("\t") for l in open(H + "/../data/ladder.tsv", encoding="utf-8") if l.strip() and l[0] != "#"]; return [dict(zip(L[0], r)) for r in L[1:]]
def get(u, f=None):
    if f and os.path.exists(f): return
    for k in range(6):
        try: d = urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "zarr-fetch"}), timeout=180).read(); break
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
        except OSError: pass
    else: sys.exit("cannot fetch " + u)
    if f: open(f + ".part", "wb").write(d); os.replace(f + ".part", f)
    return d
def fibres(r, out):
    k = 2 ** int(r["level"]); o = np.array([int(r[c]) for c in "zyx"]); n = np.array([int(r[c]) for c in ("nz", "ny", "nx")]); d = out + "/afv"; os.makedirs(d, exist_ok=True); base = f"https://huggingface.co/datasets/SharpMeow/{r['scroll'].lower()}-afv-fibers/resolve/main/tiles/"
    ix = json.loads(get(base + "index.json"))["tiles"]; B = {t["id"]: np.array(t.get("box_zyx_l0") or t["box_zyx"]).reshape(3, 2) for t in ix}; C = [c for c, b in B.items() if ((b[:, 0] < (o + n) * k) & (b[:, 1] > o * k)).all()]   # (cells and points in the scan's level 0)
    with ThreadPoolExecutor(4) as e: list(e.map(lambda c: get(f"{base}{c}.afv", f"{d}/{c}.afv"), C))
    pt, off, fam = [], [0], []
    def put(q, f):
        p = np.concatenate(q)[:, ::-1] / k; i = ((p >= o) & (p < o + n)).all(1); e = np.flatnonzero(np.diff(np.r_[0, i.astype(int), 0]))
        for a_, b_ in zip(e[::2], e[1::2]):   # its stretches inside the box
            if b_ - a_ < 2: continue
            t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[a_:b_], axis=0), axis=1))]
            if t[-1] < 120: continue
            s = np.arange(0, t[-1], 6.); pt.append(np.stack([np.interp(s, t, p[a_:b_, c]) for c in range(3)], 1).astype("f4")); off.append(off[-1] + len(s)); fam.append(f)
    for c in C:
        f = f"{d}/{c}.afv"
        if not os.path.exists(f): continue
        db = sqlite3.connect(f"file:{f}?mode=ro", uri=True); fm = dict(db.execute("select id, family from fibers")); q, cur = [], None
        for i, _, b_ in db.execute("select fiber_id, first_segment, points from blocks order by fiber_id, first_segment"):
            if i != cur:
                if q: put(q, fm[cur])
                cur, q = i, []
            q.append(np.frombuffer(b_, "<f8").reshape(-1, 3))
        if q: put(q, fm[cur])
        db.close()
    np.savez(out + "/fib.npz", pts=np.concatenate(pt), off=np.array(off), fam=np.array(fam)); shutil.rmtree(d); print(r["name"], len(fam), "fibres", {v: fam.count(v) for v in set(fam)}, flush=True)
def ls(p):
    k, pp, t, n = [], [], "", "{http://s3.amazonaws.com/doc/2006-03-01/}"
    while True:
        r = ET.fromstring(get(S3 + "?list-type=2&delimiter=/&prefix=" + urllib.parse.quote(p) + ("&continuation-token=" + urllib.parse.quote(t) if t else ""))); k += [c.find(n + "Key").text for c in r.findall(n + "Contents")]; pp += [c.find(n + "Prefix").text for c in r.findall(n + "CommonPrefixes")]; e = r.find(n + "NextContinuationToken")
        if e is None: return k, pp
        t = e.text
def tif(b):   # a tifxyz coordinate: plain float32 strips
    o = struct.unpack("<I", b[4:8])[0]; T = {}
    for i in range(struct.unpack("<H", b[o:o + 2])[0]):
        t, y, c, v = struct.unpack("<HHII", b[o + 2 + 12 * i:o + 14 + 12 * i]); s = {3: 2, 4: 4}.get(y)
        if s: T[t] = [v & 0xffff if y == 3 else v] if c * s <= 4 else np.frombuffer(b[v:v + c * s], f"<u{s}")
    assert b[:4] == b"II*\0" and T[258][0] == 32 and T[259][0] == 1; return np.concatenate([np.frombuffer(b[a:a + c], "<f4") for a, c in zip(T[273], T[279])]).reshape(T[257][0], T[256][0])
def sheets(r, out):
    k = 2 ** int(r["level"]); o = np.array([int(r[c]) for c in "zyx"]); n = np.array([int(r[c]) for c in ("nz", "ny", "nx")]); P, W = [], []; scan = r["volume"][:14]
    def one(p):
        m = re.search(r"-w(\d+)_", p); q = [a for a in ls(p + "mesh/")[1] if f"-on-{scan}-" in a and a.endswith("um.tifxyz/")] if m and "straightened" not in p and int(m[1]) not in MANY.get(r["scroll"], ()) else []
        if not q: return
        X = np.stack([tif(get(S3 + urllib.parse.quote(q[0]) + c + ".tif")) for c in "zyx"], -1) / k; ok = (X > 0).all(-1); st = 0
        if ok.sum() < 100: return
        d = np.linalg.norm(np.diff(X, axis=0), axis=-1); d = np.median(d[ok[1:] & ok[:-1]]); f = max(1, int(np.ceil(d / 5)))   # a point about every 5 voxels
        for a in range(f):
            for b in range(f):
                u, v = a / f, b / f; Y = (1 - u) * (1 - v) * X[:-1, :-1] + u * (1 - v) * X[1:, :-1] + (1 - u) * v * X[:-1, 1:] + u * v * X[1:, 1:]; g = ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:] & ok[1:, 1:] & ((Y >= o) & (Y < o + n)).all(-1)
                if d < 2.5: g[::2] = False; g[:, ::2] = False
                P.append(Y[g].astype("f4")); W.append(np.full(g.sum(), int(m[1]), np.int16))
    with ThreadPoolExecutor(3) as e: list(e.map(one, ls(r["scroll"] + "/segments/")[1]))
    P, W = np.concatenate(P), np.concatenate(W); np.savez(out + "/sheets.npz", pts=P, w=W); print(r["name"], "windings", dict(zip(*[v.tolist() for v in np.unique(W, return_counts=True)])), flush=True)
def tiles(d): return np.concatenate([np.loadtxt(f, comments=("i", "#"), dtype=float, ndmin=2) for f in sorted(glob.glob(d + "/tiles*.tsv"))]).astype(int)
def phase(d, i): b = np.fromfile(f"{d}/t{i:07d}.bin", np.uint8); h = round((len(b) / 4) ** (1 / 3)); return b[:2 * h ** 3].view("<i2").reshape(h, h, h).astype(np.float32) / 2048
WALK = 64   # voxels: 3 - 5 turns
MANY = {"PHerc1667": (13, 18, 23)}   # published segments that go round five times under one number: which turn a point is on is not known
SHEET = ("H60", "H120", "V60", "V120")
def judge(d, org, it, sp, dirs, mul=None):   # one rung. mul: what each net's phase is multiplied by first. d: fib.npz (and sheets.npz); org: the box's first voxel; it: (name, tiles); sp: the sheets' spacing, voxels; dirs(p): the CT's own normal at box voxels p
    F = np.load(d + "/fib.npz"); P, O, fam = F["pts"] - org, F["off"], F["fam"]; fid = np.repeat(np.arange(len(O) - 1), np.diff(O)); G = np.load(d + "/sheets.npz") if os.path.exists(d + "/sheets.npz") else None; rng = np.random.default_rng(1); names = [n for n, _ in it] + ["distance"]; R = {}
    T = [t for t in tiles(it[0][1]) if all(os.path.exists(f"{p}/t{t[0]:07d}.bin") for _, p in it)]; miss = sum(len(tiles(p)) != len(T) for _, p in it); grad = [[] for _ in it]
    for t in T:
        V = [phase(p, t[0]) * m for (_, p), m in zip(it, mul or [1] * len(it))]; h = V[0].shape[0]; o = t[4:7]; at = lambda q: [map_coordinates(x, ((q - o) / 2 - .25).T, order=1, mode="nearest") for x in V]; inn = lambda q: ((q >= o + 1) & (q < o + 2 * h - 2)).all(1); blk = (t[1], t[2] // 2, t[3] // 2)   # what is resampled for the errors: 2 x 2 neighbouring tiles
        j = np.flatnonzero(inn(P))
        for L in (10, 20):   # on one sheet: two points of one fibre, 60 and 120 voxels apart along it
            k = np.searchsorted(j, j + L); a = np.flatnonzero(k < len(j)); a = a[j[k[a]] == j[a] + L]; a = a[fid[j[a]] == fid[j[k[a]]]]
            for f in "HV":
                e = a[fam[fid[j[a]]] == f]
                if not len(e): continue
                A, B = P[j[e]], P[j[k[e]]]; nn = dirs((A + B) / 2); x = [v - u for u, v in zip(at(A), at(B))] + [((B - A) * nn).sum(1) / sp]; R.setdefault(f"{f}{6 * L}", {}).setdefault(blk, []).append([len(e)] + [(abs(v) > .5).sum() for v in x])
        if G is not None:   # on two sheets: points of two windings, their true difference 1 .. 6 turns, 20 - 110 voxels apart
            i = np.flatnonzero(inn(G["pts"] - org))
            if len(i) > 200:
                a, b = rng.choice(i, 6000), rng.choice(i, 6000); A, B, w = G["pts"][a] - org, G["pts"][b] - org, G["w"][b].astype(int) - G["w"][a]; r = np.linalg.norm(B - A, axis=1); f = (r > 20) & (r < 110) & (abs(w) >= 1) & (abs(w) <= 6); A, B, w = A[f], B[f], w[f]
                if len(w) > 50:
                    x = [v - u for u, v in zip(at(A), at(B))]; nn = dirs(A); c = dirs(B); c = c * np.sign((c * nn).sum(1) + 1e-9)[:, None]; x.append(((B - A) * (nn + c)).sum(1) / 2 / sp); u = np.ones(len(w))
                    x[-1] = x[-1] * np.sign((nn * np.median(nn * np.sign((nn * ((B - A) * w[:, None])).sum(1))[:, None], 0)).sum(1) + 1e-9)   # (the normals made to point one way, outwards)
                    x = [v * (1 if (abs(v - w) < .5).sum() >= (abs(v + w) < .5).sum() else -1) for v in x]; R.setdefault("turns", {}).setdefault(blk, []).append([len(w)] + [(~(abs(v - w) < .5)).sum() for v in x]); R.setdefault("kept", {}).setdefault(blk, []).append([abs(w).sum()] + [(v * np.sign(w)).sum() for v in x])
        else:   # how many turns the phase counts on a way of WALK voxels along the CT's own normal, begun anywhere: a phase that runs up and down again counts none, however steep it is
            p = o + rng.uniform(8, 2 * h - 8, (400, 3)); q, n0 = p.copy(), dirs(p)
            for _ in range(WALK // 2): m = dirs(np.clip(q, o + 1, o + 2 * h - 2)); n0 = m * np.sign((m * n0).sum(1) + 1e-9)[:, None]; q = q + 2 * n0
            f = inn(q) & inn(p) & (np.linalg.norm(q - p, axis=1) > .8 * WALK)   # (not where the way bends back)
            if f.sum() > 20: x = [np.abs(v - u) for u, v in zip(at(p[f]), at(q[f]))]; R.setdefault("kept", {}).setdefault(blk, []).append([f.sum() * WALK / sp] + [v.sum() for v in x] + [f.sum() * WALK / sp])
        for g, x in zip(grad, V): c = x[1:-1, 1:-1, 1:-1]; q = np.sqrt(((x[2:, 1:-1, 1:-1] - x[:-2, 1:-1, 1:-1]) / 4) ** 2 + ((x[1:-1, 2:, 1:-1] - x[1:-1, :-2, 1:-1]) / 4) ** 2 + ((x[1:-1, 1:-1, 2:] - x[1:-1, 1:-1, :-2]) / 4) ** 2); g.append(np.median(q))
    out = {"tiles": len(T), "missing": miss, "names": names, "step": [float(np.median(g) * sp) for g in grad] + [1.]}
    for q, r in R.items():
        X = np.array([np.sum(v, 0) for v in r.values()], float); B = rng.integers(0, len(X), (1000, len(X))); s = X[B].sum(1); s = s[:, 1:] / np.maximum(s[:, :1], 1); m = X[:, 1:].sum(0) / X[:, 0].sum(); out[q] = {"pairs": int(X[:, 0].sum()), "blocks": len(X), "share": m.tolist(), "err": s.std(0).tolist(), "diff": (m - m[0]).tolist(), "differr": (s - s[:, :1]).std(0).tolist()}
    return out
def equal(d, r, it, o):   # the second reading: every net's phase stretched until it counts one turn from a fibre to the next that runs the same way (tools/turns.py), then one sheet once more. A phase pressed flat gains nothing here
    import turns
    c = turns.count(d, r, it, False)["same"]; g = judge(d, np.array([int(r[c]) for c in "zyx"]), it, float(r["spacing"]), ctdirs(d, tuple(int(r[c]) for c in ("nz", "ny", "nx"))), [1 / max(t, .05) for t in c["turns"]]); o["next"] = {k: c[k] for k in ("pairs", "blocks", "turns", "err")}; o["equal"] = {q: g[q] for q in SHEET if q in g}
def tell(nm, o):
    print(f"\n{nm}: {o['tiles']} tiles" + (f"; {o['missing']} of the nets have others too" if o["missing"] else ""))
    if "next" in o: print("  turns from a fibre to the next its way, truly 1: " + "; ".join(f"{n} {k:.2f}+-{e:.2f}" for n, k, e in zip(o["names"], o["next"]["turns"], o["next"]["err"])))
    for q, t in (("H60", "one sheet, round, 60"), ("H120", "one sheet, round, 120"), ("V60", "one sheet, along, 60"), ("V120", "one sheet, along, 120"), ("turns", "two sheets, turns apart")):
        for t, r in ((t, o.get(q)), ("   with equal turns", o.get("equal", {}).get(q))):
            if r: print(f"  {t:26s}{r['pairs']:9d} pairs, {r['blocks']:2d} blocks: wrong " + "; ".join(f"{n} {a:.4f}+-{e:.4f}" + (f" ({d:+.4f}+-{f:.4f})" if i else "") for i, (n, a, e, d, f) in enumerate(zip(o["names"], r["share"], r["err"], r["diff"], r["differr"]))))
    if "kept" in o: print("  turns kept" + ("" if "turns" in o else f", on {WALK} voxels along the normal") + ": " + "; ".join(f"{n} {k:.2f}" for n, k in zip(o["names"], o["kept"]["share"])))
    print("  phase's step x the CT's spacing: " + "; ".join(f"{n} {k:.2f}" for n, k in zip(o["names"], o["step"])))
def rung(o, i):   # net i against the first, on one rung: +1 won, -1 lost, -2 lost by more than a quarter of the first's figure or by losing the turns, 0 neither
    nm = o["names"]; y = next((k for k, n in enumerate(nm) if n.startswith("v3")), 0); d = lambda q: (o[q]["diff"][i], 2 * o[q]["differr"][i]); far = [q for q in ("H120", "V120") if q in o]; L = [q for q in ("H60", "H120", "V60", "V120", "turns") if q in o]
    if "kept" in o and o["kept"]["share"][i] < .8 * o["kept"]["share"][y]: return -2
    up, down = [d(q)[0] < -d(q)[1] for q in L], [d(q)[0] > d(q)[1] for q in L]; w = [d(q)[0] < -d(q)[1] for q in far]; l = [d(q)[0] > d(q)[1] for q in far]
    if far and all(w) and not any(down): return 1
    if far and all(l) and not any(up): return -2 if any(o[q]["share"][i] > 1.25 * o[q]["share"][0] for q in far) else -1
    return 0
def verdict(J, say=True, eq=False):   # {net: +1 the ladder won, -1 lost, 0 neither}, against the first. eq: by the second reading, which decides nothing
    if eq: J = {k: {**o, **o["equal"]} for k, o in J.items() if "equal" in o}
    if not J: return {}
    V = {}; names = next(iter(J.values()))["names"]
    for n in names[1:]:
        r = {k: rung(o, o["names"].index(n)) for k, o in J.items() if n in o["names"] and o["names"][0] == names[0]}; w, l = sum(v > 0 for v in r.values()), sum(v < 0 for v in r.values()); V[n] = 1 if w > l and -2 not in r.values() else -1 if l > w else 0
        if say: print(("with equal turns: " if eq else "verdict: ") + f"{n} against {names[0]}: " + ", ".join(f"{k} {({1: 'won', 0: 'even', -1: 'lost', -2: 'LOST'})[v]}" for k, v in r.items()) + f": the ladder is {({1: 'won', 0: 'not won', -1: 'lost'})[V[n]]}" + ("" if len(r) == len(rows()) else f" (only {len(r)} of {len(rows())} rungs)"))
    if say and not eq: verdict(J, eq=True)
    return V
def ctdirs(d, n):
    from measure import Dirs
    u = np.memmap(d + "/ct.u8", np.uint8, "r", shape=n); f = d + "/dirs.npz"
    if not os.path.exists(f):
        J = {}; D0 = 64   # slab by slab: the whole box's gradients do not fit
        for a in range(0, n[0], D0):
            p, q = max(a - 16, 0), min(a + D0 + 16, n[0]); D = Dirs(u[p:q].astype(np.float32)); [J.setdefault(f"{i}{j}", []).append(x[(a - p) // 2:(min(a + D0, n[0]) - p) // 2].astype(np.float16)) for (i, j), x in D.J.items()]
        np.savez(f, **{k: np.concatenate(v) for k, v in J.items()})
    Z = np.load(f); D = Dirs.__new__(Dirs); D.J = {(int(k[0]), int(k[1])): Z[k] for k in Z.files}; D.h = np.array(D.J[0, 0].shape); return lambda p: D(p)[0]
def main():
    A = sys.argv[1:]; op = lambda k, d: A.pop(A.index(k) + 1) if k in A else d; only, js = op("--only", None), op("--json", None); A = [a for a in A if not a.startswith("--")]
    if A[:1] == ["prep"] and len(A) > 1:
        for r in rows():
            if len(A) > 2 and r["name"] not in A[2:]: continue
            d = f"{A[1]}/{r['name']}"; os.makedirs(d, exist_ok=True)
            if not os.path.exists(d + "/fib.npz"): fibres(r, d)
            if r["sheets"] == "1" and not os.path.exists(d + "/sheets.npz"): sheets(r, d)
    elif A[:1] == ["score"] and len(A) > 2:
        it = [((n.strip("=") or os.path.basename(p.rstrip("/"))), p) for n, _, p in (v.rpartition("=") for v in A[2:])]; J = {}
        for r in rows():
            if only and r["name"] not in only.split(","): continue
            d = f"{A[1]}/{r['name']}"; have = [(n, f"{p}/{r['name']}") for n, p in it if os.path.isdir(f"{p}/{r['name']}")]
            if not have: continue
            J[r["name"]] = o = judge(d, np.array([int(r[c]) for c in "zyx"]), have, float(r["spacing"]), ctdirs(d, tuple(int(r[c]) for c in ("nz", "ny", "nx")))); equal(d, r, have, o); tell(r["name"], o)
        if J: print(); verdict(J)
        if js: json.dump(J, open(js, "w"), indent=1)
    elif A[:1] == ["verdict"] and len(A) == 2: verdict(json.load(open(A[1])))
    elif A == ["test"]:
        import tempfile
        rng = np.random.default_rng(0); sp = 16.; t = tempfile.mkdtemp(); S = 192   # flat sheets across x, a turn every 16 voxels; fibres on them, windings on them
        z = np.arange(30) * 6.; fib = [np.stack([z, np.full(30, y), np.full(30, x * sp + 8)], 1) if v else np.stack([np.full(30, y), z, np.full(30, x * sp + 8)], 1) for x in range(1, 11) for y in range(10, 180, 10) for v in (0, 1)]; org = np.array([1000, 2000, 3000])
        np.savez(t + "/fib.npz", pts=np.concatenate(fib) + org, off=np.arange(len(fib) + 1) * 30, fam=np.array(["H", "V"] * (len(fib) // 2))); q = rng.uniform(2, 188, (8000, 3)); w = rng.integers(0, 11, 8000); q[:, 2] = w * sp + 8; np.savez(t + "/sheets.npz", pts=q + org, w=w)
        g = (np.arange(S // 2) * 2 + .5) ; x = np.broadcast_to(g / sp, (S // 2,) * 3); zz = np.broadcast_to(g[:, None, None], x.shape)
        for nm, ph in (("true", x), ("turned", 7 - x), ("flat", 0 * x), ("slip", x + 1.2 * (zz > 96)), ("lost", x * .5), ("zigzag", .49 * np.abs((x / .7) % 2 - 1))):
            os.makedirs(f"{t}/{nm}"); open(f"{t}/{nm}/tiles.tsv", "w").write("idx gz gy gx oz oy ox\n0 0 0 0 0 0 0\n"); b = np.zeros(ph.size * 4, np.uint8); b[:2 * ph.size] = np.rint(ph * 2048).astype("<i2").ravel().view(np.uint8); b.tofile(f"{t}/{nm}/t0000000.bin")
        N = ("true", "turned", "flat", "slip", "lost", "zigzag"); o = judge(t, org, [(n, f"{t}/{n}") for n in N], sp, lambda p: np.tile([0., 0, 1], (len(p), 1))); tell("test", o); s = lambda k: np.array(o[k]["share"]); ok = s("V120")[[0, 1, 2, 5, 6]].max() == 0 and s("V120")[3] == 1 and abs(s("V60")[3] - 10 / 19) < 1e-6 and s("H120").max() == 0 and s("turns")[[0, 1, 6]].max() == 0 and s("turns")[2] == 1 and s("turns")[3] > .2 and s("turns")[4] > .7 and abs(s("kept")[[0, 1, 6]] - 1).max() < .01 and abs(s("kept")[4] - .5) < .01 and abs(s("kept")[2]) < .01
        lean = lambda n: [(n, f"{t}/{n}")]; ph = x * .4 + .45 * (zz > 96); b = np.zeros(ph.size * 4, np.uint8); os.makedirs(f"{t}/squashed"); shutil.copy(f"{t}/true/tiles.tsv", f"{t}/squashed"); b[:2 * ph.size] = np.rint(ph * 2048).astype("<i2").ravel().view(np.uint8); b.tofile(f"{t}/squashed/t0000000.bin")   # a slip hidden by a phase pressed flat: seen once the turns are made equal
        up = lambda p: np.tile([0., 0, 1], (len(p), 1)); ok &= judge(t, org, lean("squashed"), sp, up)["V120"]["share"][0] == 0 and judge(t, org, lean("squashed"), sp, up, [1 / .4])["V120"]["share"][0] == 1
        # without windings to go by (rungs 3 to 5): a phase that never counts a turn loses, though it is right on every fibre; and the rule itself, on figures made up for it
        os.remove(t + "/sheets.npz"); o2 = judge(t, org, [(n, f"{t}/{n}") for n in N], sp, lambda p: np.tile([0., 0, 1], (len(p), 1))); tell("no windings", o2); k = np.array(o2["kept"]["share"]); g = [rung(o2, i) for i in range(1, len(N))]
        ok &= abs(k[[0, 1, 6]] - 1).max() < .03 and k[2] < .01 and k[5] < .2 and abs(k[4] - .5) < .02 and g[0] == 0 and g[1] == g[3] == g[4] == -2
        f = lambda d, kp=1.: {"names": ["v3", "new"], **{q: {"share": [.2, .2 + d], "diff": [0, d], "differr": [0, .01]} for q in ("H60", "H120", "V60", "V120")}, "kept": {"share": [1, kp]}}; vd = lambda *r: verdict({str(i): x for i, x in enumerate(r)}, False)["new"]
        ok &= [rung(f(d), 1) for d in (-.05, -.01, .03, .1)] == [1, 0, -1, -2] and rung(f(-.05, .7), 1) == -2 and vd(f(-.05), f(-.05), f(.03)) == 1 and vd(f(-.05), f(-.05), f(.1)) == 0 and vd(f(-.05), f(.03), f(.03)) == -1
        shutil.rmtree(t); print("ladder test", "ok" if ok else "FAILED"); sys.exit(not ok)
    else: sys.exit(__doc__)
if __name__ == "__main__": main()
