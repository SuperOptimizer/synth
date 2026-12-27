"""places.py OUT.tsv [--ranks 7,12] [--procs 4] [--scans STYLE ..]    new places for data/painter.tsv, drawn by chance, the same for the same list: lines rank scroll volume level um z y x side place style, only through realbox.py and so vcbox.py's rule, each scan from its best source
A scan is looked at three levels coarser, in chunks that are 1024 voxels wide at the level of the boxes. Chunks are drawn from its whole height below the reserved third; in each one box of 384^3 at a random place on the 128 grid, more only where a scan is too small. It counts if three
tenths of what is not masked and more are papyrus (over half way between the scan's own two levels) and no more than half lies outside the scan: 'edge' where over a twentieth does, else 'inside'. Foam and the scroll's case are bright as well:
look at the boxes. (The list on main was drawn with a quarter of the whole box, and 20 boxes were struck out by eye.)"""
import os, shutil, sys, zlib
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import numpy as np, critic as C, realbox as R; R.BEST = True; R.print = lambda *a, **k: None   # it names every chunk
from vcbox import allowed
from concurrent.futures import ThreadPoolExecutor
def s8(r, u): return round(u, 3) == 8.139 or r["scroll"] == "PHercMAN5"   # wrapped pieces, and one with a bright filler: their boxes were picked by eye, none is drawn
def scans():   # the scan to draw from at 8 to 10 um a voxel: the new reconstruction where there is one, else the old one; those of 2 to 2.5 um at level 2 as well
    T = [r for r in R.table("real.tsv") if "paint" in r["use"].split(",")]; um = lambda r: float(r["volume"].split("-")[1][:-2]); new = {r["scroll"] for r in T if "vctomo" in r["volume"]}; out = []
    for r in T:
        u = um(r); lv = 0 if 7.8 <= u <= 10.5 else 2 if 2 <= u <= 2.6 else None
        if s8(r, u): continue
        if lv is None or lv == 0 and r["scroll"] in new and "vctomo" not in r["volume"]: continue
        out.append((r["scroll"], r["volume"], lv, u * 2 ** lv, [int(r[k]) for k in ("nz", "ny", "nx")], f"{r['scroll']}_{r['volume'][:8]}_L{lv}"))
    return out
def draw(q):
    (s, v, lv, um, n, st), (a, b), tmp = q; z = f"{s}/volumes/{v}"; m = [-(-k // 2 ** lv) // 1024 + 1 for k in n]; g = np.random.default_rng(zlib.crc32(st.encode())); K = [k for k in np.ndindex(*m) if not allowed(z, lv + 3, (k[0] + 1) * 128, False)]
    have = [[int(r[k]) for k in 'zyx'] for r in R.table('painter.tsv') if r['volume'] == v and r['level'] == str(lv) and int(r['rank']) < a]   # the list's own boxes of lower rank are kept clear of
    hist, need, out, wait, seen, kept = np.zeros(256), b - a + 1, [], [], 0, []; g2 = g.random((len(K), 40, 3)); I = [int(i) for i in g.permutation(len(K))]
    def look(i):   # one coarse chunk, None where there is nothing
        k = K[i]; o = [x * 128 for x in k]; w = [min(128, -(-x // 2 ** (lv + 3)) - p) for x, p in zip(n, o)]; d = f"{tmp}/{st}-{i}"
        if min(w) < 48: return None
        try: R.box(z, lv + 3, o, w, d)
        except SystemExit as e:
            if "gave up" in str(e) or "refused" in str(e) and "outside" not in str(e): raise
        c = np.fromfile(d + "/ct.u8", "u1").reshape(w) if os.path.exists(d + "/ct.u8") else None; shutil.rmtree(d, ignore_errors=True); return None if c is None or (c > 0).mean() < .05 else c
    def judge(i, c, cut):   # a place in it that meets no other, or None
        t = [(x - 48) // 16 + 1 for x in c.shape]
        for y in g2[i] if not any(o[0] == K[i] for o in out) else g.random((40, 3)):
            p = [int(q * e) for q, e in zip(y, t)]; b3 = c[tuple(slice(16 * e, 16 * e + 48) for e in p)]; no = (b3 == 0).mean()
            if (b3 > cut).mean() >= .3 * (1 - no) and no <= .5 and not any(all(abs(1024 * (u - v) + 128 * (w - x)) < 384 for u, v, w, x in zip(o[0], K[i], o[1], p)) for o in out) and not any(all(abs(1024 * u + 128 * w - x) < 384 for u, w, x in zip(K[i], p, o)) for o in have): return K[i], p, no
    with ThreadPoolExecutor(6) as ex:   # in the order drawn, so that the answer does not hang on which comes first
        for q in range(0, len(I), 6):
            new = [(i, c) for i, c in zip(I[q:q + 6], ex.map(look, I[q:q + 6])) if c is not None]; seen += len(new); wait += new; kept += new
            for i, c in new: hist += np.bincount(c.ravel(), minlength=256) * (np.arange(256) > 0)
            if seen < 6 and q + 6 < len(I): continue
            cut = sum(C.levels(hist)) / 2; [out.append(x) for i, c in wait if (x := judge(i, c, cut))]; wait = []
            if len(out) >= need: break
    for i, c in kept * 12 if len(out) < need else []:   # a small scan: more than one in a chunk
        if len(out) < need and (x := judge(i, c, cut)): out.append(x)
    return st, seen, [f"{a + i}\t{s}\t{v}\t{lv}\t{um:.3f}\t" + "\t".join(str(1024 * x + 128 * y) for x, y in zip(k, p)) + f"\t384\t{'edge' if no > .05 else 'inside'}\t{st}" for i, (k, p, no) in enumerate(out[:need])]
if __name__ == "__main__":
    from multiprocessing import Pool
    A = sys.argv[1:]; out = A[0] if A and A[0][0] != "-" else sys.exit(__doc__); want = C.arg(A, "--scans", [], True); r = tuple(int(x) for x in C.arg(A, "--ranks", "7,12").split(",")); J = [(q, r, out + ".tmp") for q in scans() if not want or q[5] in want]; L = []
    with Pool(int(C.arg(A, "--procs", 4)), maxtasksperchild=2) as p:
        for st, n, x in p.imap(draw, J, 1): print(st, f"{n} chunks looked at, {len(x)} places", flush=True); L += x
    L.sort(key=lambda x: (int(x.split("\t")[0]), x.split("\t")[1:])); open(out, "w", newline="\n").write("\n".join(L) + "\n"); shutil.rmtree(out + ".tmp", ignore_errors=True)
