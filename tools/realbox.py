"""realbox.py box SCROLL/volumes/VOLUME LEVEL Z Y X NZ NY NX OUT    a box of real CT, only through tools/vcbox.py, which refuses reserved regions, PHerc0332 and the DLS scans: OUT/ct.u8 (raw u8, z y x) and OUT/box.txt
realbox.py painter RANKS OUTDIR [STYLE..]                         the boxes of data/painter.tsv up to rank RANKS, or 10-12 (of those styles): OUTDIR/STYLE_rN
realbox.py ladder OUTDIR [NAME..]                                 the development boxes of data/ladder.tsv: OUTDIR/NAME. For scoring only: no net trains on them, the painter neither
  --raw before OUTDIR (box, painter, ladder)                      the organisers' own scan from their open bucket, not the volcomp copy (q 8: detail under some 4 voxels is lost). A scan that is not open there is left out and listed at the end
  --best instead of --raw                                         each scan from its best source: the organisers' own where it is open, else a volcomp copy of q 2 or finer; one coarser than that is refused. --jobs N: so many boxes at a time
realbox.py check                                                  every row of data/painter.tsv, data/ladder.tsv and data/real.tsv against vcbox.py's rule and against each other; exit 1 if one is not allowed
box.txt says "real SCROLL/VOLUME level L", never "scroll NAME": the unrolling nets' loader wants a "scroll" line and refuses these. Needs out/ctbox (sh build.sh ctbox with NWC set), or CTBOX."""
import json, os, shutil, subprocess, sys, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
H = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(H, "..", "data"); sys.path.insert(0, H)
from vcbox import allowed, GP
def table(f):
    L = [l.rstrip("\n").split("\t") for l in open(os.path.join(D, f), encoding="utf-8") if l.strip() and l[0] != "#"]; return [dict(zip(L[0], r)) for r in L[1:]]
BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"; RAW, BEST = "--raw" in sys.argv, "--best" in sys.argv; META, SHUT = {}, {}
def get(u, part=None):
    """the object, or None where there is none; part: only (first byte, how many)"""
    for t in range(8):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "zarr-fetch"} | ({"Range": f"bytes={part[0]}-{part[0] + part[1] - 1}"} if part else {})), timeout=60) as r:
                b = r.read()
                if len(b) == int(r.headers["Content-Length"]): return b
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): return None
        except OSError: pass
        time.sleep(min(2 ** t, 20))
    sys.exit("gave up on " + u)
def rawbox(z, lv, o, n, out):
    """whole chunks of 128^3 as they lie in the bucket, cut to the box; the rule first, for the chunks as widened"""
    import numpy as np
    lo, hi = [v // 128 for v in o], [-(-(v + k) // 128) for v, k in zip(o, n)]
    if why := allowed(z, lv, hi[0] * 128, False): sys.exit(f"refused: {z} level {lv} up to z {hi[0] * 128}: {why}")
    u = f"{BUCKET}{z}/{lv}"
    if u not in META: b = get(u + "/.zarray"); META[u] = b and json.loads(b)
    m = META[u]
    if not m: SHUT[out] = "not open"; return False
    if m["chunks"] != [128] * 3 or m["dtype"] != "|u1" or m["compressor"] or m.get("dimension_separator") != "/": SHUT[out] = "open, but not raw chunks of 128^3"; return False
    if any(h * 128 > -(-s // 128) * 128 for h, s in zip(hi, m["shape"])): sys.exit(f"{z}: the box is outside the scan")
    a = np.zeros([(h - l) * 128 for h, l in zip(hi, lo)], np.uint8); K = [(i, j, k) for i in range(lo[0], hi[0]) for j in range(lo[1], hi[1]) for k in range(lo[2], hi[2])]
    def one(k):
        b = get(f"{u}/{k[0]}/{k[1]}/{k[2]}"); s = tuple(slice((v - l) * 128, (v - l + 1) * 128) for v, l in zip(k, lo))
        if b is None: return 0
        if len(b) != 128 ** 3: sys.exit(f"{u}: a chunk of {len(b)} bytes")
        a[s] = np.frombuffer(b, np.uint8).reshape(128, 128, 128); return 1
    with ThreadPoolExecutor(32) as e: got = sum(e.map(one, K))
    if not got: SHUT[out] = "no chunk there"; return False
    s = tuple(slice(p - l * 128, p - l * 128 + q) for p, l, q in zip(o, lo, n)); a[s].tofile(out + "/ct.u8.part"); os.replace(out + "/ct.u8.part", out + "/ct.u8"); print(f"{got} of {len(K)} chunks", end=" "); return True
def rawopen(z, lv):
    u = f"{BUCKET}{z}/{lv}"
    if u not in META: b = get(u + "/.zarray"); META[u] = b and json.loads(b)
    m = META[u]; return bool(m) and m["chunks"] == [128] * 3 and m["dtype"] == "|u1" and not m["compressor"] and m.get("dimension_separator") == "/"
def quality(z, lv):
    import vcbox; b = vcbox.get(f"{vcbox.B}{z}/{lv}/zarr.json"); return float(json.loads(b)["codecs"][0]["configuration"]["codecs"][0]["configuration"]["q"]) if b else None
def rawlayer(z, lv, k):
    """layer k of the whole scan at that level, y x: only those 16 KB of each chunk are fetched. The rule first, for the whole chunk's height; None where the scan is not open as raw chunks"""
    import numpy as np
    if why := allowed(z, lv, (k // 128 + 1) * 128, False): sys.exit(f"refused: {z} level {lv} up to z {(k // 128 + 1) * 128}: {why}")
    u = f"{BUCKET}{z}/{lv}"; b = get(u + "/.zarray"); m = b and json.loads(b)
    if not m or m["chunks"] != [128] * 3 or m["dtype"] != "|u1" or m["compressor"] or m.get("dimension_separator") != "/" or not 0 <= k < m["shape"][0]: return None
    ny, nx = (-(-v // 128) for v in m["shape"][1:]); a = np.zeros((ny * 128, nx * 128), np.uint8); at = k % 128 * 16384
    def one(q):
        b = get(f"{u}/{k // 128}/{q[0]}/{q[1]}", (at, 16384))
        if b is not None: a[q[0] * 128:q[0] * 128 + 128, q[1] * 128:q[1] * 128 + 128] = np.frombuffer(b, np.uint8).reshape(128, 128)
    with ThreadPoolExecutor(32) as e: list(e.map(one, [(y, x) for y in range(ny) for x in range(nx)]))
    return a[:m["shape"][1], :m["shape"][2]]
def volbox(z, lv, o, n, out):
    x = next((p for p in (os.environ.get("CTBOX"), H + "/../out/ctbox.exe", H + "/../out/ctbox") if p and os.path.exists(p)), None) or sys.exit("no out/ctbox: NWC=.. sh build.sh ctbox")
    os.makedirs(out, exist_ok=True); r = subprocess.run([sys.executable, H + "/vcbox.py", z, str(lv), *map(str, o), *map(str, n), out + "/z.zarr"], capture_output=True, text=True)
    if r.returncode: sys.exit("refused or failed: " + r.stderr.strip())
    a = [int(v) for v in open(out + "/z.zarr/box.txt").read().split(" at ")[1].split()[:3]]   # widened to whole chunks: cut back
    subprocess.run([os.path.abspath(x), out + "/z.zarr", *(str(p - q) for p, q in zip(o, a)), *map(str, n), out + "/ct.part"], check=True); os.replace(out + "/ct.part", out + "/ct.u8"); shutil.rmtree(out + "/z.zarr")
def box(z, lv, o, n, out):
    if os.path.exists(out + "/ct.u8") and os.path.getsize(out + "/ct.u8") == n[0] * n[1] * n[2]: return
    raw = RAW or BEST and rawopen(z, lv); q = None if raw or not BEST else quality(z, lv)
    if BEST and not raw and (q is None or q > 2): sys.exit(f"refused: {z} level {lv} is not open raw, and its volcomp copy " + ("is not there" if q is None else f"has q {q:g}, coarser than 2"))
    if raw:
        os.makedirs(out, exist_ok=True)
        if not rawbox(z, lv, o, n, out): print(f"LEFT OUT {out}: {SHUT[out]}", flush=True); return
    else: volbox(z, lv, o, n, out)
    s, v = z.split("/volumes/"); um = float(v.split("-")[1][:-2]) * 2 ** lv
    open(out + "/box.txt", "w").write(f"um {um:.4f}\norg {' '.join(f'{p * um / 1000:.4f}' for p in o)}\nn {' '.join(map(str, n))}\nreal {s}/{v} level {lv}\nat {' '.join(map(str, o))}\n{'source raw' if raw else 'source volcomp' + (f' q {q:g}' if q else '')}\n"); print(out, flush=True)
def row(r): return f"{r['scroll']}/volumes/{r['volume']}", int(r["level"]), [int(r[k]) for k in "zyx"]
def newer(r): return r if r.get("ct_volume", "-") == "-" else {**r, "volume": r["ct_volume"], "z": r["cz"], "y": r["cy"], "x": r["cx"]}   # a ladder box in the newer reconstruction, where it has one
def main():
    a = [v for v in sys.argv[1:] if v not in ("--raw", "--best")]; jobs = 1
    if "--jobs" in a: i = a.index("--jobs"); jobs = int(a[i + 1]); del a[i:i + 2]
    if a[:1] == ["box"] and len(a) == 10: box(a[1].strip("/"), int(a[2]), list(map(int, a[3:6])), list(map(int, a[6:9])), a[9])
    elif a[:1] == ["painter"] and len(a) > 2:
        lad = {r["scroll"] for r in table("real.tsv") if "ladder" in r["use"] or r["use"] == "sealed"} | {r["scroll"] for r in table("ladder.tsv")}
        if x := [r["scroll"] for r in table("painter.tsv") if r["scroll"] in lad or r["scroll"] == "PHerc0332"]: sys.exit(f"refused: data/painter.tsv has boxes of {x}")
        def one(r): z, lv, o = row(r); box(z, lv, o, [int(r["side"])] * 3, f"{a[2]}/{r['style']}_r{r['rank']}")
        lo, hi = ([1] + [int(v) for v in a[1].split("-")])[-2:]   # RANKS: 6, or 10-12
        with ThreadPoolExecutor(jobs) as e: list(e.map(one, [r for r in table("painter.tsv") if lo <= int(r["rank"]) <= hi and (len(a) == 3 or r["style"] in a[3:])]))
    elif a[:1] == ["ladder"] and len(a) > 1:
        for r in table("ladder.tsv"):
            if len(a) == 2 or r["name"] in a[2:]: z, lv, o = row(newer(r)); box(z, lv, o, [int(r[k]) for k in ("nz", "ny", "nx")], f"{a[1]}/{r['name']}")
    elif a == ["check"]:
        bad = []; P, L, R = table("painter.tsv"), table("ladder.tsv"), table("real.tsv"); lad = {r["scroll"] for r in R if "ladder" in r["use"]}; seal = {r["scroll"] for r in R if r["use"] == "sealed"}
        for r in P:
            z, lv, o = row(r); why = allowed(z, lv, -(-(o[0] + int(r["side"])) // 128) * 128, False) or ("a ladder scroll" if r["scroll"] in lad else None) or ("the sealed scroll" if r["scroll"] in seal else None) or ("off the chunks" if any(v % 128 for v in o) else None); bad += [(z, o, why)] if why else []
        for r in L + [newer(r) for r in L if newer(r) is not r]: z, lv, o = row(r); why = (None if r["scroll"] in lad else "not a ladder scroll in real.tsv") or allowed(z, lv, -(-(o[0] + int(r["nz"])) // 128) * 128, False) or ("a Grand Prize scroll" if r["scroll"] in GP else None); bad += [(z, o, why)] if why else []
        for r in R:
            if r["scroll"] == "PHerc0332" or ("ladder" in r["use"] and "paint" in r["use"]) or ("out" in r["use"].split(",")) and "fit" in r["use"].split(","): bad.append((r["scroll"], r["use"]))
        print(f"{len(P)} painter boxes of {len({r['scroll'] for r in P})} scrolls, {len(L)} ladder boxes, {len(R)} scans: {len(bad)} not allowed", *bad, sep="\n"); sys.exit(bool(bad))
    else: sys.exit(__doc__)
if __name__ == "__main__":
    main()
    if RAW: print(f"{len(SHUT)} boxes left out, not open as raw", *(f"  {k}: {v}" for k, v in SHUT.items()), sep="\n")
