"""vcbox.py ZARR LEVEL Z Y X NZ NY NX OUT [--threads N (6)]: a box of a volcomp zarr on dl.ash2txt.org as a small zarr of its own, its 128^3 chunks copied as stored
(nt_arr reads it; tools/box.sh makes it raw). ZARR: SCROLL/volumes/NAME.zarr under the server's community-uploads/forrest/volcomp. The box is in that level's voxels
and is widened to whole chunks; OUT/box.txt says where it lies. REFUSED: a box that touches the 3D Ink Detection Prize's reserved regions (the highest-z third of the 13
Grand Prize volumes, also in their new reconstructions, and every other scan of those scrolls), PHerc0332 (the test scroll; --test allows it) and the DLS scans of the first five scrolls, but for one: PHerc0172 in its new reconstruction, released for training by the project's owner."""
import json, os, struct, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
B = "https://dl.ash2txt.org/community-uploads/forrest/volcomp/"
# scroll: (the listed scan, its z at level 0, where its reserved third starts); the prize's own list
GP = {"PHerc0125": ("20250821151825", 13893), "PHerc0191": ("20250821151635", 12651), "PHerc0211": ("20250821151803", 12944), "PHerc0257": ("20250821151750", 12581), "PHerc0268": ("20251110183117", 9888),
      "PHerc0358": ("20250821151737", 9829), "PHerc0800": ("20250521135224", 16198), "PHerc0813": ("20250821151723", 11328), "PHerc0826": ("20250821151701", 11280), "PHerc1203": ("20250820131727", 12651),
      "PHerc1218": ("20250521120456", 15498), "PHerc1447": ("20250521151220", 16198), "PHerc1545": ("20250821151648", 13974)}
# the same scans built anew (vctomo, December 2026): their z where the reserved third starts. The old bar carried over by the scan's own registration, less 100 slices; where that is not measured yet, the old bar less 400 (shifts seen: under 40)
NEW = {"PHerc0125": ("20261223220532", 13828), "PHerc0211": ("20261223201402", 12877), "PHerc0358": ("20261223203033", 9717), "PHerc0813": ("20261223203449", 11254), "PHerc1447": ("20261223155235", 16072),
       "PHerc0191": ("20261223220531", 12251), "PHerc0257": ("20261223202814", 12181), "PHerc0268": ("20261223214137", 9488), "PHerc1203": ("20261223201356", 12251), "PHerc1218": ("20261223210333", 15098)}
def allowed(z, lv, z1, test):
    s, v = z.split("/")[0], z.split("/")[-1]
    if s in GP and not any(v.startswith(g[0] + "-") and z1 << lv <= g[1] for g in (GP[s], NEW.get(s, ("none", 0)))): return "reserved by the prize"
    if s == "PHerc0172" and v.startswith("20261206143101-7.910um-53keV-vctomo"): return None
    if s in ("PHercParis4", "PHercParis3", "PHerc0332", "PHerc1667", "PHerc0172") and not any(k in v for k in ("0.2m-78keV", "0.2m-137keV", "0.2m-59keV", "11.0m-")): return "a DLS scan, or not known to be an ESRF one"
    if s == "PHerc0332" and not test: return "the test scroll"
def get(u, a=None, n=None):
    h = {"User-Agent": "zarr-fetch"}
    if a is not None: h["Range"] = f"bytes={a}-{a + n - 1}" if a >= 0 else f"bytes={a}"
    for t in range(8):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers=h), timeout=60) as r:
                b = r.read()
                if n is None or len(b) == n: return b
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): return None
        except OSError: pass
        time.sleep(min(2 ** t, 20))
    raise SystemExit("gave up on " + u)
def crc32c(b):
    c = 0xffffffff
    for x in b:
        c ^= x
        for _ in range(8): c = c >> 1 ^ (0x82f63b78 if c & 1 else 0)
    return c ^ 0xffffffff
def main():
    a = sys.argv[1:]; nt = 6; test = "--test" in a
    if test: a.remove("--test")
    if "--threads" in a: i = a.index("--threads"); nt = int(a[i + 1]); del a[i:i + 2]
    z, lv = a[0].strip("/"), int(a[1]); o = list(map(int, a[2:5])); n = list(map(int, a[5:8])); out = a[8]; U = f"{B}{z}/{lv}"
    M = json.loads(get(U + "/zarr.json")); S = M["chunk_grid"]["configuration"]["chunk_shape"][0]; C = M["codecs"][0]["configuration"]["chunk_shape"][0]; K = S // C; ib = K ** 3 * 16 + 4
    lo = [v // C for v in o]; hi = [min(-(-(p + q) // C), -(-s // C)) for p, q, s in zip(o, n, M["shape"])]
    if min(h - l for h, l in zip(hi, lo)) < 1 or min(o) < 0: raise SystemExit("the box is outside the scan")
    if why := allowed(z, lv, hi[0] * C, test): raise SystemExit(f"{z} z {lo[0] * C}-{hi[0] * C} at level {lv}: {why}")
    m = [h - l for h, l in zip(hi, lo)]; idx, mu, tot, t0 = {}, threading.Lock(), [0], time.time()
    def index(k):
        b = get(f"{U}/c/{k[0]}/{k[1]}/{k[2]}", -ib); idx[k] = b and struct.unpack(f"<{K ** 3 * 2}Q", b[:-4])
    L = [(i, j, l) for i in range(m[0]) for j in range(m[1]) for l in range(m[2])]; g = lambda c: tuple(v + w for v, w in zip(c, lo)); parts = {}
    def one(c):
        q = g(c); k = tuple(v // K for v in q); r = [v % K for v in q]; e = idx[k]; i = (r[0] * K + r[1]) * K + r[2]
        if not e or e[2 * i] == 2 ** 64 - 1: return
        b = get(f"{U}/c/{k[0]}/{k[1]}/{k[2]}", e[2 * i], e[2 * i + 1])
        with mu: parts[c] = b; tot[0] += len(b)
    with ThreadPoolExecutor(nt) as ex: list(ex.map(index, sorted({tuple(v // K for v in g(c)) for c in L}))); list(ex.map(one, L))
    os.makedirs(out, exist_ok=True); M["shape"] = [v * C for v in m]; json.dump(M, open(out + "/zarr.json", "w"))
    for s in sorted({tuple(v // K for v in c) for c in L}):
        I, D, at = [2 ** 64 - 1] * (2 * K ** 3), [], 0
        for c in L:
            if tuple(v // K for v in c) == s and c in parts: i = ((c[0] % K) * K + c[1] % K) * K + c[2] % K; I[2 * i], I[2 * i + 1] = at, len(parts[c]); D.append(parts[c]); at += len(parts[c])
        if D: p = f"{out}/c/{s[0]}/{s[1]}"; os.makedirs(p, exist_ok=True); b = struct.pack(f"<{len(I)}Q", *I); open(f"{p}/{s[2]}", "wb").write(b"".join(D) + b + struct.pack("<I", crc32c(b)))
    open(out + "/box.txt", "w").write(f"{z} level {lv} at {lo[0] * C} {lo[1] * C} {lo[2] * C} size {m[0] * C} {m[1] * C} {m[2] * C}\n")
    print(open(out + "/box.txt").read().strip(), f"{len(parts)}/{len(L)} chunks, {tot[0] / 1e6:.1f} MB, {time.time() - t0:.0f} s", flush=True)
if __name__ == "__main__": main()
