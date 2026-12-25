"""realbox.py box SCROLL/volumes/VOLUME LEVEL Z Y X NZ NY NX OUT    a box of real CT, only through tools/vcbox.py, which refuses reserved regions, PHerc0332 and the DLS scans: OUT/ct.u8 (raw u8, z y x) and OUT/box.txt
realbox.py painter RANKS OUTDIR [STYLE..]                         the boxes of data/painter.tsv up to rank RANKS (of those styles): OUTDIR/STYLE_rN
realbox.py ladder OUTDIR [NAME..]                                 the development boxes of data/ladder.tsv: OUTDIR/NAME. For scoring only: no net trains on them, the painter neither
realbox.py check                                                  every row of data/painter.tsv, data/ladder.tsv and data/real.tsv against vcbox.py's rule and against each other; exit 1 if one is not allowed
box.txt says "real SCROLL/VOLUME level L", never "scroll NAME": the unrolling nets' loader wants a "scroll" line and refuses these. Needs out/ctbox (sh build.sh ctbox with NWC set), or CTBOX."""
import os, shutil, subprocess, sys
H = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(H, "..", "data"); sys.path.insert(0, H)
from vcbox import allowed, GP
def table(f):
    L = [l.rstrip("\n").split("\t") for l in open(os.path.join(D, f), encoding="utf-8") if l.strip() and l[0] != "#"]; return [dict(zip(L[0], r)) for r in L[1:]]
def box(z, lv, o, n, out):
    if os.path.exists(out + "/ct.u8") and os.path.getsize(out + "/ct.u8") == n[0] * n[1] * n[2]: return
    x = next((p for p in (os.environ.get("CTBOX"), H + "/../out/ctbox.exe", H + "/../out/ctbox") if p and os.path.exists(p)), None) or sys.exit("no out/ctbox: NWC=.. sh build.sh ctbox")
    os.makedirs(out, exist_ok=True); r = subprocess.run([sys.executable, H + "/vcbox.py", z, str(lv), *map(str, o), *map(str, n), out + "/z.zarr"], capture_output=True, text=True)
    if r.returncode: sys.exit("refused or failed: " + r.stderr.strip())
    a = [int(v) for v in open(out + "/z.zarr/box.txt").read().split(" at ")[1].split()[:3]]   # widened to whole chunks: cut back
    subprocess.run([os.path.abspath(x), out + "/z.zarr", *(str(p - q) for p, q in zip(o, a)), *map(str, n), out + "/ct.part"], check=True); os.replace(out + "/ct.part", out + "/ct.u8"); shutil.rmtree(out + "/z.zarr")
    s, v = z.split("/volumes/"); um = float(v.split("-")[1][:-2]) * 2 ** lv
    open(out + "/box.txt", "w").write(f"um {um:.4f}\norg {' '.join(f'{p * um / 1000:.4f}' for p in o)}\nn {' '.join(map(str, n))}\nreal {s}/{v} level {lv}\nat {' '.join(map(str, o))}\n"); print(out, flush=True)
def row(r): return f"{r['scroll']}/volumes/{r['volume']}", int(r["level"]), [int(r[k]) for k in "zyx"]
def main():
    a = sys.argv[1:]
    if a[:1] == ["box"] and len(a) == 10: box(a[1].strip("/"), int(a[2]), list(map(int, a[3:6])), list(map(int, a[6:9])), a[9])
    elif a[:1] == ["painter"] and len(a) > 2:
        for r in table("painter.tsv"):
            if int(r["rank"]) <= int(a[1]) and (len(a) == 3 or r["style"] in a[3:]): z, lv, o = row(r); box(z, lv, o, [int(r["side"])] * 3, f"{a[2]}/{r['style']}_r{r['rank']}")
    elif a[:1] == ["ladder"] and len(a) > 1:
        for r in table("ladder.tsv"):
            if len(a) == 2 or r["name"] in a[2:]: z, lv, o = row(r); box(z, lv, o, [int(r[k]) for k in ("nz", "ny", "nx")], f"{a[1]}/{r['name']}")
    elif a == ["check"]:
        bad = []; P, L, R = table("painter.tsv"), table("ladder.tsv"), table("real.tsv"); lad = {r["scroll"] for r in R if "ladder" in r["use"]}
        for r in P:
            z, lv, o = row(r); why = allowed(z, lv, -(-(o[0] + int(r["side"])) // 128) * 128, False) or ("a ladder scroll" if r["scroll"] in lad else None) or ("off the chunks" if any(v % 128 for v in o) else None); bad += [(z, o, why)] if why else []
        for r in L: z, lv, o = row(r); why = (None if r["scroll"] in lad else "not a ladder scroll in real.tsv") or allowed(z, lv, -(-(o[0] + int(r["nz"])) // 128) * 128, False) or ("a Grand Prize scroll" if r["scroll"] in GP else None); bad += [(z, o, why)] if why else []
        for r in R:
            if r["scroll"] == "PHerc0332" or ("ladder" in r["use"] and "paint" in r["use"]) or ("out" in r["use"].split(",")) and "fit" in r["use"].split(","): bad.append((r["scroll"], r["use"]))
        print(f"{len(P)} painter boxes of {len({r['scroll'] for r in P})} scrolls, {len(L)} ladder boxes, {len(R)} scans: {len(bad)} not allowed", *bad, sep="\n"); sys.exit(bool(bad))
    else: sys.exit(__doc__)
main()
