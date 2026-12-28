"""looks.py LIST.txt OUTDIR [--seed N] [--um 9.6] [--mix .5] [--styles styles]: gives each box of a render list a look of its own
LIST: render's, a line each: DIR Z,Y,X NZ,NY,NX (a fourth word, a style, is left behind). Writes OUTDIR/list.txt, the same boxes under OUTDIR/NAME, with a style file each (OUTDIR/styles/), and OUTDIR/looks.tsv: box, whose papyrus, whose scanner.
Every scroll is as likely as any other, whatever number of scans it has, and so is every scan within it. --mix: the share of boxes whose papyrus is of one scan and whose scanner of another (greys of air and papyrus, blur, fringe, noise, rings, drift).
Only styles measured near --um. Never those of the ladder's scrolls, of the sealed one, of those that nets are judged on or of PHerc0332, nor a look that no solid ground could be found to fit (`nolook`; data/real.tsv, `use`). Then tools/presslist.py, if the boxes are to be pressed: it keeps these styles and writes its lines under them."""
import argparse, glob, os, sys, zlib, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); A = argparse.ArgumentParser(); A.add_argument("list"); A.add_argument("out"); A.add_argument("--seed", type=int, default=1); A.add_argument("--um", type=float, default=9.6); A.add_argument("--mix", type=float, default=.5); A.add_argument("--styles", default=H + "/../styles"); a = A.parse_args()
SCAN = ("um", "air", "sheet", "blur", "fringe", "fringe_wide", "noise", "noise_sheet", "noise_wide", "noise_fine", "noise_fine_wide", "ring", "drift", "drift_mm")
R = [l.rstrip("\n").split("\t") for l in open(H + "/../data/real.tsv", encoding="utf-8") if l.strip() and l[0] != "#"]; use = {}; [use.setdefault(r[0], set()).update(r[5].split(",")) for r in R[1:]]
BARRED = {"ladder", "out", "sealed", "judge", "nolook"}; sys.path.insert(0, H); import boxes
lost = [k for k in sorted(use) if not use[k] & BARRED and boxes.scroll(k)]   # FORBID, where it is given, must know no scroll that is not marked here
if lost: raise SystemExit("barred for looks in the file of forbidden places and not marked in data/real.tsv: " + ", ".join(lost))
S = {}
for f in sorted(glob.glob(a.styles + "/*.txt")):
    s = os.path.basename(f)[:-4]; d = dict(l.split("#")[0].split()[:2] for l in open(f) if len(l.split("#")[0].split()) > 1); u = use.get(s.split("_")[0], set())
    if u and not u & BARRED and .8 < float(d.get("um", 0)) / a.um < 1.25: S.setdefault(s.split("_")[0], []).append((s, d))
if len(S) < 2: raise SystemExit("under two scrolls with a style at this voxel size")
r = np.random.default_rng([a.seed, zlib.crc32(os.path.basename(os.path.normpath(a.out)).encode())]); L = [l.split() for l in open(a.list) if len(l.split()) > 2]; os.makedirs(a.out + "/styles", exist_ok=True); K = sorted(S); one = lambda k: S[k][r.integers(len(S[k]))]
bag = lambda n: np.concatenate([r.permutation(len(K)) for _ in range(-(-n // len(K)))])[:n]   # every scroll once before any comes again
P, Q, mix = bag(len(L)), bag(len(L)), r.permutation(len(L)) < round(a.mix * len(L)); F, T = [], ["box\tpapyrus\tscanner"]
for l, p, q, m in zip(L, P, Q, mix):
    b = os.path.basename(os.path.normpath(l[0])); s, d = one(K[p]); t, e = one(K[q]) if m else (s, d); x = {**{k: v for k, v in d.items() if k not in SCAN}, **{k: e[k] for k in SCAN if k in e}}; st = f"{a.out}/styles/{b}.txt"
    with open(st, "w", newline="\n") as f: f.write(f"# papyrus of {s}, scanner of {t}\n" + "".join(f"{k} {v}\n" for k, v in x.items()))
    F.append(f"{a.out}/{b} {l[1]} {l[2]} {st}\n"); T.append(f"{b}\t{s}\t{t}")
with open(a.out + "/list.txt", "w", newline="\n") as f: f.writelines(F)
with open(a.out + "/looks.tsv", "w", newline="\n") as f: f.write("\n".join(T) + "\n")
print(f"{len(L)} boxes, {len(K)} scrolls with a style; {len({t.split(chr(9))[1] for t in T[1:]})} papyri, {len({t.split(chr(9))[2] for t in T[1:]})} scanners used")
