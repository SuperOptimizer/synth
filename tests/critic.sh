#!/bin/sh
# critic.sh: the critic on the CPU, with stand-in boxes made by formula (no real CT, no network, no GPU). Needs MCCDIR, NWC (built), NWC_MCC, NWC_CACHE, and PY: python with numpy, scipy and PIL.
# It proves the machinery: what an answer sees, that it learns, that marks in the grey do not get through the guards, that the map lies where the scores do. Not that a score on real CT is right.
set -e
cd "$(dirname "$0")/.."
: "${PY:=python3}" "${NWC:?a built nwc}" "${T:=out/tcritic}"
export NWC_BACKEND=cpu MCUDA_BACKEND=cpu NWC_TUNE=0 NWC_SEARCH=0 NWC_THREADS="${NWC_THREADS:-4}" OPENBLAS_NUM_THREADS=2
C=out/critic; [ -n "${NOBUILD:-}" ] || sh build.sh critic; [ -e $C ] || C=out/critic.exe; n=0
ok() { n=$((n + 1)); echo "ok $n: $1"; }
mkdir -p "$T"
for l in 1 2 3; do $C selftest --levels $l > "$T/self.log" || { cat "$T/self.log"; exit 1; }; tail -1 "$T/self.log"; done; ok "the pieces, and what an answer sees"

# boxes by formula: four 'scans'
i=0; rm -rf "$T/b"; mkdir -p "$T/b"
for s in A B C D; do i=$((i + 1)); for k in 1 2; do
  $PY tools/paintcheck.py make "$T/b/${s}_x_r$k" --org $((3 + i)),$((6 + k)),9 --n 80,96,96 --pitch .2 > /dev/null; done; done
i=0; : > "$T/same"
for s in A B C D; do for k in 1 2; do
  printf '%d\t%d\t%s_x\t%s\n' $((i / 2)) $((i % 2)) $s "$T/b/${s}_x_r$k" >> "$T/same"; done; i=$((i + 1)); done
tr="--fold 0 --levels 1 --width 8 --patch 24 --batch 8 --steps 200 --say 100 --tests 8 --lr 3e-3"
run() { o=$1 l=$2; shift 2; mkdir -p "$T/$o"; cp "$l" "$T/$o/list"; $C train "$l" --out "$T/$o/0" "$@" $tr > "$T/$o.log"; sed -n 's/^AUC: unseen \([0-9.]*\).*/\1/p' "$T/$o.log"; }
say() { awk -v a="$1" -v lo="$2" -v hi="$3" -v w="$4" 'BEGIN { print w, a; exit !(a >= lo && a <= hi) }'; }
a=$(run bare "$T/same" --guard 0 --plant grey); say "$a" .8 1 "another gain and offset, guards off:"
a=$(run kept "$T/same" --plant grey); say "$a" .3 .7 "the same, guards on:"; ok "it learns, and a mark in the grey is found without the guards and not with them"
run whole "$T/same" --steps 40 > /dev/null; rm -f "$T/parts/0/state.nwc"; run parts "$T/same" --steps 40 --stop 13 > /dev/null; grep -q "stopped at step 13" "$T/parts.log"; run parts "$T/same" --steps 40 --stop 30 > /dev/null; run parts "$T/same" --steps 40 > /dev/null
grep -q "goes on from step 30" "$T/parts.log"; cmp "$T/whole/0/critic.net" "$T/parts/0/critic.net"; [ ! -e "$T/parts/0/state.nwc" ]; ok "a training in three pieces ends in the same net, bit for bit"
rm -rf "$T/slots"; q=0; mkdir -p "$T/slots"; cp "$T/same" "$T/slots/list"; while :; do e=0; $C train "$T/same" --out "$T/slots/0" --steps 40 $tr --seconds .3 > "$T/slots.log" || e=$?; q=$((q + 1)); [ $e = 3 ] || break; done
[ $e = 0 ] && [ $q -gt 1 ] && cmp "$T/whole/0/critic.net" "$T/slots/0/critic.net"; ok "and in $q slots by the clock"
$C maps "$T/same" "$T/bare/maps" --net "$T/bare/0/critic.net" --fold 0 --patch 48 --draws 1 --plant grey > "$T/maps.log"
$PY tools/critic.py score "$T/bare" | tee "$T/score.log"
$PY - "$T" <<'X'
import sys, numpy as np
sys.path.insert(0, "tools"); import critic as c
D = c.maps(sys.argv[1] + "/bare/maps"); o, r = (np.nanmean([np.nanmean(d["m"]) for d in D.values() if d["kind"] == k]) for k in (1, 0))
print("mean answer, marked %.2f, not marked %.2f" % (o, r)); sys.exit(not o > r + .5)
X
$PY tools/critic.py worst "$T/bare" "$T/w" --by "$T/bare" --n 4 > "$T/worst.log"; [ -s "$T/w-ours1.jpg" ] && [ -s "$T/w-real.jpg" ]; $PY tools/critic.py inside --real "$T"/b/A_x_r? --at .5,1.01 --all 1 | grep -q "A_x real"; ok "maps, scores and pictures agree with each other"
$PY tools/shapes.py measure "$T/bare" "$T/sh.tsv" --per 10 --mm .3 --procs 2 && $PY tools/shapes.py weigh "$T/sh.tsv" | grep -q "^pitch "; ok "shapes are measured"
$PY - "$T" <<'X'
import sys, os, numpy as np   # whole sections with known answers: a round roll with one gap .4 mm high and 6 mm long, and a three-cornered one
um = 19.2; N = 900; y, x = (np.mgrid[:N, :N].astype(np.float32) - N / 2) * um / 1e3; g = np.random.default_rng(1); e = np.stack([y * np.sin(a) + x * np.cos(a) for a in np.radians([90, 210, 330])]); r = np.hypot(y, x)
for k, d, L in (("round", r, 7), ("three", np.log(np.exp(e * 2.2).sum(0)) / 2.2, 4.5)):
    p = (d / .2 % 1 < .8) & (d < L) & (d > .4)
    if k == "round": p &= ~((abs(r - 5) < .2) & (abs(np.arctan2(y, x)) < .6))
    v = np.stack([np.clip(np.where(p, 120, 60) + g.normal(0, 8, p.shape).astype(np.float32), 1, 255).astype(np.uint8) for _ in range(16)]); o = f"{sys.argv[1]}/sect/{k}"; os.makedirs(o, exist_ok=True); v.tofile(o + "/ct.u8"); open(o + "/box.txt", "w").write(f"um {um}\norg 0 0 0\nn 16 {N} {N}\nscroll made\n")
X
$PY tools/sections.py made "$T/ground.tsv" round="$T/sect/round" three="$T/sect/three" --procs 1 > "$T/ground.log"
awk -F'\t' '{ v[$1, $2, $3] = $5 } END { print "round: flanks", v["round", "flanks", "number"], "bend times radius", v["round", "round", "0.6"], "gap, mm", v["round", "along", 50], " three-cornered: flanks", v["three", "flanks", "number"]
  exit !(v["round", "flanks", "number"] == 0 && v["three", "flanks", "number"] == 3 && v["round", "round", "0.6"] > .97 && v["round", "round", "0.6"] < 1.03 && v["round", "along", 50] > 5.6 && v["round", "along", 50] < 6.4) }' "$T/ground.tsv"; ok "a section's gaps, flanks and bend come out as made"
$PY - "$T" <<'X'
import sys, os, numpy as np   # flat sheets of 14 voxels, aslant, a dark line at each seam, and their labels
o = sys.argv[1] + "/sheet"; n = 192; g = np.random.default_rng(1); z, y, x = np.mgrid[:n, :n, :n].astype("f4"); m = np.array([.2, .9, .39]); m /= np.linalg.norm(m); p = (z * m[0] + y * m[1] + x * m[2]) / 14
os.makedirs(o + "/b", exist_ok=True); os.makedirs(o + "/l", exist_ok=True); np.clip(130 - 60 * (abs(p % 1 - .5) < .1) + g.normal(0, 5, p.shape), 1, 255).astype("u1").tofile(o + "/b/ct.u8"); open(o + "/b/box.txt", "w").write("um 9.6\norg 0 0 0\nn 192 192 192\nscroll made\n")
p.reshape(96, 2, 96, 2, 96, 2).mean((1, 3, 5)).astype("<f4").tofile(o + "/l/ph.f32"); np.broadcast_to((m * 127).round().astype("i1"), (96, 96, 96, 3)).tofile(o + "/l/n.i8")
open(o + "/list", "w").write(f"1\t0\tflat\t{o}/b\n"); open(o + "/pieces", "w").write(f"{o}/b\t0,0,0\t{o}/l\n")
X
sed -i "s/^um 9.6/um 8.64/" "$T/sheet/b/box.txt"; $C depth "$T/sheet/list" "$T/sheet/pieces" "$T/sheet/d8.tsv" --net "$T/bare/0/critic.net" --patch 48 --solid .3 --changes 1 > "$T/depth8.log"; [ "$(wc -l < "$T/sheet/d8.tsv")" -eq 12 ]; ok "boxes of 8.64 um are read by depth too"; sed -i "s/^um 8.64/um 9.6/" "$T/sheet/b/box.txt"
$C depth "$T/sheet/list" "$T/sheet/pieces" "$T/sheet/d.tsv" --net "$T/bare/0/critic.net" --patch 48 --solid .3 > "$T/depth.log"
awk -F'\t' 'NR > 1 { v[$2, $3] = $7; m[$2, $3] = $8; k++ } END { print "seam", m["up", 4], "beside it", m["up", 3], m["up", 5], "middle", m["up", 0], "; changed by up", v["up", 0], v["up", 4], v["up", 8], ", grain", v["grain", 0]
  a = m["up", 3] - m["up", 5]; b = v["up", 0] - v["up", 4]; exit !(k == 55 && m["up", 4] < m["up", 3] - .1 && m["up", 0] > m["up", 3] + .1 && a * a < .0025 && b * b < 1e-5 && v["up", 0] > .025 && v["up", 0] < .033 && v["up", 8] > .09 && v["up", 8] < .11) }' "$T/sheet/d.tsv"; ok "the bands lie at their depth, and each is changed as much"
$PY - "$T" <<'X'
import sys, os, numpy as np; from scipy import ndimage as nd   # solid sheets of two layers, fibres one way in the one and across in the other; `line`: with a faint dark line at the seam, `none`: with nothing that tells a seam from a joint once a box is turned and mirrored
g = np.random.default_rng(1); n = 96; y = np.arange(n) + .5
for w in ("none", "line"):
    L = []
    for i in range(4):
        o = f"{sys.argv[1]}/ask/{w}{i}"; os.makedirs(o, exist_ok=True); p = (y + 5 * i) / 14.5; e = g.normal(0, 1, (2, n, n, n)); f = np.where((p * 2 % 2 < 1)[:, None], nd.gaussian_filter(e[0], (4, 0, .6)), nd.gaussian_filter(e[1], (.6, 0, 4)))
        v = 130 + 60 * f - (25 * (abs(p % 1 - .5) < .07) if w == "line" else 0)[:, None] if w == "line" else 130 + 60 * f; np.clip(v, 1, 255).astype("u1").tofile(o + "/ct.u8")
        np.broadcast_to(p.reshape(48, 2).mean(1)[:, None], (48, 48, 48)).astype("<f4").tofile(o + "/ph.f32"); open(o + "/box.txt", "w").write("um 9.6\norg 0 0 0\nn 96 96 96\nscroll made\ngrey 60 130\n"); L.append(f"1\t{i % 2}\t{w}{i}\t{o}\n")
    open(f"{sys.argv[1]}/ask/{w}.list", "w").writelines(L)
X
a=$(run ask-line "$T/ask/line.list" --ask seam); say "$a" .9 1 "seam or joint, a faint line at the seam:"; a=$(run ask-none "$T/ask/none.list" --ask seam); say "$a" .4 .6 "nothing there:"; ok "asked for seams, it finds a mark at them, and nothing where there is none"
cp "$T/sheet/l/ph.f32" "$T/sheet/b/"; echo "grey 60 130" >> "$T/sheet/b/box.txt"; $C depth "$T/sheet/list" "$T/sheet/pieces" "$T/sheet/s.tsv" --ask seam --net "$T/ask-line/0/critic.net" --patch 48 --solid .2 > "$T/depth2.log"
awk -F'\t' '$2 == "both" { b = $5; v[$3] = $5 - $6 } END { print "seam less joint", b, "; falls when the picture is evened round the seam by", v[9], ", round the joint by", v[10], ", all by", v[8]; exit !(b > 1 && v[9] > .8 * b && v[10] < .1 * b && v[8] > .8 * b) }' "$T/sheet/s.tsv"; ok "and the reading by depth says where that mark lies"
for k in 2 3 4; do awk -v k=$k -v b="$T/ask/line0" 'BEGIN { printf "%s 48 %.2f 50 joint\n%s 40 %.2f 52 seam\n", b, 14.5 * k - .5, b, 14.5 * k + 6.75 }'; done > "$T/points"
$C at "$T/ask/line.list" "$T/points" "$T/at.tsv" --net "$T/ask-line/0/critic.net" --patch 24 --batch 4 --grey box > "$T/at.log"; awk '{ v = $5 == "seam" ? $6 : -$6; if (v < 1) bad = 1; n++ } END { exit !(n == 6 && !bad) }' "$T/at.tsv"; ok "and it answers rightly at given places"
$PY - "$T" <<'X'
import sys, os, numpy as np; from scipy import ndimage as nd   # sheets and gaps, all alike, but `ours` have closed hollows in the papyrus: a cover that fills them must take the difference away, one that clears the gaps must not
sys.path.insert(0, "tools"); import covers as c
T, g, n, L = sys.argv[1] + "/cov", np.random.default_rng(5), 96, []; z, y, x = np.mgrid[:n, :n, :n].astype("f4")
for i in range(16):
    k, s = i % 2, "ABCD"[i // 4]; q = (y + .2 * z + 7 * i) / 32 % 1; pap = q > .25; h = np.zeros((n, n, n), "f4"); P = np.argwhere(pap & (q > .45) & (q < .8)); P = P[g.integers(0, len(P), 260)]; h[tuple(P.T)] = 1; ball = nd.distance_transform_edt(h == 0) < 2.4
    v = 60 + 70 * nd.gaussian_filter((pap & ~(ball & (k == 1))).astype("f4"), .7) + 6 * nd.gaussian_filter(g.normal(0, 1, (n, n, n)), .8) / .3; o = f"{T}/b/{s}_r{i}" if not k else f"{T}/b/{s}_s7_{i}"; os.makedirs(o, exist_ok=True); u = np.clip(v, 1, 255).astype("u1"); u[:, :, :12] = 0; u.tofile(o + "/ct.u8")
    open(o + "/box.txt", "w").write(f"um 9.6\norg {i} 0 0\nn {n} {n} {n}\nscroll made\n"); L.append(f"{k}\t{i // 4 % 2}\t{s}_x\t{o}\n")
open(T + "/list", "w").writelines(L)
u = np.fromfile(o + "/ct.u8", "u1").reshape(n, n, n); p = c.parts(u, 9.6, 60, 130); q = {k: c.cover(k, p, u > 0) for k in ["none"] + c.NAMES if k != "greys"}; deep = (p["deep"] > 4) & (u > 0); far = lambda k, m: float(abs(q[k] - p["x"])[m].max()); left = c.parts(np.clip(q["pores"] * 70 + 60, 1, 255), 9.6, 60, 130)["pore"].sum()
print("hollow voxels %d, after `pores` %d; gap moves papyrus by %.3f, flat moves air by %.3f, spread inside papyrus %.3f, flat %.3f" % (p["pore"].sum(), left, far("gap", ~p["air"]), far("flat", p["air"]), q["none"][deep].std(), q["flat"][deep].std()))
sys.exit(not (p["pore"].sum() > 3000 and left < .02 * p["pore"].sum() and far("none", u >= 0) == 0 and far("gap", ~p["air"]) == 0 and far("flat", p["air"]) == 0 and q["flat"][deep].std() < .5 * q["none"][deep].std()))
X
$C levels "$T/cov/list" "$T/cov/greys.txt" > /dev/null; $PY tools/covers.py cut "$T/cov/list" 0 "$T/cov" --greys "$T/cov/greys.txt" none pores gap mid greys --boxes 4 --side 80
$C score "$T/cov/none.0.list" --net "$T/bare/0/critic.net" --out "$T/cov/ans/none.0.1.f32" --greys "$T/cov/greys.txt" --levels 1 --width 8 --patch 24 --batch 8 --tests 24 > "$T/cov/none.log"
$PY - "$T/cov" <<'X'
import sys, shutil, numpy as np   # answers with a known end: ours less real 4 before; pores: ours 3 lower (three quarters closed); gap: both 1 higher (nothing); mid: real .5 lower, so further apart
d = sys.argv[1]; r = np.fromfile(d + "/ans/none.0.1.f32", "f4").reshape(-1, 8); y = r[:, 7] > 0; r[:, 4] = np.where(y, 2, -2) + np.random.default_rng(1).normal(0, .01, len(r)); put = lambda k, a: a.astype("f4").tofile(f"{d}/ans/{k}.0.1.f32"); put("none", r)
for k, o, e in (("pores", -3, 0), ("gap", 1, 1), ("mid", 0, -.5)): q = r[::-1].copy(); q[:, 4] += np.where(q[:, 7] > 0, o, e); put(k, q)
sys.exit(not (y.any() and (~y).any()))
X
$PY tools/covers.py say "$T/cov" --less gap | tee "$T/cov/say.txt"; awk '/^solid/ { exit } $1 == "pores" { p = $4 + 0; l = $(NF - 2) + 0 } $1 == "gap" { g = $4 + 0 } $1 == "mid" { m = $4 + 0 } END { exit !(p == 75 && l == 75 && g == 0 && m > -13.5 && m < -11.5) }' "$T/cov/say.txt"
[ "$(find "$T/cov/pores" -name ct.u8 | wc -l)" -eq 8 ]; $PY - "$T/cov" <<'X'
import sys, os, numpy as np   # the masked ground stays masked, real boxes are not given another's greys, and `none` is the box itself
d = sys.argv[1]; bad = 0
for l in open(d + "/none.0.list"):
    k, _, _, b = l.rstrip("\n").split("\t"); f = os.path.basename(b); u = np.fromfile(f"{d}/b/{f}/ct.u8", "u1").reshape(96, 96, 96)[8:88, 8:88, 8:88]; r = {n: np.fromfile(f"{d}/{n}/{f}/ct.u8", "u1").reshape(80, 80, 80) for n in ("none", "pores", "gap", "greys")}
    bad += (r["none"] != u).any() or (k == "0") != bool((r["greys"] == u).all()) or any(((v == 0) != (u == 0)).any() for v in r.values()) or (k == "1" and (r["pores"] == u).all())
sys.exit(int(bad))
X
ok "covers: what each covers, and the share of the gap it closes"
sed 's/^um .*/&\nreal PHerc0332/' "$T/b/A_x_r1/box.txt" > "$T/x"; mkdir -p "$T/bad"; cp "$T/b/A_x_r1/ct.u8" "$T/bad/"; cp "$T/x" "$T/bad/box.txt"; printf '0\t0\tA_x\t%s\n' "$T/bad" > "$T/badlist"
if $C view "$T/badlist" "$T/v" > "$T/no.log" 2>&1; then echo "FAIL: PHerc0332 was taken"; exit 1; fi; grep -q 'test scroll' "$T/no.log"; ok "PHerc0332 is refused"
