#!/bin/sh
# tests/cube.sh: the cube net against known answers, on the CPU (4 minutes). Needs NWC, MCCDIR, a Python with numpy (PYTHON); UW: max's uw, for the part that unrolls (else left out)
set -e
cd "$(dirname "$0")/.."; P=${PYTHON:-python}; T=out/cubetest; rm -rf out/cubetest; mkdir -p $T
: "${NWC:?a built nwc}" "${MCCDIR:?the folder of mcc}"
export MCUDA_BACKEND=cpu NWC_TUNE=0 NWC_SEARCH=0 NWC_THREADS="${NWC_THREADS:-6}" NWC_CACHE="${NWC_CACHE:-$PWD/out/cache}"
[ -n "${NOBUILD:-}" ] || sh build.sh cube boxpack
fail() { echo "FAIL: $*"; exit 1; }
no() { if out/cube dump $T/l $T/d 1 --side 64 > $T/no.log 2>&1; then fail "the loader took $1"; fi; grep -q "$2" $T/no.log || { cat $T/no.log; fail "refused $1 for another reason"; }; }
box() { "$P" tests/cubebox.py $T/$1 $2 $2 $2 14 $3 $4 $5 2; }
box a 128 -100 60 1; box b 128 60 -70 2; box v 128 70 220 3
# 1. nothing but our own boxes: no scroll line, a real scroll's name, no exact turns
for k in noline name nolabel real painted; do cp -r $T/a $T/$k; done
grep -v scroll $T/a/box.txt > $T/noline/box.txt; sed 's/^scroll .*/scroll PHerc0000/' $T/a/box.txt > $T/name/box.txt; rm $T/nolabel/T.f32; echo 'real PHerc0000/x level 0' >> $T/real/box.txt
echo 'painted x 1' >> $T/painted/box.txt
echo $T/painted > $T/l; no "a painted box nobody has checked" "has not passed"; echo 'checked FAILED' >> $T/painted/box.txt; no "a painted box that failed" "has not passed"
echo $T/noline > $T/l; no "a box without a scroll line" "not a synthetic box"
echo $T/name > $T/l; no "a real scroll's name" "real scroll"
echo $T/real > $T/l; no "a box that says it is real" "real scan"
echo $T/nolabel > $T/l; no "a box without turns" "exact labels"
sed -i 's/^checked .*/checked ok/' $T/painted/box.txt; echo $T/painted > $T/l; out/cube dump $T/l $T/d 1 --side 64 > /dev/null || fail "a painted box that passed is refused"
# a box of a real scan, let in by --real 1 and the file of forbidden places: the drawn box's own windows, with its labels where they are known; behind a bar, of a scan nobody has looked at, or without the file: refused. Shares of a list
R=$T/real24; mkdir -p $R; cp -r $T/a $R/a; "$P" tests/realcube_check.py make $R; echo $R/a > $T/la; echo $R/r > $T/lr; out/cube dump $T/la $R/da 6 --side 64 --hard 0 > /dev/null; out/cube dump $T/lr $R/dr 6 --side 64 --hard 0 --real 1 --forbidden $R/ok.tsv > /dev/null; "$P" tests/realcube_check.py say $R
for k in "bar a test's bar" "new nobody has looked at" "none is not there"; do out/cube dump $T/lr $T/d 1 --side 64 --real 1 --forbidden $R/${k%% *}.tsv > $T/no.log 2>&1 && fail "a real box is let in: $k"; grep -q "${k#* }" $T/no.log || fail "refused for another reason than: $k"; done
# the same box in one packed file (src/boxpack.c): the same windows, refused in the same places
out/boxpack $R/r $R/r.syn --q 0 > /dev/null; out/boxpack test $R/r $R/r.syn > /dev/null && out/boxpack open $R/r.syn $R/op > /dev/null && diff -r $R/r $R/op || fail "packing a real box"
echo $R/r.syn > $T/lp; out/cube dump $T/lp $R/dp 6 --side 64 --hard 0 --real 1 --forbidden $R/ok.tsv > /dev/null; diff -r $R/dr $R/dp || fail "a packed real box gives other windows"
for k in "bar a test's bar" "none is not there"; do out/cube dump $T/lp $T/d 1 --side 64 --real 1 --forbidden $R/${k%% *}.tsv > $T/no.log 2>&1 && fail "a packed real box is let in: $k"; grep -q "${k#* }" $T/no.log || fail "a packed box refused for another reason than: $k"; done
echo "looks none" >> $R/a/box.txt; printf 'share .75\n%s\nshare .25\n%s\n' $R/a $R/r > $T/ls; out/cube dump $T/ls $T/d 40 --side 64 --hard 0 --real 1 --forbidden $R/ok.tsv | awk '/^window/ { n++; r += $4 < .5 } END { print "shares: " r " of " n " windows from the last quarter"; exit !(n == 40 && r > 3 && r < 18) }' || fail "the shares of a list"
# 2. windows as training sees them: turned, scaled, still the truth (the turn grows by one from sheet to sheet along the normal), the same again for the same seed; boxes with the winding's start line in them
printf '%s\n' $T/a $T/b > $T/l; echo $T/v > $T/vl
out/cube dump $T/l $T/d1 6 --side 64 > $T/d1.log; out/cube dump $T/l $T/d2 6 --side 64 > /dev/null; diff -r $T/d1 $T/d2 || fail "not the same windows again"
# --perm 2: turned about the box's first axis alone (it stays the first, so normals that never point along it still do not), --flip 0: not mirrored either
out/cube dump $T/l $T/x1 16 --side 64 --hard 0 > /dev/null; out/cube dump $T/l $T/x2 16 --side 64 --hard 0 --perm 2 > /dev/null
"$P" -c 'import sys, numpy as np
v = [np.mean([abs((np.fromfile(f"{d}/w{i:02d}.n.i8", "i1").reshape(-1, 3) / 127.)[np.fromfile(f"{d}/w{i:02d}.pap.u8", "u1") > 0]).mean(0) for i in range(16)], 0) for d in sys.argv[1:]]; print("normals along the three axes, 48 ways", v[0].round(2), "about the first axis", v[1].round(2)); assert v[1][0] < .1 and v[0][0] > .25 and min(v[1][1:]) > .3' $T/x1 $T/x2 || fail "--perm 2"
echo "boxes drawn while running, by a stand-in for render"
"$MCCDIR/mcc" -std=c23 -O2 -D_GNU_SOURCE -Iinclude -o $T/mkscr tests/mkscr.c -lm; $T/mkscr spiral $T/s.scr > /dev/null
cat > $T/render.py <<'E'
import sys, subprocess
a = sys.argv
for i, l in enumerate(open(a[a.index("--list") + 1])):
    d, o, n = l.split(); subprocess.check_call([sys.executable, "tests/cubebox.py", d, *n.split(","), "14", "-90", "70", str(i), "2"])
E
mkdir -p $T/pool; echo "scr $T/s.scr 9.6" > $T/ls
CUBE_TMP=$T/pool CUBE_RENDER="$PYTHON $T/render.py" out/cube dump $T/ls $T/d3 3 --side 64 > $T/d3.log 2>&1 || { cat $T/d3.log; fail "drawing boxes"; }
[ "$(grep -c '^window' $T/d3.log)" = 3 ] && [ -z "$(ls $T/pool)" ] || fail "boxes drawn while running: not three windows, or boxes left behind"
"$P" - $T/d1 << 'EOF'
import sys, numpy as np
D = sys.argv[1]; H = 32; w = 0; b = 0
for i in range(6):
    g = lambda k, t, s: np.fromfile(f"{D}/w{i:02d}.{k}", t).reshape(s); t = g("t.f32", "f4", (H,) * 3); n = g("n.i8", "i1", (H,) * 3 + (3,)) / 127.; p = g("pap.u8", "u1", (H,) * 3) > 0; c = g("ct.u8", "u1", (2 * H,) * 3).reshape(H, 2, H, 2, H, 2).mean((1, 3, 5)); G = np.stack(np.gradient(t), -1); k = p.copy()
    for a in range(3): k &= np.roll(p, 1, a) & np.roll(p, -1, a)
    k[[0, -1]] = 0; k[:, [0, -1]] = 0; k[:, :, [0, -1]] = 0; r = (G * n).sum(-1)[k] / np.linalg.norm(G, axis=-1)[k]; w = max(w, 1 - np.percentile(r, 1)); b = max(b, abs(G[k]).max())
    assert c[p].mean() > c[~p].mean() + 50, "labels off the picture"
print(f"windows: the turn grows along the normal to within {np.degrees(np.arccos(1 - w)):.1f} degrees, by at most {b:.2f} a cell"); assert w < .02 and b < .3
EOF
# the way the fibres run: the same windows with it, and it lies round the scroll on a sheet's inner side, along it on the outer
out/cube dump $T/l $T/d4 6 --side 64 --way .5 > /dev/null; for f in $T/d1/*; do cmp $f $T/d4/${f##*/} || fail "other windows with --way"; done
"$P" - $T/d4 << 'EOF'
import sys, numpy as np
D = sys.argv[1]; H = 32; I = ((0, 3, 4), (3, 1, 5), (4, 5, 2)); W = []
for i in range(6):
    g = lambda k, t, s: np.fromfile(f"{D}/w{i:02d}.{k}", t).reshape(s); f = g("f.f32", "f4", (6, H ** 3)); k = g("wf.f32", "f4", H ** 3) > 0; p = g("pap.u8", "u1", H ** 3) > 0; n = g("n.i8", "i1", (H ** 3, 3)) / 127.; t = g("t.f32", "f4", H ** 3)
    ax = np.linalg.eigh(n[p].T @ n[p])[1][:, 0]; F = np.stack([[f[c][k] for c in r] for r in I]); al = np.einsum("a,abi,b->i", ax, F, ax); nn = np.einsum("ia,abi,ib->i", n[k], F, n[k]); m = np.angle(np.exp(2j * np.pi * t[p]).mean()) / 2 / np.pi; d = t[k] - m; d -= np.rint(d)
    assert k.sum() > .5 * p.sum(), "the way is known in too few places"; assert abs(np.trace(F) - 1).max() < 1e-3 and np.percentile(nn, 99) < .02, "the way leaves the sheet"; W.append(((al > .5) == (d > 0)).mean()); assert np.percentile(np.minimum(al, 1 - al), 90) < .1, "neither round nor along"
print("windows: the fibres' way right in", " ".join(f"{100 * x:.0f}" for x in W), "% of places"); assert min(W) > .97
EOF
# windows stretched unevenly across their sheets: the truth goes with the picture, and the spacing varies more
out/cube dump $T/l $T/d6 6 --side 64 --warp .5 --way .5 > /dev/null
"$P" - $T/d4 $T/d6 << 'EOF'
import sys, numpy as np
H = 32; X = []
for D in sys.argv[1:]:
    w = 0; f = 0; V = []; C = []
    for i in range(6):
        g = lambda k, t, s: np.fromfile(f"{D}/w{i:02d}.{k}", t).reshape(s); t = g("t.f32", "f4", (H,) * 3); n = g("n.i8", "i1", (H,) * 3 + (3,)) / 127.; p = g("pap.u8", "u1", (H,) * 3) > 0; c = g("ct.u8", "u1", (2 * H,) * 3).reshape(H, 2, H, 2, H, 2).mean((1, 3, 5)); G = np.stack(np.gradient(t), -1); k = p.copy()
        for a in range(3): k &= np.roll(p, 1, a) & np.roll(p, -1, a)
        k[[0, -1]] = 0; k[:, [0, -1]] = 0; k[:, :, [0, -1]] = 0; l = np.linalg.norm(G, axis=-1); w = max(w, 1 - np.percentile((G * n).sum(-1)[k] / l[k], 1)); V.append(np.log(np.percentile(l[k], [10, 90])).ptp() if hasattr(np.ndarray, "ptp") else np.ptp(np.log(np.percentile(l[k], [10, 90])))); C.append(c[p].mean() - c[~p].mean())
        F = g("f.f32", "f4", (6, H, H, H)); q = g("wf.f32", "f4", (H,) * 3) > 0; f = max(f, np.percentile(sum(n[..., a] * n[..., b] * F[{0: 0, 4: 1, 8: 2, 1: 3, 2: 4, 5: 5}[min(a, b) * 3 + max(a, b)]] for a in range(3) for b in range(3))[q], 99))
    X.append((w, f, np.mean(V), min(C))); print(f"{D[-2:]}: the turn along the normal to within {np.degrees(np.arccos(1 - w)):.1f} degrees, the fibres in the sheet to {f:.3f}, its steepness 10 to 90 % by {np.mean(V):.2f}, papyrus over air by {min(C):.0f}")
a, b = X; assert b[0] < .03 and b[1] < .03 and b[2] > a[2] + .15 and b[3] > .8 * a[3], "labels and picture part under --warp"
EOF
# smoothed copies of the boxes: half of the windows read one, and place, turns and labels are those without
for b in a b; do out/cube dump $T/l $T/no 1 --side 64 --blurred 2 > $T/no.log 2>&1 && fail "a box without its smoothed copies is taken"; done; grep -q "smoothed copy" $T/no.log || fail "refused for another reason"
NP=2 "$P" tools/blurbox.py $T/l 2 > /dev/null; out/cube dump $T/l $T/d7 24 --side 64 --blurred 2 > /dev/null; out/cube dump $T/l $T/d8 24 --side 64 > /dev/null
"$P" - $T/d8 $T/d7 $T/a << 'EOF'
import sys, numpy as np
A, B, X = sys.argv[1:]; g = lambda D, i, k: np.fromfile(f"{D}/w{i:02d}.{k}", "u1"); same = 0
for i in range(24):
    assert all((g(A, i, k) == g(B, i, k)).all() for k in ("t.f32", "w.f32", "tb.f32", "q.f32", "n.i8", "pap.u8", "tch.u8")), "another window with --blurred"
    d = np.abs(g(A, i, "ct.u8").astype(float) - g(B, i, "ct.u8")).mean(); same += d == 0
u, v = (np.fromfile(f"{X}/ct{k}.u8", "u1").reshape((128,) * 3).astype(float) for k in ("", ".1")); S = [l.split() for l in open(X + "/blur.txt")]; r = [np.abs(np.diff(x, axis=2)).mean() for x in (u, v)]
print(f"smoothed copies: {24 - same} of 24 windows read one; the first (sd {S[0][2]} across, {S[0][4]} in the plane) keeps {r[1] / r[0]:.2f} of the steps along x"); assert 5 <= same <= 19 and ((u == 0) == (v == 0)).all() and r[1] < r[0]
EOF
# only a part of a window shown: there it is the same window, beyond it nothing is asked for
out/cube dump $T/l $T/d5 6 --side 64 --near 1 > /dev/null
"$P" - $T/d1 $T/d5 << 'EOF'
import sys, numpy as np
H = 32; F = []; void = 0; other = 0
for i in range(6):
    g = lambda D, k, t, s: np.fromfile(f"{sys.argv[D]}/w{i:02d}.{k}", t).reshape(s); w, v = (g(D, "w.f32", "f4", (H,) * 3) for D in (1, 2)); c, e = (g(D, "ct.u8", "u1", (2 * H,) * 3) for D in (1, 2)); t, u = (g(D, "t.f32", "f4", (H,) * 3) for D in (1, 2)); k = v > 0; q = g(2, "q.f32", "f4", (6,) + (H,) * 3)
    assert (w[k] == v[k]).all() and np.ptp((t - u)[k]) < 1e-3, "another window with --near"; K = k.repeat(2, 0).repeat(2, 1).repeat(2, 2); d = (c != e) & K; assert not d.any(), "the part shown is not the window's"; F.append(k.sum() / (w > 0).sum()); n = (e == 0).mean() - (c == 0).mean(); void += n > .2; other += n < .05
print("windows shown in part: shares", " ".join(f"{x:.2f}" for x in F), f"; nothing beyond in {void}, another window in {other}"); assert max(F) < .75 and min(F) > .002 and void and other
EOF
# the grain: a picture whose layers run 8 degrees off the sheets (every turn climbs with z); an answer that follows the picture scores 1, the true one 0; and where a picture is drawn so in one half alone, --part takes windows there
"$P" - $T/a $T/off $T/half $T/st 48 << 'EOF'
import sys, os, shutil, numpy as np
from scipy.ndimage import map_coordinates
a, off, half, st, H = *sys.argv[1:5], int(sys.argv[5]); n = 64; ph = np.fromfile(a + "/ph.f32", "f4").reshape((n,) * 3); g = (np.indices((2 * n,) * 3) - .5) / 2; p = map_coordinates(ph, g, order=1, mode="nearest"); z = np.indices((2 * n,) * 3)[0]; k = np.tan(np.radians(8)) / 14
rng = np.random.default_rng(1); ct = lambda q: np.clip(150 * np.clip((.3 - abs(q - np.rint(q))) * 14 + .5, 0, 1) + 40 + 14 * rng.normal(size=q.shape), 1, 255).astype("u1")
for o, q in ((off, p + k * z), (half, p + k * np.maximum(z - 64, 0))): shutil.copytree(a, o, dirs_exist_ok=True); ct(q).tofile(o + "/ct.u8")
c = slice((n - H) // 2, (n + H) // 2); zz = (2 * np.indices((n,) * 3)[0] + .5); os.makedirs(st, exist_ok=True)
for i, q in enumerate((ph, ph + k * zz)): os.makedirs(f"{st}{i}", exist_ok=True); q = q[c, c, c]; np.rint(2048 * (q - q.mean())).astype("<i2").tofile(f"{st}{i}/t0000000.bin")
EOF
echo $T/off > $T/lo; echo $T/half > $T/lh; for i in 0 1; do out/cube judge $T/lo $T/st$i --side 96 > $T/j$i.log || fail judge; done; out/cube judge $T/l truth --side 96 > $T/j2.log
g() { awk '$3 == "stored" { for (i = 1; i <= NF; i++) { if ($i == "grain") f = $(i + 1); if ($i == "wrong") w = $(i + 1) + 0 } print f, w; exit }' $1; }
echo "follows the grain, one sheet wrong: the true answer $(g $T/j0.log), the picture's $(g $T/j1.log)"; echo "$(g $T/j0.log) $(g $T/j1.log)" | awk '{ exit !($1 < .03 && $1 > -.03 && $2 == 0 && $3 > .9 && $3 < 1.1 && $4 > .4) }' || fail "the grain's figure"
grep -q "truth .*wrong 0.0000; grain and sheet hardly part" $T/j2.log || { cat $T/j2.log; fail "grain and sheet part where they are one"; }; grep -q "next sheet right 1.0000 (plain distance [.0-9]*)" $T/j2.log || fail "no floor beside the next sheets"
if out/cube dump $T/lh $T/no 1 --side 64 --part 1 > $T/no.log 2>&1; then fail "--part without part.u8"; fi; grep -q "lacks part.u8" $T/no.log || fail "refused for another reason"
out/cube part $T/l > $T/part0.log; out/cube part $T/lo > $T/part1.log; out/cube part $T/lh > $T/part2.log; cat $T/part?.log | sed 's/.*the grain/the grain/'; cat $T/part0.log $T/part1.log $T/part2.log | awk '{ for (i = 1; i <= NF; i++) if ($i == "lies") v[NR] = $(i + 1) } END { exit !(v[1] < .03 && v[2] < .03 && v[3] > .12 && v[3] < .16 && v[4] > .05 && v[4] < .1) }' || fail part
for i in 0 1; do out/cube dump $T/lh $T/p$i 24 --side 48 --part $i --hard 0 > /dev/null || fail "dump --part"; done
"$P" - $T/p0 $T/p1 << 'EOF'
import sys, numpy as np
H = 24; m = []
for D in sys.argv[1:]:   # the grain's angle to the sheet in each window, by its grey steps
    v = []
    for i in range(24):
        g = lambda k, t, s: np.fromfile(f"{D}/w{i:02d}.{k}", t).reshape(s); c = g("ct.u8", "u1", (2 * H,) * 3).astype(float).reshape(H, 2, H, 2, H, 2).mean((1, 3, 5)); n = g("n.i8", "i1", (H,) * 3 + (3,)) / 127.; p = g("pap.u8", "u1", (H,) * 3) > 0; G = np.stack(np.gradient(c), -1); s = np.sign((G * n).sum(-1, keepdims=True)); G = (G * s)[p]; n = n[p]; v.append(np.degrees(np.linalg.norm((G - (G * n).sum(-1, keepdims=True) * n).mean(0)) / (G * n).sum(-1).mean()))
    m.append(np.mean(v))
print(f"--part: the grain lies {m[0]:.1f} degrees off in windows anywhere, {m[1]:.1f} in those it picks"); assert m[1] > m[0] + 1.5
EOF
# 3. from random weights: learns wound sheets and unrolls one it has not seen
out/cube train $T/l $T/n --side 64 --w 8 --att 2 --steps 300 --lr 2e-3 --warmup 20 --workers 2 --val $T/vl --val-n 3 --val-every 300 > $T/train.log 2>&1 || { tail -5 $T/train.log; fail train; }
grep "^val 300 net" $T/train.log; awk '/^val 300 net/ { for (i = 1; i <= NF; i++) if ($i == "right") { ok = $(i + 1) > .95; exit } } END { exit !ok }' $T/train.log || fail "the next sheet is not found"
# stopped and gone on with: the step count goes on
out/cube train $T/l $T/n --side 64 --w 8 --att 2 --steps 302 --lr 2e-3 --warmup 20 --workers 2 > $T/on.log 2>&1; grep -q "from step 300 of 302" $T/on.log || fail "does not go on from last.nwc"
grep -q "^dead 300: .*up8 [0-9.]* .*out [0-9.]*" $T/train.log || fail "no line on dead weights at a save"; if grep "IS DEAD" $T/train.log; then fail "a part of the net has stopped learning"; fi
# the same with what comes up from a coarser level normalised, and with the fibres' way (here only the sheets' bend tells it): it learns too, and what uses the net builds it so
out/cube train $T/l $T/nb --side 64 --w 8 --att 2 --steps 300 --lr 2e-3 --warmup 20 --workers 2 --bridge 1 --eps 1e-15 --way .5 --val $T/vl --val-n 3 --val-every 300 > $T/bridge.log 2>&1 || { tail -5 $T/bridge.log; fail "train --bridge 1 --way .5"; }
grep "^val 300 net" $T/bridge.log; awk '/^val 300 net/ { for (i = 1; i <= NF; i++) if ($i == "right") { ok = $(i + 1) > .95; exit } } END { exit !ok }' $T/bridge.log || fail "--bridge 1: the next sheet is not found"
awk '/^way/ { w = $2 } END { exit !(w > 0 && w < .64) }' $T/bridge.log && grep -q "^val 300 net.*fibres' way off" $T/bridge.log || fail "--way: the fibres' way is not learnt (its loss: .67 for one that only knows how often each way comes)"
grep -q "^bridge 1" $T/nb/net.txt || fail "net.txt does not say that the bridges are normalised"; out/cube check $T/nb/net.nwc $T/vl --side 64 --val-n 3 > $T/chk.log 2>&1 || fail "check of a --bridge 1 net"
v() { awk -v k="$1" '$1 == k && $3 == "net" { for (i = 1; i <= NF; i++) if ($i == "loss") { print $(i + 1); exit } }' $2; }
[ "$(v val $T/bridge.log)" = "$(v check $T/chk.log)" ] || fail "check says $(v check $T/chk.log) where training said $(v val $T/bridge.log)"
# cells of 8 voxels for the blocks that see the whole window, gone on from the net with cells of 16: only the ways in and out are new, it still unrolls, and what uses the net builds it so
out/cube train $T/l $T/n8 --side 64 --w 8 --att 2 --cell 8 --from $T/n/net.nwc --steps 100 --lr 1e-3 --warmup 20 --workers 2 --val $T/vl --val-n 3 --val-every 100 > $T/cell.log 2>&1 || { tail -5 $T/cell.log; fail "train --cell 8"; }
grep "^val 100 net" $T/cell.log; awk '/^val 100 net/ { for (i = 1; i <= NF; i++) if ($i == "right") { ok = $(i + 1) > .95; exit } } END { exit !ok }' $T/cell.log || fail "--cell 8: the next sheet is not found"
grep -q "^cell 8" $T/n8/net.txt || fail "net.txt does not say how large the cells are"; out/cube check $T/n8/net.nwc $T/vl --side 64 --val-n 3 > $T/chk8.log 2>&1 || fail "check of a --cell 8 net"
# whole steps between neighbouring sheets: learnt from a net that counts already
out/cube train $T/l $T/nw --side 64 --w 8 --att 2 --from $T/n/net.nwc --steps 100 --lr 5e-4 --warmup 10 --workers 2 --whole 1 --val $T/vl --val-n 3 --val-every 100 > $T/whole.log 2>&1 || { tail -5 $T/whole.log; fail "train --whole 1"; }
grep "^whole steps" $T/whole.log | tail -1 | awk '{ print "whole steps: " $3 " (.28 when this was written; about .7 where nothing is known)"; exit !($3 > 0 && $3 < .35) }' || fail "--whole does not learn"
[ "$(v val $T/cell.log)" = "$(v check $T/chk8.log)" ] || fail "check says $(v check $T/chk8.log) where training said $(v val $T/cell.log) (--cell 8)"
# the loss as written down, worked out again from the net's answers: pairs in one sheet counted eight times, the normals' error by its root
for k in "1 0" "8 1"; do set -- $k; out/cube check $T/n/net.nwc $T/vl --side 96 --val-n 2 --same $1 --qroot $2 --whole 1 --out $T/c$1 > $T/c$1.log 2>&1 || { tail -3 $T/c$1.log; fail "check --same $1"; }; done
"$P" - $T/c1 $T/c1.log 1 0 $T/c8 $T/c8.log 8 1 << 'EOF'
import sys, re, numpy as np
H = 48; A = sys.argv[1:]; ch = lambda x: np.sqrt(x * x + .0025) - .05; seen = []
for D, log, same, root in (A[:4], A[4:]):
    same, root = float(same), int(root); T = []; Q = []; Z = []
    for i in range(2):
        g = lambda k, s: np.fromfile(f"{D}/v{i:02d}.{k}", "f4").reshape(s).astype(float); h = (H,) * 3; t, w, ph, wq = (g(k, h) for k in ("t.f32", "w.f32", "ph.f32", "wq.f32")); q, qn = (g(k, (6,) + h) for k in ("q.f32", "qnet.f32")); best = []
        for sg in (1, -1):
            r = ph - sg * t; l = .5 * (ch(r - (r * w).sum() / (w.sum() + 1)) * w).sum() / (w.sum() + 1)
            for d, W in zip((2, 6, 16, 40), (1, 1, 1, .5)):
                if d >= H * 3 // 4: continue
                for a in range(3): b = lambda x: (np.take(x, range(d, H), a), np.take(x, range(H - d), a)); (w1, w0), (r1, r0), (t1, t0) = b(w), b(r), b(t); ww = w1 * w0 * np.where((abs(t1 - t0) < .25) & (d > 6), same, 1); l += W / 3 * (ch(r1 - r0) * ww).sum() / (ww.sum() + 1)
            c, s = (((f(2 * np.pi * r)) * w).sum() / (w.sum() + 1) for f in (np.cos, np.sin)); best.append(l + .2 * (1 - np.sqrt(c * c + s * s + 1e-6)))
        T.append(min(best)); r = ph - (1, -1)[int(np.argmin(best))] * t; m = g("tb.f32", h) * g("wb.f32", h); n = z = 0   # whole steps: pairs on sheets' middles, half a turn to three and a half apart by the labels
        for d in (3, 4, 6, 8, 12, 16):
            for a in range(3): b = lambda x: (np.take(x, range(d, H), a), np.take(x, range(H - d), a)); (m1, m0), (r1, r0), (t1, t0) = b(m), b(r), b(t); dt = abs(t1 - t0); x = abs(r1 - r0); ww = m1 * m0 * dt / d * ((dt > .5) & (dt < 3.5)); n += (ww * np.clip((.5 - x) / .15, 0, 1) * (1 - np.cos(2 * np.pi * x))).sum(); z += ww.sum()
        Z.append(n / (z + .1)); e = ((q - qn) ** 2).sum(0); Q.append(((np.sqrt(e + .0004) - .02 if root else e) * wq).sum() / (wq.sum() + 1))
    s = open(log).read(); a, b = float(re.search(r"check 0 net .*? loss ([\d.]+)", s)[1]), float(re.search(r"loss of the normals ([\d.]+)", s)[1]); print(f"--same {same:g} --qroot {root}: turns {a:.4f}, by hand {np.mean(T):.4f}; normals {b:.4f}, by hand {np.mean(Q):.4f}"); assert abs(a - np.mean(T)) < .002 and abs(b - np.mean(Q)) < .001; seen += [a, b]
    a = float(re.search(r"loss of whole steps ([\d.]+)", s)[1]); print(f"    whole steps {a:.4f}, by hand {np.mean(Z):.4f}"); assert a > 0 and abs(a - np.mean(Z)) < .001
assert abs(seen[0] - seen[2]) > .002 and abs(seen[1] - seen[3]) > .01, "the options change nothing"
EOF
# 4. tiles as wsm tiles writes them; the net's, and the truth's through max's sync, field, sheets, join: the true turns come back
out/cube tiles $T/n/net.nwc $T/v/ct.u8 128 128 128 $T/vt --side 64 --overlap 16 > $T/tiles.log 2>&1 || { tail -3 $T/tiles.log; fail tiles; }
[ "$(cat $T/vt/t0000000.bin | wc -c)" = 131072 ] || fail "a tile's size"; "$P" tools/score.py tiles $T/v net=$T/vt | tee $T/score.txt
awk '/^0.12 mm/ { for (i = 1; i <= NF; i++) if ($i == "net") ok = substr($(i + 1), 1, 6) > .9 } END { exit !ok }' $T/score.txt || fail "the tiles are not the net's answer"
# the mean of saves: of one net with itself that net, to the bit; of a net and random weights neither, and as far from the one as from the other
mkdir -p $T/m1 $T/m2; out/cube mean $T/m1/net.nwc $T/n/net.nwc $T/n/net.nwc > $T/mean.log 2>&1 || { tail -3 $T/mean.log; fail mean; }
out/cube tiles $T/m1/net.nwc $T/v/ct.u8 128 128 128 $T/vm --side 64 --overlap 16 >> $T/mean.log 2>&1; cmp $T/vm/t0000000.bin $T/vt/t0000000.bin || fail "the mean of a net with itself is another net"
out/cube mean $T/m2/net.nwc $T/n/net.nwc $T/nw/net.nwc > $T/mean2.log 2>&1 || { tail -3 $T/mean2.log; fail mean; }
awk '/each net/ { a = $(NF - 1); b = $NF; ok = a > .001 && a - b < 1e-4 && b - a < 1e-4 } END { exit !ok }' $T/mean2.log || fail "the mean does not lie halfway"; tail -1 $T/mean2.log
if [ -n "${UW:-}" ]; then
  "$P" tests/cubebox.py $T/C 346 500 500 17 250 250 6 4; printf '0 250 250\n346 250 250\n' > $T/umb.txt; export UW_GRID="0 43 1024 80"
  out/cube tiles truth $T/C 346 500 500 $T/Ct
  "$UW" sync $T/Ct $T/C.f32 --umb-curve $T/umb.txt --whole --circ > $T/uw.log 2>&1; "$UW" field $T/Ct $T/C.f32.tsv $T/Cf.npy --umb $T/umb.txt --sense 1 --lock 0 --snap 1 >> $T/uw.log 2>&1
  for b in "0 200" "160 336"; do "$UW" sheets $T/Cf.npy ${b% *} ${b#* } $T/Cs.npy --sense 1 --near 0 --wrad .3 --patch 8 --nodes $T/Cn${b% *} --graph $T/Cn${b% *}.g >> $T/uw.log 2>&1; done
  "$UW" join $T/Cj $T/Cn0 $T/Cn160 >> $T/uw.log 2>&1; "$UW" turns $T/umb.txt $T/Cturns $T/Cj0 $T/Cj1 --native 1 --min 0 >> $T/uw.log 2>&1; [ -s $T/Cturns/turns.tsv ] || fail "no surfaces"
  "$P" tools/score.py nodes $T/C $T/umb.txt $T/Cj0 $T/Cj1 | tee $T/nodes.txt; awk '/^whole turns right/ { ok = $4 > .999 } END { exit !ok }' $T/nodes.txt || fail "the true turns do not come back"
fi
# 5. --fine: a view four times as fine lies where the picture does, however the window is turned and scaled; one put 12 voxels off is found out; a box without one is enlarged; a net learns with it, and with --sheets
F=$T/fine; mkdir -p $F/ok $F/off; "$P" -c "
import numpy as np, sys
c = np.fromfile('$T/a/ct.u8', 'u1').reshape(128, 128, 128); v = np.zeros((544, 560, 520), 'u1'); v[8:520, 20:532, 4:516] = c.repeat(4, 0).repeat(4, 1).repeat(4, 2); v.tofile('$F/v.u8')"
out/boxpack fine $F/v.u8 544 560 520 8 20 4 $F/ok/a.fine > /dev/null; out/boxpack fine $F/v.u8 544 560 520 8 32 4 $F/off/a.fine > /dev/null; echo $T/a > $F/l; printf '%s\n%s\n' $T/a $T/b > $F/l2
out/cube fine $F/l $F/ok 6 --side 64 | tee $F/ok.log | tail -1; grep -c ": fine" $F/ok.log | grep -qx 6 || fail "the fine view is not read"; out/cube fine $F/l $F/off 3 --side 64 > $F/off.log && fail "a view 12 voxels off passes"
out/cube fine $F/l2 $F/ok 8 --side 64 --seed 3 | grep -q enlarged || fail "a box without a fine view"
for k in "f --fine $F/ok" "s --sheets 1 --turns 0" "p --phase 1" "m --opt muon --lr .01"; do set -- $k; D=$F/net$1; shift; out/cube train $F/l2 $D --steps 2 --side 64 --w 8 --att 1 --workers 2 --perm 2 --val-n 0 "$@" > $D.log 2>&1 || { tail -3 $D.log; fail "training with $*"; }; done
grep "which sheet" $F/nets.log | awk '{ ok = $3 > .1 && $3 < 5 } END { exit !ok }' || fail "the loss of sheets"; out/cube middle $F/netf/net.nwc $F/l2 $F/m --fine $F/ok --side 64 | grep "2 boxes, 1 with" || fail "cube middle"
grep "^phase" $F/netp.log | awk '{ ok = $2 > .5 && $2 < 3 } END { exit !ok }' && grep -q "^phase 1" $F/netp/net.txt || fail "the loss of the phase"
out/cube middle $F/netp/net.nwc $F/l2 $F/mp --side 64 > /dev/null; [ $(wc -c < $F/m/t0000000.bin) = $((4 * 32768)) ] && [ $(wc -c < $F/mp/t0000000.bin) = $((6 * 32768)) ] || fail "the maps cube middle writes"
grep -q "arrays by Muon at 0.01" $F/netm.log && grep -q "^optimiser: muon" $F/netm/net.txt || fail "--opt muon"
o="--side 64 --w 8 --att 1 --workers 2 --perm 2 --val-n 0 --opt muon --lr .01 --steps 4 --warmup 1"; out/cube train $F/l2 $F/m4 $o > /dev/null || fail "four steps by Muon"; out/cube train $F/l2 $F/m22 $o --save 2 --minutes .00001 > /dev/null; out/cube train $F/l2 $F/m22 $o > $F/m22.log; grep -q "from step [1-3] of 4" $F/m22.log || fail "Muon goes on"
cut -f1-7 $F/m4/train.tsv > $F/m4.t; cut -f1-7 $F/m22/train.tsv | cmp - $F/m4.t || fail "Muon stopped and gone on with is not Muon in one go"
# the view joins a net that has learnt without it: grown, it answers as before to the last bit, with the view and without, and learns on
out/cube middle $F/netp/net.nwc $F/l2 $F/g0 --side 64 > /dev/null; mkdir -p $F/grown; out/cube grow $F/grown/net.nwc $F/netp/net.nwc | grep -q " new ones" || fail "cube grow"; out/cube grow $F/g.nwc $F/grown/net.nwc > /dev/null 2>&1 && fail "cube grow takes a net that has the view"
out/cube middle $F/grown/net.nwc $F/l2 $F/g1 --fine $F/ok --side 64 | grep -q "2 boxes, 1 with" && cmp $F/g0/t0000000.bin $F/g1/t0000000.bin && cmp $F/g0/t0000001.bin $F/g1/t0000001.bin || fail "a grown net answers otherwise"
out/cube train $F/l2 $F/netg --steps 2 --side 64 --w 8 --att 1 --workers 2 --perm 2 --val-n 0 --phase 1 --fine $F/ok --from $F/grown/net.nwc > $F/netg.log 2>&1 && grep -q "taken from" $F/netg.log && out/cube middle $F/netg/net.nwc $F/l2 $F/g2 --fine $F/ok --side 64 > /dev/null && ! cmp -s $F/g1/t0000000.bin $F/g2/t0000000.bin || fail "a grown net does not learn"
mkdir -p $F/lean; out/cube grow $F/lean/net.nwc $F/netp/net.nwc --fine-lean 1 > /dev/null && grep -q "^finelean 1" $F/lean/net.txt && out/cube middle $F/lean/net.nwc $F/l2 $F/g3 --fine $F/ok --side 64 > /dev/null && cmp $F/g0/t0000000.bin $F/g3/t0000000.bin || fail "a net grown with the lean view answers otherwise"
out/cube train $F/l2 $F/netl --steps 2 --side 64 --w 8 --att 1 --workers 2 --perm 2 --val-n 0 --phase 1 --fine $F/ok --fine-lean 1 --from $F/lean/net.nwc > $F/netl.log 2>&1 && grep -q "^finelean 1" $F/netl/net.txt && out/cube middle $F/netl/net.nwc $F/l2 $F/g4 --fine $F/ok --side 64 > /dev/null && ! cmp -s $F/g3/t0000000.bin $F/g4/t0000000.bin || fail "--fine-lean 1 does not learn"
printf '0 4 6 8\n1 32 32 32\n' > $F/at; out/cube middle $F/netf/net.nwc $F/l2 $F/m2 --fine $F/ok --at $F/at --side 64 | grep -q "2 windows, 1 with" && cmp $F/m/t0000001.bin $F/m2/t0000001.bin || fail "cube middle --at"
echo $R/r.syn > $F/lr; sed 's/^wind,v3/wind,run/' $R/bar.tsv > $F/run.tsv; out/cube middle $F/netf/net.nwc $F/lr $F/m3 --side 64 --real 1 --forbidden $R/bar.tsv > /dev/null || fail "cube middle refuses a judge's box"
out/cube middle $F/netf/net.nwc $F/lr $F/m3 --side 64 --real 1 --forbidden $F/run.tsv > /dev/null 2>&1 && fail "cube middle reads where no net may run"
"$P" -c "import numpy as np; np.fromfile('$T/b/ct.u8', 'u1').reshape(128, 128, 128)[32:96, 32:96, 32:96].tofile('$F/b.u8')"; out/cube tiles $F/netf/net.nwc $F/b.u8 64 64 64 $F/t --side 64 --overlap 0 --minfg 0 > /dev/null
"$P" -c "
import numpy as np
a, b = (np.fromfile(f, '<i2', 32 ** 3) / 2048. for f in ('$F/t/t0000000.bin', '$F/m/t0000001.bin')); d = a - b; d -= np.median(d); q = np.percentile(abs(d), 99); print('tiles and middle, enlarged alike, 99 % within', q.round(3)); raise SystemExit(int(q > .1))" || fail "cube tiles of a net with a 2.4 um view"
# 6. --centre: the way out from the scroll's middle, on a box whose rings go round a known point, is its sheets' own direction, however the window is turned; from a file for a box of a real scan as well; a net starts as without it, and learns with it
C=$T/cen; mkdir -p $C; box cen/a 128 -2000 60 5; echo "axis -2000 60 -2000 60" >> $C/a/box.txt; echo $C/a > $C/l
for k in "0 0" "2 1"; do set -- $k; out/cube dump $C/l $C/d$1 24 --side 64 --hard 0 --perm $1 --flip $2 --centre - > /dev/null; done; out/cube dump $C/l $C/dn 1 --side 64 > /dev/null; [ ! -e $C/dn/w00.cen.f32 ] || fail "told without --centre"
"$P" -c "
import numpy as np
m = []
for d in '02':
    v, told = [], 0
    for i in range(24):
        c = np.fromfile(f'$C/d{d}/w{i:02d}.cen.f32', 'f4').reshape(6, 4, 4, 4); n = np.fromfile(f'$C/d{d}/w{i:02d}.n.i8', 'i1').reshape(32, 32, 32, 3) / 127.; p = np.fromfile(f'$C/d{d}/w{i:02d}.pap.u8', 'u1').reshape(32, 32, 32) > 0; told += c[3].all()
        if c[3].all(): u = c[:3].repeat(8, 1).repeat(8, 2).repeat(8, 3).transpose(1, 2, 3, 0); v.append(abs((n * u).sum(-1))[p].mean())
        else: assert not c.any()
    m.append(np.array(v)); print('told', told, 'of 24 windows; its way out along the sheets\' own', np.mean(v).round(3))
raise SystemExit(int(not (15 < len(m[0]) < 24 and np.allclose(m[0], m[1], atol=.02) and m[0].mean() > .97)))" || fail "the way out from the middle"
for n in 1 2; do for k in "with --centre -" "without"; do set -- $k; D=$C/n$1$n; shift; out/cube train $C/l $D --steps $n --side 64 --w 8 --att 1 --workers 2 --perm 2 --val-n 0 "$@" > $D.log 2>&1 || { tail -3 $D.log; fail "training with $*"; }; done; done
grep -q "^centre 1" $C/nwith1/net.txt || fail "the net does not say that it is told"; for k in with without; do grep "^step 1 " $C/n${k}1.log | sed 's/|.*//'; done | uniq -c | grep -q "^ *2 step 1 " || fail "the first step is not the same with and without"
out/cube tiles $C/nwith2/net.nwc $F/b.u8 64 64 64 $C/t0 --side 64 --overlap 0 --minfg 0 > /dev/null; out/cube tiles $C/nwith2/net.nwc $F/b.u8 64 64 64 $C/t1 --side 64 --overlap 0 --minfg 0 --axis -100,60,-100,60 > /dev/null; cmp -s $C/t0/t0000000.bin $C/t1/t0000000.bin && fail "cube tiles does not hear --axis"
# and such a net takes the 2.4 um view later as well, told and untold
mkdir -p $C/grown; out/cube grow $C/grown/net.nwc $C/nwith2/net.nwc --fine-lean 1 | grep -q " new ones" && grep -q "^centre 1" $C/grown/net.txt || fail "cube grow, a net that is told the middle"; for n in nwith2 grown; do out/cube middle $C/$n/net.nwc $C/l $C/m$n --side 64 --centre - > /dev/null; done; cmp $C/mnwith2/t0000000.bin $C/mgrown/t0000000.bin || fail "a told net answers otherwise when grown"
out/cube train $C/l $C/ng --steps 1 --side 64 --w 8 --att 1 --workers 2 --perm 2 --val-n 0 --centre - --fine $F/ok --fine-lean 1 --from $C/grown/net.nwc > $C/ng.log 2>&1 && grep -q "taken from" $C/ng.log || { tail -3 $C/ng.log; fail "a grown net that is told does not learn"; }
echo "tests/cube.sh: ok"
