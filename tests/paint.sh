#!/bin/sh
# paint.sh: the painter and its check, on the CPU, with stand-in boxes made by formula (no real CT, no network, no GPU). Needs MCCDIR, NWC (built), NWC_MCC, NWC_CACHE, and PY: python with numpy and scipy.
# Minutes the first time (kernels are compiled), under one after. It proves the machinery, not the look: that needs a trained net (docs/painter.md).
set -e
cd "$(dirname "$0")/.."
: "${PY:=python3}" "${NWC:?a built nwc}" "${T:=out/tpaint}"
export NWC_BACKEND=cpu MCUDA_BACKEND=cpu NWC_TUNE=0 NWC_SEARCH=0 NWC_THREADS="${NWC_THREADS:-4}" OPENBLAS_NUM_THREADS=2
C="$PY tools/paintcheck.py"; P=out/paint; [ -e $P ] || P=out/paint.exe; n=0
ok() { n=$((n + 1)); echo "ok $n: $1"; }
no() { if "$@" > "$T/no.log" 2>&1; then echo "FAIL: should have been refused: $*"; exit 1; fi; }
[ -n "$NOBUILD" ] || sh build.sh paint
mkdir -p "$T/d"
rm -f "$T"/net/state.nwc "$T"/net/painter.net

# 1. the check itself: passes an untouched box, catches each planted fault, over loose and tight sheets
for q in a,5,8,9,.15 b,5,1,2,.2; do
  IFS=, read -r k z y x p <<X
$q
X
  $C make "$T/$k" --org $z,$y,$x --n 128,160,160 --pitch $p
  $C check "$T/$k" "$T/$k"
  for f in shift lose add; do $C plant "$T/$k" "$T/$k-$f" $f; no $C check "$T/$k" "$T/$k-$f"; cat "$T/no.log"; done
done
ok "the check passes the untouched box and catches planted shifts, lost and added sheets"
$C plant "$T/a" "$T/a-bridge" bridge; no $C check "$T/a" "$T/a-bridge"; cat "$T/no.log"; grep -q '^checked FAILED' "$T/a-bridge/box.txt"; ok "a gap filled over .4 mm between two sheets is caught, and written down"
$C make "$T/thin" --org 5,8,9 --n 16,256,256 --pitch .15; $C plant "$T/thin" "$T/thin-n" none; $C plant "$T/thin" "$T/thin-l" lose
no $C check "$T/thin" "$T/thin-l" "$T/thin" "$T/thin-n"; cat "$T/no.log"; [ "$(grep -c '^ok' "$T/no.log")$(grep -c '^FAIL' "$T/no.log")" = 11 ]; grep -q '^checked ok' "$T/thin-n/box.txt"; ok "stacks of 16 slices are checked, and a failure does not end the list"

# 2. R moves no sheet
$P coarse "$T/a" "$T/c.f32" --rn 0; mkdir -p "$T/ar"; cp "$T/a"/* "$T/ar/"
$PY - "$T" <<'X'
import sys, numpy as np
t = sys.argv[1]; c = np.fromfile(t + "/c.f32", np.float32); np.clip(np.rint(85 + 40 * c), 1, 255).astype(np.uint8).tofile(t + "/ar/ct.u8")
X
$C check "$T/a" "$T/ar"; ok "R leaves sheets where they are"
$P turn "$T/a" "$T/t.f32"
$PY - "$T" <<'X'
import sys, numpy as np
t = sys.argv[1]; n = (128, 160, 160); h = tuple(k // 2 for k in n); q = np.fromfile(t + "/t.f32", "<f4").reshape(3, *n); p = np.fromfile(t + "/a/ph.f32", "<f4").reshape(h); ok = np.isfinite(p); z = np.where(ok, np.exp(2j * np.pi * np.nan_to_num(p)), 0)
np.stack([np.rint(z.real * 127), np.rint(z.imag * 127), 127 * ok]).astype("i1").tofile(t + "/a/turn.i8")   # the training box gets it as a real box would
w = (q[0] + 1j * q[1])[:, :, :].reshape(h[0], 2, h[1], 2, h[2], 2).mean((1, 3, 5)); k = q[2].reshape(h[0], 2, h[1], 2, h[2], 2).min((1, 3, 5)) > 0; k[[0, -1]] = k[:, [0, -1]] = k[:, :, [0, -1]] = False
e = abs(np.angle(w[k] / z[k])) / 2 / np.pi; print("turn: known", k.mean().round(3), "of the cells, off by", e.mean().round(4), "worst", e.max().round(3)); sys.exit(not (k.mean() > .3 and e.mean() < .01 and np.percentile(e, 99) < .05))
X
ok "the net is told the turn where the labels have it"

# 3. training: runs, learns, goes on where it stopped
printf 'rank\tscroll\tvolume\tlevel\tum\tstyle\n1\tZ\t0-9.362um-1.2m-113keV-masked.zarr\t0\t9.362\tnone\n1\tA\t1-9.362um-1.2m-113keV-masked.zarr\t0\t9.362\tone\n1\tB\t2-8.640um-1.2m-116keV-masked.zarr\t0\t8.64\ttwo\n2\tB\t2-8.640um-1.2m-116keV-masked.zarr\t0\t8.64\ttwo\n1\tB\t3-2.4um-masked.zarr\t0\t2.4\tfine\n' > "$T/list.tsv"
for s in one two; do mkdir -p "$T/d/${s}_r1"; done; cp "$T/a/ct.u8" "$T/a/box.txt" "$T/a/turn.i8" "$T/d/one_r1/"; rm "$T/a/turn.i8"; cp "$T/b/ct.u8" "$T/b/box.txt" "$T/d/two_r1/"
tr="$P train --list $T/list.tsv --data $T/d --out $T/net --batch 2 --patch 32 --width 8 --lr 3e-3 --warm 5 --say 20 --smax 3 --noR .1"
$tr --steps 160 --until 60 | tee "$T/tr.log"; $tr --steps 160 | tee -a "$T/tr.log"
grep -q 'going on from step 60' "$T/tr.log"; grep -q '2 boxes (2 more in the list are not there), 1 with turns' "$T/tr.log"
[ "$(head -c 4000 "$T/net/painter.net" | grep -a '^scroll ' | tr -d '\r' | tr '\n' ' ')" = 'scroll Z scroll A scroll B ' ]   # every scroll of the list has its number, also one whose boxes come later
awk -F'\t' 'NR == 1 { a = $2 } { b = $2 } END { print "loss", a, "->", b; exit !(b < .9 * a) }' "$T/net/loss.tsv"
$P styles "$T/net/painter.net" | grep -q '^two.*B:8.640um-1.2m-116keV-L0'; ok "the net trains, learns and goes on where it stopped"
mkdir -p "$T/dm/one_r1" "$T/dm/two_r1"; cp "$T/d/one_r1/"* "$T/dm/one_r1/"; cp "$T/d/two_r1/box.txt" "$T/dm/two_r1/"
$PY - "$T" <<'X'
import sys, numpy as np
t = sys.argv[1]; n = [int(v) for v in next(l for l in open(t + "/d/two_r1/box.txt") if l.startswith("n ")).split()[1:4]]; v = np.fromfile(t + "/d/two_r1/ct.u8", "u1").reshape(n); z, y, x = np.indices(n)
w = v.copy(); g = np.random.default_rng(1); a = z > .8 * n[0]; w[a] = np.clip(45 + 8 * g.standard_normal(int(a.sum())), 1, 255); w[(y + .7 * x) < .55 * n[1] + 9 * np.sin(z / 9)] = 0; d = w < 55; w[d & (g.random(n) < .05)] = 0; w.tofile(t + "/dm/two_r1/ct.u8"); print("masked %.2f, lone zeros %.4f" % ((w == 0).mean(), (d & (w == 0) & ~((y + .7 * x) < .55 * n[1] + 9 * np.sin(z / 9))).mean()))
X
$P train --list "$T/list.tsv" --data "$T/dm" --out "$T/netm" --batch 1 --patch 32 --width 8 --steps 1 > "$T/mask.log"; for q in net netm; do $P styles "$T/$q/painter.net" | grep '^two' | tr -d '\r' | awk '{ print $(NF - 2), $NF }'; done | tee "$T/greys.txt"
awk 'NR == 1 { p = $2 } NR == 2 { exit !(($1 - 45) ^ 2 <= 16 && ($2 - p) ^ 2 <= 16) }' "$T/greys.txt"; ok "masked ground and lone zeros leave the levels of air (45) and papyrus where they are"
sed 's/\tA\t/\tPHerc0332\t/' "$T/list.tsv" > "$T/bad.tsv"
no $P train --list "$T/bad.tsv" --data "$T/d" --out "$T/net2" --patch 32; grep -q 'test scroll' "$T/no.log"; ok "PHerc0332 is refused"
sed 's/\tA\t/\tPHerc0841\t/' "$T/list.tsv" > "$T/bad.tsv"
no $P train --list "$T/bad.tsv" --data "$T/d" --out "$T/net2" --patch 32; grep -q 'scroll of the ladder' "$T/no.log"
gp() { printf 'rank\tscroll\tvolume\tlevel\tum\tz\ty\tx\tside\tstyle\n1\tPHerc1203\t%s-9.362um-1.2m-113keV-masked.zarr\t%s\t9.362\t%s\t0\t0\t128\tone\n' "$@" > "$T/bad.tsv"; }
for q in "20250820131727 0 12544" "20250820131727 1 6208" "20260101000000 0 0"; do
  # shellcheck disable=SC2086
  gp $q; no $P train --list "$T/bad.tsv" --data "$T/d" --out "$T/net2" --patch 32; grep -Eq 'reserved by the prize|another scan' "$T/no.log"
done
gp 20250820131727 0 12416; $P train --list "$T/bad.tsv" --data "$T/d" --out "$T/net3" --batch 1 --patch 32 --width 8 --steps 1 > "$T/gp.log"; ok "scrolls of the ladder, reserved thirds and other scans of the prize's scrolls are refused, a box below the third is not"

# 4. use: the same bytes again, labels unchanged, two boxes the same where they share whole tiles (a tile reaches 28 voxels, R 9)
$C make "$T/e" --org 5,8,9 --n 96,80,80 --pitch .15; $C make "$T/f" --org 5.0784,8,9 --n 96,80,80 --pitch .15
use="--net $T/net/painter.net --tile 32 --halo 4 --ramp 8 --batch 8 --steps 2"
printf '%s\n' "$T/e $T/p1 one 7" "$T/e $T/p2 one 7" "$T/f $T/p3 one 7" "$T/e $T/p4 A:8.640um-1.2m-116keV-L0 7" "$T/e $T/p5 one 8" > "$T/jobs"
$P many "$T/jobs" $use
cmp "$T/p1/ct.u8" "$T/p2/ct.u8"; no cmp "$T/p1/ct.u8" "$T/p4/ct.u8"; no cmp "$T/p1/ct.u8" "$T/p5/ct.u8"
for f in ph.f32 n.i8 w.f32 m.u8; do cmp "$T/e/$f" "$T/p1/$f"; done
grep -q '^painted one 7' "$T/p1/box.txt"; $C seam "$T/p1" "$T/p3" 38; ok "same seed, same bytes; labels untouched; neighbours agree"
no $P "$T/a" "$T/p6" --net "$T/net/painter.net" --style nobody; ok "an unknown style is refused"
$P "$T/e" "$T/p7" $use --style one --seed 7 --rs 0 --order 2 --gt 1.5; $P "$T/e" "$T/p8" $use --style one --seed 7 --rs 0 --turn 0; no cmp "$T/p7/ct.u8" "$T/p8/ct.u8"; no $P "$T/ar" "$T/p9" --net "$T/net/none.net"; ok "painted from the turn alone, and it is heard"
"$PY" tools/paintsame.py selftest; ok "a gap filled and a sheet emptied are found, a box as it should be passes"
"$PY" tools/twice.py selftest; ok "two readings of one box: another sign and zero are no difference, a turn too many is"
echo "paint: all $n passed"
