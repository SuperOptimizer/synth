"""realcube_check.py make DIR | say DIR: `cube --real 1`. make: from a drawn box DIR/a (tests/cubebox.py, the axis outside it) its twin DIR/r as a box of a real scan, turns known only within .2 of a whole one, and a file of forbidden places that lets it in (ok.tsv) and two that do not. say: the windows of both (cube dump, DIR/da and DIR/dr) are the same picture, and the twin's labels are the drawn box's wherever they are known"""
import os, shutil, sys, numpy as np
D = sys.argv[2]; H = 32
if sys.argv[1] == "make":
    a, r = D + "/a", D + "/r"; os.makedirs(r, exist_ok=True); B = {l.split()[0]: l.split()[1:] for l in open(a + "/box.txt")}; n = [int(v) for v in B["n"]]; h = [v // 2 for v in n]
    T, ph = [np.fromfile(f"{a}/{f}.f32", "<f4").reshape(h) for f in ("T", "ph")]; w = T - ph; w = np.where(w < 0, w + 1, w); t = T - w; assert max(np.nanmax(abs(np.diff(t, axis=k))) for k in range(3)) < .5   # (the angle runs on through its step)
    k = np.isfinite(t) & (abs(t - np.rint(t)) < .2); np.where(k, np.rint(t * 512), -32768).astype("<i2").tofile(r + "/ph.i16"); [shutil.copy(f"{a}/{f}", r) for f in ("ct.u8", "m.u8", "see.u8")]
    open(r + "/box.txt", "w", newline="\n").write("um 9.6\nn %d %d %d\nreal PHercX/20250101-9.600um-x.zarr level 0\nat 100 200 300\nstep 1\n" % tuple(n))
    head = "not_for\tscroll\tscan\tum\tz0\ty0\tx0\tz1\ty1\tx1\tround_um\twhy\n"; seen = "-\tPHercX\t20250101\t9.6" + "\t-" * 6 + "\t0\tlooked at\n"; bar = "wind,v3\tPHercX\t20250101\t9.6\t%d\t-\t-\t-\t-\t-\t0\ta test's bar\n"
    for f, L in (("ok", [seen, bar % (100 + n[0])]), ("bar", [seen, bar % (99 + n[0])]), ("new", [seen.replace("20250101", "20250102")])): open(f"{D}/{f}.tsv", "w", newline="\n").write(head + "".join(L) + f"# end {len(L)}\n")
else:
    s = []; worst = 0
    for i in range(6):
        g = lambda d, k, t, s: np.fromfile(f"{D}/{d}/w{i:02d}.{k}", t).reshape(s); assert (g("da", "ct.u8", "u1", -1) == g("dr", "ct.u8", "u1", -1)).all(), "another picture"
        wa, wr, pr, pa = g("da", "w.f32", "f4", -1), g("dr", "w.f32", "f4", -1), g("dr", "pap.u8", "u1", -1) > 0, g("da", "pap.u8", "u1", -1) > 0; assert (wa[wr > 0] == wr[wr > 0]).all() and not pr[~pa].any(), "more known than there is"
        d = (g("da", "t.f32", "f4", -1) - g("dr", "t.f32", "f4", -1))[wr > 0]; worst = max(worst, np.percentile(abs(d - np.median(d)), 99)); s.append((wr > 0).sum() / (wa > 0).sum())
        q, p = g("da", "n.i8", "i1", (-1, 3)) / 127., g("dr", "n.i8", "i1", (-1, 3)) / 127.; k = (abs(p).sum(1) > 0) & pr; c = np.degrees(np.arccos(np.clip(abs((q[k] * p[k]).sum(1)) / np.linalg.norm(q[k], axis=1) / np.linalg.norm(p[k], axis=1), 0, 1))); assert k.sum() > .8 * pr.sum() and np.percentile(c, 90) < 12, ("normals", k.sum() / pr.sum(), np.percentile(c, [50, 90, 99]))
    assert worst < .02 and .25 < min(s) and max(s) < .6, (worst, s); print(f"a real box's windows: the same picture; turns within {worst:.3f} of the drawn box's; {min(s):.2f} to {max(s):.2f} of the ground known")
