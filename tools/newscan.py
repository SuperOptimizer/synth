"""newscan.py BOX.. OUTDIR [--pad 48]: the same place in the scan's new reconstruction. BOX: a folder of tools/realbox.py (ct.u8, box.txt) cut from an old one; the new volume is the scroll's row in data/real.tsv whose note says "new of OLDSCAN".
Found by the picture itself: first four voxels in one, +- PAD of the full ones to every side and three times as far along z, then 27 pieces of 64^3 at full size, +- 8. OUTDIR/BOX has ct.u8 and box.txt, cut at whole voxels (so nothing is smeared), and place.txt:
the shift left, by a matrix (new = old + shift, voxels of the whole scans, z y x, at the box's middle, and its slopes), the pieces' likeness and how far they lie off it. fib.npz (points along fibres in the old scan's voxels: pts), where BOX has one, is moved along.
Everything is fetched through tools/vcbox.py's rule. A box whose pieces do not match (likeness under .5 in more than a third) is refused and not written."""
import argparse, os, shutil, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import realbox as R
def smooth(v, s):
    for a in range(3): k = np.fft.rfftfreq(v.shape[a]) if a == 2 else np.fft.fftfreq(v.shape[a]); q = [1, 1, 1]; q[a] = -1; f = np.fft.rfft if a == 2 else np.fft.fft; g = np.exp(-2 * (np.pi * k * s) ** 2).reshape(q); v = np.fft.irfft(f(v, axis=a) * g, n=v.shape[a], axis=a) if a == 2 else np.fft.ifft(f(v, axis=a) * g, axis=a).real
    return v
def fine(v, a, b): m = v > 0; v = np.where(m, v, v[m].mean() if m.any() else 0).astype("f4"); return (smooth(v, a) - smooth(v, b)) * m
RF = lambda v, S: np.fft.rfftn(v, S, (0, 1, 2))
def match(x, z):
    """x in the larger z, both without their broad greys: the likeness (-1 .. 1) and the first voxel of x in z, to parts of a voxel"""
    x = x - x.mean(); S = z.shape; F = RF(z, S); G = np.conj(RF(x, S)); O = np.conj(RF(np.ones(x.shape), S)); c = tuple(slice(0, p - q + 1) for p, q in zip(S, x.shape)); ir = lambda f: np.fft.irfftn(f, S, (0, 1, 2))[c]
    r = ir(F * G) / np.sqrt((x * x).sum() * np.maximum(ir(RF(z * z, S) * O) - ir(F * O) ** 2 / x.size, 1e-6)); m = np.unravel_index(r.argmax(), r.shape); s = np.array(m, float)
    for a in range(3):
        if 0 < m[a] < r.shape[a] - 1: h = [r[tuple(v + (e if i == a else 0) for i, v in enumerate(m))] for e in (-1, 0, 1)]; s[a] += .5 * (h[0] - h[2]) / min(h[0] - 2 * h[1] + h[2], -1e-9)
    return float(r.max()), s
def fetch(z, lv, o, n, out): R.volbox(z, lv, list(map(int, o)), list(map(int, n)), out); return np.fromfile(out + "/ct.u8", "u1").reshape(n)
def again(d, out, pad):
    b = {l.split()[0]: l.split()[1:] for l in open(d + "/box.txt") if l.strip()}; s, old = b["real"][0].split("/"); at = np.array([int(v) for v in b["at"]]); n = tuple(int(v) for v in b["n"]); um = float(b["um"][0])
    if b["real"][2] != "0": raise ValueError("only boxes at a scan's full size")
    new = [r["volume"] for r in R.table("real.tsv") if r["scroll"] == s and ("new of " + old.split("-")[0]) in (r.get("note") or "")]
    if len(new) != 1: raise ValueError(f"no new scan of {s}/{old} in data/real.tsv")
    z = f"{s}/volumes/{new[0]}"; x = np.fromfile(d + "/ct.u8", "u1").reshape(n); t = out + ".part"; shutil.rmtree(t, ignore_errors=True); os.makedirs(t)
    P = np.array([3 * pad, pad, pad]) // 4 * 4; lo = np.maximum((at - P) // 4, 0); m = tuple(int(v) for v in (np.array(n) + 2 * P) // 4); q = tuple(v // 4 for v in n); xs = x[:q[0] * 4, :q[1] * 4, :q[2] * 4].reshape(q[0], 4, q[1], 4, q[2], 4).mean((1, 3, 5))
    r0, c = match(fine(xs, .5, 5), fine(fetch(z, 2, lo, m, t + "/c"), .5, 5)); sh = np.rint((lo + c) * 4 - at).astype(int)
    if r0 < .4: raise ValueError(f"not found: likeness {r0:.2f} at shift {sh}")
    M = 8; v = fetch(z, 0, at + sh - M, tuple(k + 2 * M for k in n), t + "/f"); L = []
    for i in np.ndindex(3, 3, 3):
        o = np.array([int(8 + (k - 80) * j / 2) for k, j in zip(n, i)]); r, w = match(fine(x[tuple(slice(p, p + 64) for p in o)].astype("f4"), .7, 4), fine(v[tuple(slice(p, p + 64 + 2 * M) for p in o)].astype("f4"), .7, 4)); L.append((*(at + o + 31.5), *(w - M + sh), r))
    L = np.array(L); g = L[:, 6] > .5
    if g.mean() < 2 / 3: raise ValueError(f"pieces do not match: {g.sum()} of 27, likeness {np.median(L[:, 6]):.2f}")
    mid = at + np.array(n) / 2 - .5; A = np.column_stack([np.ones(27), L[:, :3] - mid]); k = g.copy()
    for _ in range(3): C = np.linalg.lstsq(A[k], L[k, 3:6], rcond=None)[0]; e = np.abs(A @ C - L[:, 3:6]).max(1); k = g & (e < max(3 * np.median(e[g]), .3))
    a2 = at + np.rint(C[0]).astype(int); e = np.linalg.norm(A @ C - L[:, 3:6], axis=1)[g]; c = tuple(slice(int(p), int(p) + w) for p, w in zip(a2 - (at + sh - M), n))
    if min(s_.start for s_ in c) < 0 or any(s_.stop > w for s_, w in zip(c, v.shape)): raise ValueError("the pieces lie past the margin")
    v[c].tofile(t + "/ct.u8"); shutil.rmtree(t + "/c"); shutil.rmtree(t + "/f")
    open(t + "/box.txt", "w").write(f"um {um:.4f}\norg {' '.join(f'{p * um / 1000:.4f}' for p in a2)}\nn {' '.join(map(str, n))}\nreal {s}/{new[0]} level 0\nat {' '.join(map(str, a2))}\nsource volcomp\n")
    open(t + "/place.txt", "w").write(f"old {s}/{old} at {' '.join(map(str, at))}\nshift {' '.join('%.3f' % w for w in C[0])}\nslopes {' '.join('%.6f' % w for w in C[1:].T.ravel())}\nlikeness {np.median(L[:, 6]):.3f} least {L[:, 6].min():.3f} pieces {g.sum()} of 27\noff {np.median(e):.3f} most {e.max():.3f}\nzeros {(v[c] == 0).mean():.4f} old {(x == 0).mean():.4f}\n")
    if os.path.exists(d + "/fib.npz"): f = dict(np.load(d + "/fib.npz", allow_pickle=True)); p = f["pts"].astype(float); f["pts"] = (p + C[0] + (p - mid) @ C[1:]).astype(f["pts"].dtype if f["pts"].dtype.kind == "f" else "f4"); np.savez(t + "/fib.npz", **f)
    shutil.rmtree(out, ignore_errors=True); os.replace(t, out); return C[0], np.median(L[:, 6]), int(g.sum()), np.median(e)
if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); q.add_argument("box", nargs="+"); q.add_argument("--pad", type=int, default=48); a = q.parse_args(); *B, O = a.box; bad = 0
    for d in B:
        o = f"{O}/{os.path.basename(d.rstrip('/'))}"
        if os.path.exists(o + "/place.txt"): continue
        try: c, r, g, e = again(d.rstrip("/"), o, a.pad); print(f"{os.path.basename(o)}: shift {c.round(2)} voxels, likeness {r:.2f}, {g} of 27 pieces, {e:.2f} voxels off", flush=True)
        except (ValueError, SystemExit) as x: bad += 1; shutil.rmtree(o + ".part", ignore_errors=True); print(f"LEFT OUT {os.path.basename(o)}: {x}", flush=True)
    sys.exit(bad > 0)
