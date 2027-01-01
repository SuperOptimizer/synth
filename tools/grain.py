"""grain.py LIST [SEED 1]: beside each box's ct.u8 four altered copies for `cube train --blurred 4`, so that a net must learn the fibres (docs/runs-december.md, "fibres asked for"). On the card (torch); DEV=cpu without; TO=DIR writes into DIR/BOX instead
ct.1..3.u8: the broad grey of the layers taken away, wholly or partly: the picture less k times (its mean in the layers' plane less the mean round about). In the plane by sd 5 to 10 voxels, a draw a box; round about by sd 8 to 20, a draw a copy.
            1: k = 1. 2: k from a field that wavers from place to place, about .6 to 1. 3: the same about .1 to .9
            The wavering is smooth noise of sd 4 to 20 voxels that knows nothing of the labels: how much is taken away tells nothing of where a layer or a sheet ends
ct.4.u8:    smoothed, by the draws of tools/blurbox.py (across the layers sd 0 to 1.5, in their plane 0 to 6)
grain.txt holds the draws. Nothing here reads a label"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import boxes
import sys, os, time, numpy as np, torch, torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
dev = os.environ.get("DEV", "cuda")
def g1(v, sd):
    r = int(3.5 * sd + 1); k = torch.exp(-torch.arange(-r, r + 1, device=dev, dtype=torch.float32) ** 2 / 2 / sd ** 2); k /= k.sum(); x = v[None, None]
    for a in range(3): p = [0] * 6; p[2 * (2 - a)] = p[2 * (2 - a) + 1] = r; s = [1, 1, 1]; s[a] = 2 * r + 1; x = F.conv3d(F.pad(x, p, mode="replicate"), k.view(1, 1, *s))
    return x[0, 0]
def wide(v, sd):   # for sd over 6: at half the voxels
    return g1(v, sd) if sd <= 6 else F.interpolate(g1(F.avg_pool3d(v[None, None], 2)[0, 0], sd / 2)[None, None], scale_factor=2, mode="trilinear", align_corners=False)[0, 0]
def normals(v):   # across the layers: the main direction of the gradients (sd 5 voxels), a cell of 2^3 voxels each; largest eigenvector in closed form
    G = torch.gradient(g1(v, 1.2)); J = [g1(F.avg_pool3d((G[i] * G[j])[None, None], 2)[0, 0], 2.5).double() for i in range(3) for j in range(i, 3)]; a, b, c, d, e, f = J; q = (a + d + f) / 3; p = torch.sqrt(((a - q) ** 2 + (d - q) ** 2 + (f - q) ** 2 + 2 * (b * b + c * c + e * e)) / 6).clamp(min=1e-12); A, D, E, b1, c1, e1 = (a - q) / p, (d - q) / p, (f - q) / p, b / p, c / p, e / p
    l = q + 2 * p * torch.cos(torch.acos(((A * (D * E - e1 * e1) - b1 * (b1 * E - e1 * c1) + c1 * (b1 * e1 - D * c1)) / 2).clamp(-1, 1)) / 3); r = [torch.stack(x, -1) for x in ((a - l, b, c), (b, d - l, e), (c, e, f - l))]; best = None
    for x, y in ((0, 1), (0, 2), (1, 2)):
        n = torch.linalg.cross(r[x], r[y]); s = (n * n).sum(-1, keepdim=True); best = (n, s) if best is None else (torch.where(s > best[1], n, best[0]), torch.maximum(s, best[1]))
    return (best[0] / best[1].sqrt().clamp(min=1e-30)).float()
def disc(sd):   # 21 points in the plane with weights whose spread is sd
    r = np.arange(-2, 3) * .9; a, b = (x.ravel() for x in np.meshgrid(r, r)); k = np.hypot(a, b) < 2.1; a, b = a[k], b[k]; w = np.exp(-(a ** 2 + b ** 2) / 2); w /= w.sum(); s = sd / np.sqrt((w * a * a).sum()); return a * s, b * s, w
def move(v, m, ways):   # the weighted mean of v at places moved along unit fields: ways, a list of (weight, ((length, field), ..))
    n = v.shape; out = torch.zeros(v.numel(), device=dev); h = torch.tensor(n, device=dev, dtype=torch.float32) - 1
    for lo in range(0, v.numel(), 1 << 23):
        i = torch.arange(lo, min(lo + (1 << 23), v.numel()), device=dev); p = torch.stack([i // (n[1] * n[2]), i // n[2] % n[1], i % n[2]], 1); c = p // 2; f = [x[c[:, 0], c[:, 1], c[:, 2]] for x in m]; p = p.float(); s = torch.zeros(len(i), device=dev)
        for w, L in ways:
            q = p.clone()
            for l, k in L: q += float(l) * f[k]
            s += float(w) * F.grid_sample(v[None, None], (q / h * 2 - 1).flip(1)[None, None, None], mode="bilinear", padding_mode="border", align_corners=True).view(-1)
        out[lo:lo + (1 << 23)] = s
    return out.view(n)
def plane(v, m, sd):   # two rounds of 21 points, the second turned by an eighth: together sd
    a, b, w = disc(sd / 2 ** .5); c = 2 ** -.5; v = move(v, m, [(z, ((x, 1), (y, 2))) for x, y, z in zip(a, b, w)]); return move(v, m, [(z, ((c * (x - y), 1), (c * (x + y), 2))) for x, y, z in zip(a, b, w)])
def field(n, sd, g): x = g1(torch.randn([(k + 1) // 2 for k in n], device=dev, generator=g), sd / 2); return F.interpolate(((x - x.mean()) / x.std())[None, None], size=tuple(n), mode="trilinear", align_corners=False)[0, 0]
def copies(u, i, seed):
    r = np.random.default_rng([seed, i, 7]); g = torch.Generator(dev).manual_seed(int(r.integers(1 << 40))); v = u.float(); n = normals(v); e = torch.zeros_like(n); k = n[..., 0].abs() < .7; e[k] = torch.tensor([1., 0, 0], device=dev); e[~k] = torch.tensor([0, 1., 0], device=dev); t = torch.linalg.cross(n, e); t /= t.norm(dim=-1, keepdim=True); m = [n, t, torch.linalg.cross(n, t)]
    sd = r.uniform(5, 10); sh = plane(v, m, sd); say = [f"in the plane {sd:.2f}"]
    for c in range(3):
        wd = r.uniform(8, 20); fs = r.uniform(4, 20); k0 = (1, r.uniform(.6, 1), r.uniform(.1, .9))[c]; amp = (0, .3, .4)[c]; k = 1. if c == 0 else (k0 + amp * field(u.shape, fs, g)).clamp(0, 1); say.append(f"{c + 1} round about {wd:.2f} share {k0:.3f} wavering {amp} over {fs:.2f}"); yield c + 1, v - k * (sh - wide(v, wd)), None
    sa, sp = r.uniform(0, 1.5), r.uniform(0, 6); w = v
    if sa > .2: x = np.arange(-int(np.ceil(3 * sa)), int(np.ceil(3 * sa)) + 1.); q = np.exp(-x ** 2 / 2 / sa ** 2); w = move(w, m, [(b, ((a, 0),)) for a, b in zip(x, q / q.sum())])
    if sp > .3: w = plane(w, m, sp)
    yield 4, w, "\n".join(say + [f"4 across {sa:.3f} plane {sp:.3f}"]) + "\n"
if __name__ == "__main__":
    L = [l.strip() for l in open(sys.argv[1]) if l.strip()]; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1; TO = os.environ.get("TO"); t0 = time.time(); END = float(os.environ.get("MINUTES", 1e9)) * 60; done = 0
    def load(a): i, d = a; n = tuple(int(x) for x in next(l for l in boxes.lines(d) if l.startswith("n ")).split()[1:4]); return i, d, None if not TO and os.path.exists(d + "/grain.txt") else np.fromfile(d + "/ct.u8", "u1").reshape(n)
    def save(o, k, a): a.tofile(f"{o}/ct.{k}.tmp"); os.replace(f"{o}/ct.{k}.tmp", f"{o}/ct.{k}.u8")
    with ThreadPoolExecutor(4) as q:
        J = list(enumerate(L)); fu = []; wr = []
        while J or fu:
            while J and len(fu) < 4: fu.append(q.submit(load, J.pop(0)))
            i, d, a = fu.pop(0).result(); done += 1
            if a is None: continue
            u = torch.from_numpy(a).to(dev); o = TO + "/" + "_".join(d.replace("\\", "/").split("/")[-3:]) if TO else d; os.makedirs(o, exist_ok=True); [w.result() for w in wr]; wr = []
            for k, w, say in copies(u, i, seed): wr.append(q.submit(save, o, k, torch.where(u == 0, 0, w.round().clamp(1, 255)).to(torch.uint8).cpu().numpy()))
            [w.result() for w in wr]; open(o + "/grain.txt", "w").write(say)
            if time.time() - t0 > END: print("TIME"); break
    print("GRAIN", done, "of", len(L), f"{time.time() - t0:.0f} s", flush=True)
