# crosscheck.py CROSS.exe MAKE.exe DIR: cross against the same question answered in fractions, on small grids of random whole numbers, where exact touches abound
import os, subprocess, sys, numpy as np
sys.argv[1:3] = map(os.path.abspath, sys.argv[1:3])
from fractions import Fraction as F
from itertools import combinations
def load(p):
    b = open(p, 'rb').read(); nu, nv = np.frombuffer(b, '<i8', 2, 16)
    return np.frombuffer(b, '<f4', nu * nv * 3, 256).reshape(-1, 3), int(nu), int(nv)
def clip(A, B):
    """do triangles A and B (lists of exact points) meet in a point that is no corner of both? By cutting A's polygon with B's planes"""
    sub = lambda a, b: [x - y for x, y in zip(a, b)]
    cr = lambda a, b: [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
    dt = lambda a, b: sum(x * y for x, y in zip(a, b))
    n = cr(sub(B[1], B[0]), sub(B[2], B[0]))
    def cut(P, m, o, both):
        out = []
        for i in range(len(P)):
            p, q = P[i], P[(i + 1) % len(P)]; a, b = dt(m, sub(p, o)), dt(m, sub(q, o))
            if a == 0 or (a > 0 and not both): out.append(p)
            if a * b < 0: t = a / (a - b); out.append([x + t * (y - x) for x, y in zip(p, q)])
        return out
    P = cut(A, n, B[0], True)
    for i in range(3): P = cut(P, cr(n, sub(B[(i + 1) % 3], B[i])), B[i], False)
    P = {tuple(p) for p in P}; shared = {tuple(a) for a in A} & {tuple(b) for b in B}
    return P, shared
bad = tot = hits = 0
for seed in range(1, 61):
    rng = 3 + seed % 9; odd = seed % 2
    f = sys.argv[3] + '/rnd.scr'
    subprocess.run([sys.argv[2], 'random', f, f'seed={seed}', f'range={rng}', 'nu=5', 'nv=5', f'odd={odd}'], check=True)
    x, nu, nv = load(f); X = [[F(float(v)) for v in p] for p in x]
    T = []
    for i in range(nu - 1):
        for j in range(nv - 1):
            q = i * nv + j; T += [(q, q + nv, q + nv + 1), (q, q + nv + 1, q + 1)]
    def area0(t):
        a, b, c = (X[k] for k in t); u = [p - q for p, q in zip(b, a)]; v = [p - q for p, q in zip(c, a)]
        return u[1]*v[2] == u[2]*v[1] and u[2]*v[0] == u[0]*v[2] and u[0]*v[1] == u[1]*v[0]
    T = [t for t in T if not area0(t)]; n = 0
    for s, t in combinations(T, 2):
        P, _ = clip([X[k] for k in s], [X[k] for k in t])
        ids = set(s) & set(t); sh = {tuple(X[k]) for k in ids}
        # meeting only in the corners (or the edge) they share by construction is no crossing
        if len(ids) == 2: m = P - sh; hit = any(True for p in m if not on(p, sh)) if (on := lambda p, e: (lambda a, b: all((p[(k+1)%3]-a[(k+1)%3])*(b[(k+2)%3]-a[(k+2)%3]) == (p[(k+2)%3]-a[(k+2)%3])*(b[(k+1)%3]-a[(k+1)%3]) for k in range(3)))(*list(e))) else 0
        else: hit = bool(P - sh)
        n += hit
    for extra in ([], ['--brute']):
        o = subprocess.run([sys.argv[1], f] + extra, capture_output=True, text=True).stdout
        c = int(o.split('crossings ')[1].split()[0]); bad += c != n
        if c != n: print('seed', seed, extra, 'cross', c, 'fractions', n)
    tot += len(T) * (len(T) - 1) // 2; hits += n
print(f'crosscheck: {tot} pairs of triangles, {hits} crossing, {bad} grids disagree'); sys.exit(bad > 0)
