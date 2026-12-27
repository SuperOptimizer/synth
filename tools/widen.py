"""widen.py IN.safetensors OUT.safetensors --levels 0,1,2,3,4: a net of bignet's with twice the channels at these levels and the same answers.
Each channel gets a twin. What reads the two takes half of the old weight from each, plus and minus a random number of its own, so that the twins' sum is what the channel gave, and the twins are pushed apart from the first step on. The cells' norm is a mean over the channels, which twins do not change.
From and to a checkpoint: bignet mean X.safetensors NET.nwc, and back with bignet mean NET.nwc X.safetensors; the net.txt beside IN gives the shape, one is written beside OUT.
widen.py test: the rule on layers of its own."""
import json, os, re, sys
import numpy as np
def load(p):
    b = open(p, "rb").read(); n = int.from_bytes(b[:8], "little"); h = json.loads(b[8:8 + n]); return {k: np.frombuffer(b, {"F32": "<f4"}[v["dtype"]], int(np.prod(v["shape"])), 8 + n + v["data_offsets"][0]).reshape(v["shape"]) for k, v in h.items() if k != "__metadata__"}
def save(p, T):
    h, o = {}, 0
    for k, v in T.items(): h[k] = {"dtype": "F32", "shape": list(v.shape), "data_offsets": [o, o + v.nbytes]}; o += v.nbytes
    j = json.dumps(h).encode(); j += b" " * (-len(j) % 8); open(p, "wb").write(len(j).to_bytes(8, "little") + j + b"".join(np.ascontiguousarray(v, "<f4").tobytes() for v in T.values()))
def ways(k, last, ol):   # a tensor's name -> the level of its outputs and of its inputs (None: neither twin)
    m = re.match(r"(in|down|e|d|up|p|tin|tout|hn|out)(\d*)(?:\.(\d+))?\.(.+)$", k)
    if not m: return None, None
    a, l, _, rest = m.groups(); l = int(l) if l else -1; w = rest == "w" or rest.endswith(".w")
    if a == "in": return 0, None
    if a == "down": return l, l - 1 if w else None
    if a in "ed": return l, l if w else None
    if a == "up": return (l, l + 1) if rest == "w" else (l + 1, None)
    if a == "p": return None, l if w else None
    if a == "tin": return None, last if w else None
    if a == "tout": return (None, None) if rest.startswith("n.") else (last, None)
    return (ol, None) if a == "hn" else (None, ol if w else None)
def widen(T, L, last, ol, r):
    O = {}
    for k, w in T.items():
        if k.startswith("ema."): continue
        o, i = ways(k, last, ol)
        if o in L: w = np.concatenate([w, w], 0)
        if i in L: n = r.normal(size=w.shape).astype("f4") * .5 * np.sqrt((w ** 2).mean()); w = np.concatenate([w / 2 + n, w / 2 - n], 1)
        O[k] = w
    return O
def main(a, b, L):
    t = open(os.path.join(os.path.dirname(a), "net.txt")).read(); w = [int(x) for x in re.search(r"^w (.*)$", t, re.M)[1].split(",")]; ol = {2: 0, 4: 1}[int(re.search(r"^cell (\d+)", t, re.M)[1])]; T = load(a); O = widen(T, L, len(w) - 1, ol, np.random.default_rng(1)); os.makedirs(os.path.dirname(b), exist_ok=True); save(b, O)
    open(os.path.join(os.path.dirname(b), "net.txt"), "w", newline="\n").write(re.sub(r"^w .*$", "w " + ",".join(str(x * 2 if i in L else x) for i, x in enumerate(w)), t, flags=re.M)); print(f"{sum(v.size for k, v in T.items() if not k.startswith('ema.')) / 1e6:.2f} M weights -> {sum(v.size for v in O.values()) / 1e6:.2f} M")
def test():
    r = np.random.default_rng(0); x = r.normal(size=(4, 5)); T = {"in.w": r.normal(size=(8, 4)), "in.n.g": r.normal(size=8), "down1.w": r.normal(size=(16, 8)), "e1.0.a.w": r.normal(size=(16, 16)), "e1.0.an.g": r.normal(size=16), "out.w": r.normal(size=(3, 16))}; T = {k: v.astype("f4") for k, v in T.items()}
    nm = lambda y: y / np.sqrt((y ** 2).mean(0)); f = lambda T: T["out.w"] @ (T["e1.0.an.g"][:, None] * nm(T["e1.0.a.w"] @ np.tanh(T["down1.w"] @ (T["in.n.g"][:, None] * nm(T["in.w"] @ x))))); a = f(T)
    for L in ([0], [1], [0, 1]): b = f(widen(T, L, 5, 1, r)); assert np.abs(a - b).max() < 1e-4, (L, np.abs(a - b).max())
    print("ok")
if __name__ == "__main__": test() if sys.argv[1] == "test" else main(sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[sys.argv.index("--levels") + 1].split(",")])
