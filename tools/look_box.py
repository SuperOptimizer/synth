"""look_box.py BOX.. -o OUT.png [--k K] [--axis z|y|x] [--size 512] [--real FILE Z,Y,X]: pictures of rendered boxes, a row each: a slice of the CT and, when the box has labels, the sheet's phase, the turn, the marks, `see`.
--real: a slice of a raw u8 volume of that shape as the first row, to compare by eye."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import boxes
import argparse
import os
import numpy as np
from PIL import Image


def read(box):
    d = {l.split(None, 1)[0]: l.split(None, 1)[1].split() for l in boxes.lines(box) if l.strip()}
    n = tuple(int(v) for v in d["n"])
    h = tuple(v // 2 for v in n)
    r = {"um": float(d["um"][0]), "org": [float(v) for v in d["org"]], "size": n}
    for k, t, s in (("ct.u8", np.uint8, n), ("T.f32", np.float32, h), ("ph.f32", np.float32, h), ("uv.f32", np.float32, h + (2,)), ("w.f32", np.float32, h), ("n.i8", np.int8, h + (3,)), ("m.u8", np.uint8, h), ("see.u8", np.uint8, h)):
        if os.path.exists(f"{box}/{k}"):
            r[k.split(".")[0]] = np.memmap(f"{box}/{k}", t, "r", shape=s)
    return r


def hue(p):
    """phase to colour; dark where there is none"""
    x = np.nan_to_num(p) * 2 * np.pi
    c = np.stack([127 + 120 * np.cos(x), 127 + 120 * np.cos(x - 2.1), 127 + 120 * np.cos(x + 2.1)], -1)
    c[np.isnan(p)] = 40
    return c.astype(np.uint8)


def fit(a, s):
    im = Image.fromarray(a).convert("RGB")
    k = s / max(im.size)
    im = im.resize((max(1, round(im.size[0] * k)), max(1, round(im.size[1] * k))), Image.NEAREST if k >= 1 else Image.BOX)
    o = Image.new("RGB", (s, s))
    o.paste(im)
    return o


def main():
    p = argparse.ArgumentParser()
    p.add_argument("box", nargs="*")
    p.add_argument("-o", required=True)
    p.add_argument("--k", type=int)
    p.add_argument("--axis", default="z")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--real", nargs=2)
    a = p.parse_args()
    ax, rows = "zyx".index(a.axis), []
    if a.real:
        v = np.memmap(a.real[0], np.uint8, "r", shape=tuple(int(x) for x in a.real[1].split(",")))
        rows.append([fit(np.array(np.take(v, v.shape[ax] // 2, ax)), a.size)])
    for b in a.box:
        r = read(b)
        k = r["size"][ax] // 2 if a.k is None else a.k
        row = [fit(np.array(np.take(r["ct"], k, ax)), a.size)] if "ct" in r else []
        if "T" in r:
            T, ph, m, see, w = (np.array(np.take(r[x], k // 2, ax)) for x in ("T", "ph", "m", "see", "w"))
            c = np.zeros(m.shape + (3,), np.uint8)
            c[(m & 1) > 0] = 110
            c[..., 0][((m & 1) > 0) & (w > 0)] = 170
            for bit, col in ((6, (170, 170, 110)), (8, (255, 60, 60)), (16, (60, 200, 60)), (32, (220, 160, 0)), (64, (60, 160, 255)), (128, (120, 0, 120))):
                c[(m & bit) > 0] = col
            row += [fit(hue(ph), a.size), fit(hue(T / 8), a.size), fit(c, a.size), fit(see, a.size)]
        rows.append(row)
    o = Image.new("RGB", (max(len(r) for r in rows) * (a.size + 6), len(rows) * (a.size + 6)), (255, 255, 255))
    for y, r in enumerate(rows):
        for x, im in enumerate(r):
            o.paste(im, (x * (a.size + 6), y * (a.size + 6)))
    o.save(a.o)


if __name__ == "__main__":
    main()
