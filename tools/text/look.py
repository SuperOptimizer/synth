"""look.py RAW.u8 NY NX OUT.png [SCALE] [X0 Y0 W H] [--note TEXT] [--raw]: a picture of an ink array as the readers' maps are shown: dark ink on light ground; a margin line says that it is made up unless --real NAME"""
import sys, numpy as np
from PIL import Image, ImageDraw, ImageFont
Image.MAX_IMAGE_PIXELS = None
def font(n):
    for f in ("C:/Windows/Fonts/segoeui.ttf", "DejaVuSans.ttf"):
        try: return ImageFont.truetype(f, n)
        except OSError: pass
    return ImageFont.load_default()
def shade(u): return (232 - u.astype("f4") * (212 / 255)).round().astype("u1")
def framed(a, note, pad=34):
    im = Image.new("L", (a.shape[1], a.shape[0] + pad), 255); im.paste(Image.fromarray(a), (0, 0)); ImageDraw.Draw(im).text((8, a.shape[0] + 5), note, fill=0, font=font(20)); return im
def main():
    a = [x for x in sys.argv[1:]]; note = "Made-up writing. No real scroll says this."
    if "--note" in a: i = a.index("--note"); note = a[i + 1]; del a[i:i + 2]
    ny, nx = int(a[1]), int(a[2]); s = float(a[4]) if len(a) > 4 else 1; u = np.memmap(a[0], "u1", "r", shape=(ny, nx))
    if len(a) > 8: x, y, w, h = map(int, a[5:9]); u = u[y:y + h, x:x + w]
    im = Image.fromarray(shade(np.asarray(u)))
    if s != 1: im = im.resize((round(im.width * s), round(im.height * s)), Image.BOX if s < 1 else Image.BICUBIC)
    framed(np.asarray(im), note).save(a[3])
if __name__ == "__main__": main()
