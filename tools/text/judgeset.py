"""judgeset.py MAPS SET REAL.. : made maps among real ones, for a critic (ink2d judge train|score). MAPS/HAND-KKK.png: made maps, 37.448 um a pixel; SET: a set of tools/text/prep.py with the real pieces.
Writes OUT = MAPS/critic: pieces of hand `real` (SET's, use as there) and `made` (the even KKK to learn from, the odd ones to judge). A made map gets the holes of a real piece, by lot: where nothing could be read is not what the critic is to look at.
--by hand: instead every piece keeps its hand's name, the made ones all marked judge: does a classifier of the real hands take a page made in the look of X for X?"""
import glob, os, shutil, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import prep
Image.MAX_IMAGE_PIXELS = None
def main():
    a = sys.argv; maps, S = a[1], a[2]; by = "--by" in a; out = maps + ("/hands" if by else "/critic"); shutil.rmtree(out, True); os.makedirs(out); r = np.random.default_rng(5); T = []; R = [l.split() for l in open(S + "/pieces.tsv") if l[0] != "#"]; hd = a[a.index("--hands") + 1].split(",") if "--hands" in a else None
    for v in R:
        if hd and v[1] not in hd: continue
        for e in ("u8", "ln", "win"): os.symlink(os.path.abspath(f"{S}/{v[0]}.{e}"), f"{out}/{v[0]}.{e}")
        if not by or v[4] == "learn" or True: T.append((v[0], v[1] if by else "real", v[2], v[3], v[4]))
    for f in sorted(glob.glob(maps + "/*.png")):
        nm = os.path.basename(f)[:-4]; m = np.asarray(Image.open(f)).copy(); v = R[int(r.integers(len(R)))]; k = np.memmap(f"{S}/{v[0]}.u8", "u1", "r", shape=(int(v[2]), int(v[3]))) > 0; k = np.tile(k, (m.shape[0] // k.shape[0] + 1, m.shape[1] // k.shape[1] + 1))[:m.shape[0], :m.shape[1]]; m[~k] = 0; m = np.ascontiguousarray(m[:m.shape[0] // 2 * 2, :m.shape[1] // 2 * 2])
        Sc, _, Y, X = prep.plain(m); W = prep.windows(m, Sc, Y, X, .004)
        if len(W) < 8: print(nm, "too little to see on it"); continue
        m.tofile(f"{out}/{nm}-m.u8"); np.zeros_like(m).tofile(f"{out}/{nm}-m.ln"); open(f"{out}/{nm}-m.win", "w").write("".join("%d %d %.4f\n" % w for w in W)); n = int(nm.split("-")[-1]); T.append((nm + "-m", nm.rsplit("-", 1)[0] if by else "made", *m.shape, "judge" if by or n % 2 else "learn"))
    open(out + "/pieces.tsv", "w", newline="\n").write("# name hand ny nx use\n" + "".join("\t".join(map(str, t)) + "\n" for t in T)); print(len(T), "pieces")
if __name__ == "__main__": main()
