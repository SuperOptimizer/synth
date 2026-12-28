"""boxes.py: the one place where a program that measures opens a box's box.txt, and so the box. A box of a real scan (a line `real`) is asked about first, every time, however old the list it stands in:
FORBID names forbid.py, which keeps the places that are not to be looked at, learnt from or judged by (max, docs/forbidden.md); without it no real box is opened. A drawn box says of which roll it was drawn (a line `scroll`) and needs nothing.
A box.txt with neither line is refused: whoever cuts a piece out of a box writes box.txt anew, and a piece of a real scan that only gives its size went past forbid.py unseen (28 December 2026).
What for: `look` (an aim or a figure for the drawing), unless the program says boxes.USE = "paint" or the caller REAL_FOR=run (a net is judged there; nothing drawn is fitted to it).
    boxes.lines(d)   the lines of d/box.txt        boxes.head(d)   the same, first word -> the others
Refused: boxes.Refused, an error like any other, so that a pool of workers passes it on. tests/measure.sh holds every tool to this (tests/boxes_check.py)"""
import os, sys, importlib.util
USE = "look"; _t = {}
class Refused(Exception): pass
def _table():
    f = os.environ.get("FORBID")
    if not f: raise Refused("FORBID (forbid.py, the file of forbidden places) is not given: no box of a real scan is opened")
    if f not in _t:
        if not os.path.exists(f): raise Refused(f"FORBID: {f} is not there: no box of a real scan is opened")
        s = importlib.util.spec_from_file_location("forbid", f); m = importlib.util.module_from_spec(s)
        try: s.loader.exec_module(m); _t[f] = m, m.load()
        except SystemExit as e: raise Refused(str(e))
    return _t[f]
def why(text, use=None):   # why a box with this text may not be opened; None: it may
    k = {l.split()[0] for l in text.splitlines() if l.strip()}
    if "real" not in k: return None if "scroll" in k else "it does not say what it was cut from: neither `real` nor `scroll` in its box.txt"
    m, T = _table()
    try: scroll, scan, lo, hi = m.place(text)
    except Exception: return "it does not say where in its scan it lies"
    try: return T.ask(use or os.environ.get("REAL_FOR") or USE, scroll, scan, lo, hi)
    except SystemExit as e: raise Refused(str(e))
def scroll(name, use="look"):   # why nothing may be taken from the whole scroll; None: it may, or FORBID is not given (then data/real.tsv's marks alone hold)
    return _table()[1].scroll(use, name) if os.environ.get("FORBID") else None
def lines(d, use=None):
    with open(d + "/box.txt", encoding="utf8") as f: s = f.read()
    if y := why(s, use): print(f"boxes: {d} is not opened: {y}", file=sys.stderr, flush=True); raise Refused(f"{d}: {y}")
    return s.splitlines(True)
def head(d, use=None): return {l.split()[0]: l.split()[1:] for l in lines(d, use) if l.strip()}
