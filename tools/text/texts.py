"""texts.py OUTDIR: Greek texts for src/script.c, out of the Perseus Digital Library's editions (github.com/PerseusDL/canonical-greekLit, CC BY-SA 4.0; the Greek itself is in the public domain).
odyssey-BB.txt: Homer, Odyssey, ed. A. T. Murray, Loeb 1919, a line a verse: "B.V<tab>text". epicurus.txt: Diogenes Laertius, book 10 (the life, letters and chief sayings of Epicurus), ed. R. D. Hicks, Loeb 1925: prose, a line a section,
an empty line between chapters' paragraphs. Notes and page breaks are left out, what the editor put in brackets is kept."""
import os, re, sys, urllib.request, xml.etree.ElementTree as ET
B = "https://raw.githubusercontent.com/PerseusDL/canonical-greekLit/master/data/"; T = "{http://www.tei-c.org/ns/1.0}"
def get(n, p):
    f = os.path.join(sys.argv[1], n)
    if not os.path.exists(f): urllib.request.urlretrieve(B + p, f)
    return ET.parse(f).getroot()
def text(e):
    """all text of an element but its notes"""
    if e.tag in (T + "note", T + "bibl", T + "head"): return ""
    s = e.text or ""
    for c in e: s += text(c) + (c.tail or "")
    return s
def clean(s): return re.sub(r"\s+", " ", re.sub(r"[〈〉\[\]<>†*]", "", s)).strip()
def main():
    os.makedirs(sys.argv[1], exist_ok=True); n = 0
    r = get("odyssey.xml", "tlg0012/tlg002/tlg0012.tlg002.perseus-grc2.xml")
    for b in r.iter(T + "div"):
        if b.get("subtype") not in ("book", "Book"): continue
        L = [(l.get("n"), clean(text(l))) for l in b.iter(T + "l")]; L = [(a, t) for a, t in L if t]; n += len(L)
        with open(os.path.join(sys.argv[1], "odyssey-%02d.txt" % int(b.get("n"))), "w", encoding="utf8", newline="\n") as f: f.write("".join(f"{b.get('n')}.{a}\t{t}\n" for a, t in L))
    r = get("diogenes.xml", "tlg0004/tlg001/tlg0004.tlg001.perseus-grc2.xml"); o = []
    for b in r.iter(T + "div"):
        if b.get("subtype") != "book" or b.get("n") != "10": continue
        for s in b.iter(T + "div"):
            if s.get("subtype") == "section": o.append(f"10.{s.get('n')}\t{clean(text(s))}\n")
    open(os.path.join(sys.argv[1], "epicurus.txt"), "w", encoding="utf8", newline="\n").write("\n".join(o)); print(n, "verses,", len(o), "sections of prose")
if __name__ == "__main__": main()
