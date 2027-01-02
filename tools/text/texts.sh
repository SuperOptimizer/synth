#!/bin/sh
# texts.sh OUTDIR: Greek texts for src/script.c, out of the Perseus Digital Library's editions (github.com/PerseusDL/canonical-greekLit, CC BY-SA 4.0; the Greek itself is in the public domain).
# odyssey-BB.txt: Homer, Odyssey, ed. A. T. Murray, Loeb 1919, a line a verse: "B.V<tab>text". epicurus.txt: Diogenes Laertius, book 10 (the life, letters and chief sayings of Epicurus), ed. R. D. Hicks, Loeb 1925: prose, a line a section, an empty line between.
# Notes and page breaks are left out, what the editor put in brackets is kept.
set -e
case $(uname -s) in Linux) X= ;; *) X=.exe ;; esac; B=${OUTDIR:-$(dirname "$0")/../../out} U=https://raw.githubusercontent.com/PerseusDL/canonical-greekLit/master/data; mkdir -p "$1"
[ -e "$1/odyssey.xml" ] || curl -sSf -o "$1/odyssey.xml" $U/tlg0012/tlg002/tlg0012.tlg002.perseus-grc2.xml
[ -e "$1/diogenes.xml" ] || curl -sSf -o "$1/diogenes.xml" $U/tlg0004/tlg001/tlg0004.tlg001.perseus-grc2.xml
"$B/script$X" tei "$1/odyssey.xml" verse "$1"; "$B/script$X" tei "$1/diogenes.xml" prose "$1"
