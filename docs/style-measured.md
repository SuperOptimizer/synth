# What real scrolls look like, measured

The figures of `tools/measure.py` over 90 boxes of 384 voxels a side from 32 scrolls (47 scans or levels of one), papyrus chosen at random places inside and at the edge of the roll (`data/painter.tsv`, and nine boxes of PHerc0139), and six of the ladder's
scrolls at 2.4 um for shape only. All of it is from the public volcomp copies (dl.ash2txt.org), which are **lossy**: fine noise is smoothed, so the scanner's own noise is somewhat more than what stands here, and a style is a style of these copies.
The tool is checked on boxes drawn by formula, whose sheets, noise and blur are known (`tests/measure.sh`): thickness, spacing, lean and grey come out within a few per cent, a face's rise .3 - .4 voxel too wide.
On two drawn, broken scrolls the label-free spacing is 138 um where the labels say 142, and 204 where they say 233 (a loose one: wide gaps are missed).

## The sheet (B1, B2)

| | 2.4 um scans, 42 boxes of 13 scrolls: middle (10 - 90 % of boxes) |
|---|---|
| thickness of a whole loose sheet, both layers | **107 um** (62 - 193) |
| thickness of a loose single layer | **71 um** (32 - 171), thickest where a bundle of fibres runs |
| where in a whole sheet the direction of the fibres turns | .36 of the thickness from its thinner side: one layer about 1.8 times the other |
| spacing of turns | **157 um** (132 - 198) |
| papyrus along the normal without air | 43 um; one run in ten over 101 um |
| papyrus in a layer whose fibres run round / along the scroll | 42 / 48 um |

- The spacing needs no net: the fibres of a sheet's two layers run crosswise, so the way to the next layer of the same direction is one turn. Against segments followed by people it is up to a fifth too wide: 174 and 207 um where PHerc0139's
  windings lie 157 - 173 um apart. Spacings over .3 mm are missed. At 9 um the direction does not show, and the figure is not given.
- By scroll, 2.4 um (spacing / whole loose sheet): PHerc0009B 157 / 107, PHerc0139 179 / 97, PHerc0500P2 174 / 98, PHerc0814 146 / 61, PHerc0841 129 / 127, PHerc0846A 165 / 104, PHerc1299 132 / 98, PHerc1451 158 / 88, PHercMANB 165 / 88, PHercMANBp 210 / 181, PHercParis3 177 / 150, PHercParis4 144 / 68.
- So sheets of .2 mm are too thick for nearly all of these; .10 - .13 mm with a spacing of .13 - .20 mm is the middle, PHercMANBp the thick end.

## Parted layers and lost seams (D1, D2)

- **Parted layers are common.** Of loose pieces between two stretches of air at 2.4 um, 27 % (7 - 77 % by box) have crosswise fibres on their two sides; the others are single layers, or the fibres of one side do not show. An upper bound for parted layers then: about 7 in 10, in every scroll measured.
- **What 9 um hides.** Four places of PHerc0139 in both its scans, laid on each other through the segments published for both, then by the pictures themselves (correlation .94 - .96; 28000 gaps):

| gap at 2.4 um | gone below the threshold at 9.36 um | no dip at all left |
|---|---|---|
| 4 - 8 um | 93 % | 63 % |
| 8 - 12 um | 62 % | 38 % |
| 12 - 16 um | 20 % | 15 % |
| 16 - 24 um | 4 % | 3 % |
| over 24 um | under 1 % | under 1 % |

  Half of all gaps are under 24 um, and 23 % of all are lost. **A seam of 12 um and more shows at 9 um, one under 8 um does not.** A label must not ask for what is under 8 um. Where no seam shows at 2.4 um either (a quarter of neighbouring ridges, `seamless`) this says nothing.

## The scanner (E2, E3)

- **9.36 um is not the average of 2.4 um.** On the same four places the coarse scan is the averaged fine one times a curve: 1.0 at the lowest frequencies, up to **1.3 - 1.4 at .125 cycles a voxel** (bright and dark lines along edges), 1.0 at .22, half at .28, nothing over .4. Up to .2 the two agree
  almost wholly (coherence .96 - 1). A blur of .5 - .7 voxel is the best single one (correlation .97). Open air is 4 - 8 grey lighter, its noise twice as strong. An averaged 2.4 um scan is a third style, not a stand-in for a 9 um scan.
- Middle (10 - 90 % of boxes):

| | 2.2 - 2.4 um | 8.6 - 9.4 um | averaged from 2.4 um |
|---|---|---|---|
| grey of open air | 41 (37 - 54) | 55 (51 - 60) | 46 (43 - 57) |
| grey of papyrus | 118 (110 - 132) | 128 (117 - 135) | 115 (112 - 128) |
| rise of a face, 10 - 90 %, voxels | 4.3 (3.6 - 5.0) | 1.9 (1.5 - 2.6) | 1.6 (1.3 - 1.8) |
| dark line before a face, share of the step | .00 (.00 - .01) | .09 (.04 - .16) | .03 (.01 - .07) |
| bright line behind it | .02 (.00 - .05) | .16 (.08 - .28) | .11 (.06 - .23) |
| noise of open air, grey | 3.2 (1.9 - 4.5) | 2.3 (1.8 - 2.6) | 1.7 (1.3 - 5.6) |
| share of its power under .125 cycles a voxel | .95 (.94 - .96) | .90 (.88 - .92) | .83 (.67 - .87) |
| rings and streaks along z beyond the noise, grey | .9 (.5 - 1.6) | .4 (.3 - 1.0) | |
| bright grit, per mille of papyrus | .6 (0 - 3.6) | 1.4 (.3 - 2.8) | 1.2 (.6 - 2.2) |
| fineness of texture along a sheet: grey 10 um apart (9 um: 20) against 80 um | .61 (.53 - .66) | .59 (.54 - .63) | .70 (.67 - .72) |

- White noise would have 25 % of its power under .125: noise in these copies is **soft**, and a renderer must not make it voxel by voxel.
- PHercParis4's scan at 137 keV is the noisiest (7 grey averaged); PHerc0490A has the lightest air (86), at a contrast of 45 grey where others have 70 - 90.

## Shape, for roll and crush (C8)

Everything on the voxels brought to about 9.6 um. Middle (10 - 90 % of boxes):

| | 2.4 um scans | 8.6 - 9.6 um |
|---|---|---|
| share of air | .52 (.38 - .60) | .41 (.30 - .62) |
| air along the normal, um: middle; one in ten over | 37; 84 | 33; 82 |
| neighbouring ridges with no air between | .24 (.14 - .34) | .32 (.24 - .43) |
| such contact goes on for, um | 33 (28 - 55) | 34 (31 - 42) |
| sheets against the z axis, degrees: middle; one in ten over | 17 (7 - 33); 29 | 20 (9 - 42); 40 |
| bending along z, 1/mm | 2.0 (1.2 - 2.7) | 2.0 (1.6 - 3.1) |
| bending in the slice, 1/mm | 1.8 (1.2 - 2.5) | 2.0 (1.6 - 3.0) |
| angle between normals .06 mm apart, degrees | 7.9 (5.7 - 11) | 9.8 (7.3 - 13) |

**Sheets bend as much along the axis as round it,** at every scroll: a scroll made slice by slice, or crushed only from the side, is wrong. Boxes drawn from rolled and broken but not crushed scrolls bend .5 - 1.0 a mm along z and
.6 - 1.4 in the slice, a third to a half of the real ones, have a normal's angle of 2.6 - 6.5 degrees, lean 2, and touch over 40 - 280 um: too smooth, too upright, too much in step. That is the crush's work to mend, and this table is its measure (`python tools/measure.py BOX..`).
