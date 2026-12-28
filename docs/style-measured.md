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
- PHercParis4's scan at 137 keV is the noisiest (7 grey averaged); The light "air" of PHerc0490A (86) and PHerc0343P (79) is no air: their boxes are pressed solid, and what is dark there is thin papyrus.

## Shape, for roll and crush (C8)

Everything on the voxels brought to about 9.6 um. Middle (10 - 90 % of boxes); both columns take in some boxes of ladder scrolls. The crush is tuned to the 51 boxes at 9 um of the painter's scrolls alone: bending 2.1 along z and 2.1 in the slice, 9.9 degrees, .30 without air between):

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

## As the renderer's dials

`styles/SCROLL_DATE_L<level>.txt`: 47 style files of 32 scrolls, fitted by `tools/styles.py`: one scroll drawn in three boxes, its dials moved until the figures of the drawn boxes are the real ones'. The misfit is the figures' mean distance in units of how well
each is known (air 2 grey, papyrus 4, noise 15 %, a face's rise 10 %, ..); under 1: as near as can be told. Reached: 35 files under 1, 11 from 1 to 1.5, 1 over; each file's first line says what is still off.

| dial, middle (lowest - highest) | 2.2 - 2.4 um, 11 files | 8.6 - 9.4 um, 27 files | averaged from 2.4 um, 9 files |
|---|---|---|---|
| `air` | 41 (38 - 78) | 58 (51 - 86) | 49 (44 - 65) |
| `sheet` | 171 (158 - 186) | 170 (143 - 193) | 164 (148 - 176) |
| `blur` | 1.75 (1.36 - 2.24) | 0.87 (0.72 - 1.49) | 0.58 (0.50 - 0.65) |
| `fringe` | 0.45 (0.21 - 0.68) | 0.91 (0.41 - 1.96) | 0.48 (0.32 - 0.54) |
| `fringe_wide` | 2.25 (1.65 - 2.62) | 1.46 (1.16 - 2.06) | 1.10 (0.96 - 1.23) |
| `noise` | 3.7 (1.41 - 11.8) | 1.69 (0.30 - 4.1) | 5.9 (1.23 - 7.2) |
| `noise_sheet` | 11.6 (3.4 - 16.5) | 5.5 (3.9 - 7.1) | 5.6 (5.1 - 6.7) |
| `noise_wide` | 2.52 (0.97 - 3.0) | 2.00 (0.60 - 3.0) | 2.00 (0.90 - 2.67) |
| `hollow` | 0.61 (0.53 - 0.73) | 0.55 (0.40 - 0.63) | 0.59 (0.50 - 0.69) |
| `cell_wide` | 25 (19.9 - 53) | 30 (17.5 - 50) | 29 (18.7 - 39) |
| `grain_rate` | 23 (10.2 - 99) | 72 (4.7 - 200) | 49 (18.4 - 88) |

**How far to trust a dial.** `styles.py check` draws styles at random, forgets their dials and looks for them: three styles at each voxel size, all brought to a misfit under .55. The middle error as a share of the range they were drawn from; leaving a dial where it starts would give about .25:

| | `air` | `sheet` | `blur` | `noise` | `noise_wide` | `fringe` | `cell_wide` | `noise_sheet` | `hollow` | `fringe_wide` | `grain_rate` | `fuzz` | `fibre_dense` | `rough` | `cell_high` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2.4 um | .01 | .03 | .04 | .10 | .10 | .12 | .12 | .14 | .14 | .16 | .34 | .21 | .13 | .38 | .47 |
| 9.6 um | .01 | .25 | .13 | .01 | .05 | .20 | .25 | .15 | .23 | .23 | .15 | .27 | .18 | .38 | .38 |

So the scanner's dials are found; of the papyrus only `sheet`, `cell_wide` and `hollow`, and those at 2.4 um. At 9.6 um several sets of papyrus dials look the same to every figure here: the picture is matched, not the matter. `cell_high`, `fuzz`, `rough`, `fibre_dense` stay near where they began in every file: **draw those over a wide range.**

**What no dial mends,** seen beside the real CT: greys, blur and fringes look alike, but the pith of real papyrus is pressed flat into thin leaves, while drawn cells stand open like a honeycomb; and drawn sheets run too evenly. The first is the renderer's (cells flattened where the sheet is thin) or the painter's, the second crush's.
25 of the 47 styles come from boxes without open air: their noise is a guess and their air may be darker (said in the file); better take those two from a style of the same scanner. Where only one box was measured (30 styles) (the number is in the file) a style is one place's look, not the whole scan's. Fits of scans at 8.64 and 9.36 um were drawn at 9.6 um.

## The same places in the new reconstructions (27 December 2026)

vctomo reads the same X-ray pictures anew. So: which of the figures above are the papyrus, and which were the old reconstruction? Eight boxes of 384^3 (PHerc0125, 0175B, 0191, 0211, two each) at the same places in three pictures: the old scan at q 8, the old scan raw, vctomo at q 2; shifted by whole voxels, the turns are v3's in all three. Errors by boxes; **four scrolls are few,** the other boxes come later. "Ours": 16 boxes of `tools/judgeset.sh`'s set A in the looks of these four, which were fitted to the old scans.

| | old, raw | vctomo | ours | holds? |
|---|---|---|---|---|
| layers lead off by over half a turn in 1.15 mm, % (`tools/leadoff.py`; 10 boxes of 6 scrolls, raw 7) | 38.1 +- 6.7 | 37.1 +- 5.1 | 28.9 +- 1.8 | yes: the papyrus's own |
| crossing: half a turn on, share of lines that run the fibre's own way (7 boxes) | .475 | .469 +- .013 | .34 | yes |
| crossing: at the fibre, share that run the other way (7 boxes) | .360 | .320 +- .019 | .27 | .04 of the .09 between real and ours was blur |
| at random places: do the ways change over at half a turn? (likeness of "this way more than that" with itself 8 voxels on; under 0: they do) | +.04 | +.05 | -.22 | yes: real layers do not cross so neatly |
| spacing of seams, middle, um | 109 +- 8 | 101 +- 9 | 152 (wide rolls) | yes |
| bending, 1 per mm, in the slice | 2.34 | 2.17 | 2.53 | yes, 7 % less |
| **a piece of papyrus is this wide, um** | 126 +- 11 | **86 +- 9** | 157 +- 21 | **no** |
| **share of single thin layers** | .21 +- .03 | **.36 +- .04** | .18 +- .03 | **no** |
| pieces that split, a mm | 23.0 | 25.5 (+2.5 +- .6) | 18.3 | more so |
| pieces that end in air, a mm | .33 | .59 (+.26 +- .03) | .59 | no: twice as many |
| neighbours without a seam to be seen, % (`tools/seams.py`) | 10.0 | 7.9 (-2.1 +- .4) | 15.1 | less so |
| **a face, 10 to 90 %, voxels** | 1.95 | **1.42** | 2.34 | **no** |
| **fine grain (2 to 4 voxels), grey** | 6.2 | **11.0** | 7.1 | **no** |
| grain of 8 voxels and more | | the same or 5 % less | | yes |
| voxels of 0, % | .01 | .30 | 0 | new: not "outside the scan" |

- **The old copies at q 8 did no harm:** shapes at q 8 are within 4 % of raw; faces are 5 % softer, fine grain is 8 % weaker, a piece 5 % wider.
- **Shapes hold, sharpness does not.** How layers lie, bend, lead off and cross is as it was. What the old reconstruction blurred together, vctomo parts: thinner pieces, more single layers, more loose ends, deeper seams. There the drawing is further from real than we thought. How much of the fine grain is papyrus and how much the sharper picture's noise is not told apart here.
- **The slant over more scrolls:** two boxes of each of 18 scrolls, all vctomo: 27.7 +- 3.3 % of ways lead off by over half a turn (loose places 26.6, solid ones 47 +- 9 on 9 scrolls), from 9 % (PHerc0358) to 60 % (PHerc0257); the six scrolls above lie over the middle. Ours, 28.9 +- 1.8, is right as it stands.
- **Not settled:** how bright solid ground is. Only PHerc0175B has enough of it among these four.
- **So:** aims for shapes stay; aims for parting, faces and fine grain are to be read off vctomo; the 47 styles that were fitted to the old scans were too soft for it. The 34 that the drawn sets use are fitted anew: next.

## The looks fitted anew (27 December 2026)

The 34 looks of `data/judgeset.tsv`, with voxels of 7.9 to 9.6 um: 18 scans now in vctomo's reconstruction and so named, 14 that have no newer one (7 of them finer scans averaged to 9.6 um), and two new scans, PHerc1585p and 1592p, in place of the two of PHerc1451, which is for looking only. Real: 256^3 in the middle of 3 to 9 boxes a scan, drawn by chance.

- **How.** Not three boxes of a small roll of its own any more, but six places of roll 221 as the sets have them (`styles.py fit --at`), pressed as `presslist.py` pressed them there; four with gaps, two solid. A look made on loose boxes alone had left solid ground five times too calm. How uneven papyrus is inside is asked of the two places with least air.
- **New among the dials that are looked for:** `solid`, `press_deep`, `press_slits`; `muddle` is set from the share of bare places.
- **Fitted three times.** First with slits at any depth of a sheet, at six places picked by hand; that drawing was too hard for v3 (docs/design.md, "Slits and a dark tail in solid ground"). Then, the same day, with slits at the seams, at six places of roll 221 by chance (`tools/drawnplaces.py`'s rule), and with the slits' own figures among what is asked for: share of dark, thin dark, length. The third round weighs these twice as much and lets as many slits lie inside sheets as eight in ten of those at seams (`slit_in` .8).
- **How near:** misfit 0.81 in the middle (tenths 0.57 to 0.97; the round before .97 by the same weights), 31 looks under 1, 2 from 1 to 1.5, and PHerc1592p 1.94. It and PHerc1585p (1.50) have bright air and dull papyrus (78 and 82 against 138 and 128 greys): **leave these two out of a set.** Each file's first lines say whose look it is and what is still off.
- **At places it was not fitted at** a look is a little worse: the first fit drawn at the new places, before anything was moved there but the slits, 1.00 in the middle (tenths .79 to 1.42), against .86 where it was made.
- **Slits, 68 real boxes against 204 of ours,** middle (tenths):

  | in ground with 75 % and more papyrus | real | ours |
  |---|---|---|
  | dark, % | 14.4 (8.6 to 17.6) | 13.4 (10.2 to 16.5) |
  | of it in pieces 3 voxels thick, % of the ground | 4.3 (2.8 to 6.6) | 4.0 (3.1 to 5.7) |
  | height, um | 24 (22 to 28) | 29 (24 to 29) |
  | length, um | 78 (63 to 101) | 77 (65 to 98) |

  The share of dark is now right within a tenth. Set U was drawn with the round before (11.9 %).
- **Open air is a matter of places, not of the drawing.** Share of the room in openings wider than 86 um: real boxes by chance .21 (middle .15), our rolls at places by chance .23 (.16), the judging set of 26 December with places picked by hand .15 (.08). Use `tools/drawnplaces.py`.
- **The old looks at the same places, against the new scans,** six of them: misfit 3.3 to 4.1. Papyrus 25 to 36 greys too bright, faces 1.5 to 2.4 times too wide, fine unevenness inside papyrus a third to a half of what it should be, no specks as bright as real ones, 1 to 9 % of solid ground without layers (real 24 to 27). That is what the sets drawn before today look like; some of it is the change of scans, and none of it papyrus.
- **What is still off** in the middle of the looks: edges 8 % too narrow and the dark line before a face too deep (by .03 of the step from air to papyrus); contrast at 20 to 40 um 14 to 18 % too strong; unevenness under 10 um a tenth too weak; ground without layers 22 %, 24 to 27 wanted.
- **Not fitted anew:** those of scans that are in no set, and the averaged ones for 9.6 um (`_L2`).
- **The looks at 2.4 um, fitted again (27 December 2026),** each to 4 boxes of its scan, drawn towards the middle of all where so few know little, on six places of roll 221. The misfit by the figures above, before, after two rounds with every dial free, and as landed:

  | scan | before | all free | **landed** | still off |
  |---|---|---|---|---|
  | PHerc0343P_20260304 | 1.22 | 0.64 | **0.84** | g4_50 +1.8, bright -1.6, g3_50 +1.5, a2 +1.5 |
  | PHerc1299_20260309 | 1.56 | 0.71 | **0.90** | g4_50 +2.9, in_10 +1.7, p2 -1.7 |
  | PHercMANB_20260323 | 1.79 | 1.03 | **1.12** | g4_50 +3.0, bright -2.4, g4_90 +2.1, g3_50 +1.5 |
  | PHercParis3_20260427 | 1.56 | 0.64 | **0.75** | g4_50 +1.9, p_sd +1.5 |
  | PHercParis4_20260323 | 2.09 | 0.72 | **0.78** | ac_t16 -2.2, ac_t8 -1.7 |
  | PHercParis4_20260411 | 1.56 | 0.71 | **0.86** | air +2.2, g4_50 +1.8, p2 -1.6, ac_t16 -1.6 |
  | PHercMANBp_20251216 | 2.19 | 2.12 | not landed | **leave it out of a set** |

  "All free" is nearer by these figures and still wrong: it had turned `fibres` down to .5 to .8, and the layers all looked alike. In real papyrus a smooth layer, its fibres seen along, lies next to a crumbly one, seen across; no figure of the fit knows that. So `fibres` is set to 1.5 (1.3 for Paris 4 of 20260411) and `mottle` to about .2, and all else fitted round them, which costs a tenth or two.

### Six boxes that are not papyrus (28 December 2026)

83 boxes of the newest scans were looked at, three slices each. Six have the holder's wall or a mass of sand in them: PHerc0306B r5, 0343P r1 and r3, 0525 r4, 1447 r2, 1585p r2. They now stand on `data/critic-leave.txt`; the rulers `stripes.py`, `grit.py` and `facecut.py` leave out what is on it, which they did not do before. What rests on these boxes, and has not been measured again unless it says so:

- the looks of PHerc0306B, 0343P and 1447 (nine boxes each), 1585p (six) and 0525 (five): the wall or the sand was among the boxes they were fitted to. A figure asked for is the middle over the boxes, so one box moves it little; 1585p, already noted as odd, is the likeliest to be wrong.
- the slits, the open air and the bends' waves (68 boxes and fewer): one of the six, 1585p r2. The report card below: none.
- solid ground's stripes and lumps (docs/design.md): all six among 85.
- the critics of 28 December: five of them among the real boxes they learned from, the same for both drawings. *Read again* without them: solid places .968 against .867 and, from a second start, .971 against .855; hardly another number.
- `data/painter.tsv` still names them; painters trained until now may have seen them.

### Fine detail, bright grains and a face's edge (28 December 2026)

Without the six boxes above; 107 boxes for the fine detail (13 looks), 103 for the grains (11 scrolls). Greys: air 0, papyrus 1. Ours is set Y2, drawn with the build of 28 December.

- **Contrast by size**, in solid papyrus: what is left between two blurs. Ours is too weak at both ends and right between them: 0 to 1.5 voxels .074 against .085 in real (5.7 errors), 1.5 to 3 .086 against .091 (2.9), over 24 .045 against .052 (2.7).
- **It is papyrus, not the scanner:** in open air real greys of the finest size vary by .017 only, so noise cannot make up what is missing.
- **The lean:** real fine detail is as often bright as dark (skew .02, -.01), ours leans to the dark (-.20, -.25). Strong dark points are about as many as in real, strong bright ones two to four times too few, near gaps and far from them. The way the finest detail runs is right (alike one voxel on: .23 across the layers, .67 along).
- **Bright grains** (`tools/grit.py`, 1.6 times papyrus and more), a mm^3: 517 real, 307 ours. The largest tenth is 48 um across in real, 57 in ours, and shines 2.40 against 2.58. Real ones are ragged (.54 against .46) and longer (3.8 against 3.5 times as long as wide): crushed mineral, not balls.
- **Under a free face** (`tools/facecut.py`): 10 um deep real papyrus has come up to .92, ours to .97 (6.7 errors); at 20 um both are at 1.05. From 70 to 100 um deep real is .02 to .03 darker.
- **Greys in solid ground** spread alike (middle half .370 real, .368 ours); in looser papyrus ours are too even (.372 against .407).
- **Noise in open air** is right in five looks of the eight whose real boxes hold open air; three are wrong: MANB about 6.4 greys (reckoned from its dial, no open air in its boxes) against 1.0 in real, 0343P of March 2.5 against 1.3, 1299 .8 against 1.5.
- **Bright lines** (the brightest 2.5 % of papyrus against its surroundings of 40 um; run lengths along the fibres, across them in the layer, and across the layers; medians over 13 looks): real 108, 56 and 27 um, the longest tenth 382, 164 and 53; ours 120, 67 and 32, the longest tenth 305, 155 and 54. So the longest lines are a fifth too short (3.8 errors). Real ones lie more in patches (.46 against .38: spread over mean of their share, over .24 mm).

*Tried and rejected: bright flecks* (28 December 2026). Specks of 7 um, 56 um long, their brightness very uneven, 52 boxes. They mended the strength of the finest detail in loose papyrus (gap -.011 to .000), halved the lean to the dark, and gave looser papyrus the spread of greys it lacked (.376 to .415, real .407). In solid papyrus they went too far (+.011) and to the eye they are salt all over, further from real than before. The figures above did not see it; the run lengths do: longest tenth 243 um, patchy .29. The total of the brightness was right, its shape wrong. No critic was trained on it.

*Tried, not enough: bright lines* (28 December 2026). The same brightness as short bits (70 um along the fibres) and long lines (1 to 1.8 mm), in patches. Three grids, 13 settings, four boxes of 192^3 only; the best was picked after looking, so its figures flatter it. Ours less real, before and with the lines, in brackets the error of four single boxes: longest tenth along the fibres -179 and -35 um (88), across the layers +3 and -10 (3), middle run along the fibres -6 and +42 (21), patches -.11 and +.09 (.12), strength of the finest detail -.018 and -.004, lean -.29 and -.17. The marks set beforehand do not all hold: the longest lines come right, the middle ones get too long and the thickest too thin. To the eye two of the four places are nearer to real, one is too streaky, one could not be judged. No critic was trained on it, and the renderer on main does not have it.

*How far the grain goes on* (28 December 2026). Likeness of the detail inside papyrus some way on, 1 the same, 0 none; middle of 13 looks. Fine: finer than 3 voxels; middle: from there to 40 um.

| | way | real | ours | errors apart |
|---|---|---|---|---|
| middle, along the fibres | 72 um | .497 | .412 | 6.0 |
| the same | 144 um | .268 | .188 | 5.5 |
| fine, along the fibres | 36 um | .345 | .286 | 3.3 |
| middle, across the layers | 36 um | -.047 | -.083 | 6.9 |
| fine, across the layers | 36 um | .016 | -.017 | 5.6 |

The strength of both is right. Along the fibres ours fades too soon because the lumps of `muddle` are as long as they are wide. Why it swings back too far across the layers is not known.

*Tried, not enough: no false hollows, longer lumps* (28 December 2026). A floor under what the soft shades may darken, and lumps 16 times longer: along each layer's own fibres they take the bare places away (2 % against 12 real), along the scroll's axis they leave most of them (8 %). 27 settings on five looks, then four fresh places. The small lumps were set to .65 there, against the rule written beforehand, which said .9. On the four places, ours less real, before and with it:

| | before | with it | allowed |
|---|---|---|---|
| closed hollows, times real | 1.74 | .92 | 1.35 |
| fine, along at 36 um | -.061 | +.029 | .04 |
| middle, along at 72 um | -.063 | -.018 | .06 |
| bare places, points | -2.0 | -2.7 | 5 under before |
| strength of the middle | +.002 | -.012 | .02 |
| strength of the fine | -.030 | -.055 | .04: missed |
| middle, across at 72 um | -.078 | -.111 | no mark set |

The round black dots are gone and two of the four places look nearer to real, but the wood is too even. Six dials were then tried on the five looks to give the fine detail its strength back: `fuzz` does, and takes the way along the fibres with it (.33 to .19 at 36 um); `streak`, `press_way`, `fibres`, `plies` and `press_bright` hardly change it. **So the strength of our fine detail comes from hollows real papyrus does not have; what gives real papyrus the same strength is not drawn yet.** No critic was trained on it, and the renderer on main does not have it.

*Lines in solid wood, and how gaps end* (28 December 2026). 45 um and more from any air; 13 looks, 55 real boxes and 52 of ours. A line is a peak or trough of .06 of the step from air to papyrus. The unit is the spread between real scrolls (1.48 times the middle deviation). Off by over 1.5 of it and over 3 errors:

| | real | ours | spreads | errors |
|---|---|---|---|---|
| dark lines followed along the fibres, round plies, um | 130 | 113 | 2.1 | 3.2 |
| the same, upright plies | 140 | 113 | 1.6 | 4.8 |
| strong bright lines side by side, upright plies, a mm | 5.0 | 4.4 | 2.0 | 3.7 |
| depth of the valley 18 um past a gap's tip | .30 | .26 | 1.9 | 3.4 |
| all in one way, round plies | .24 | .19 | 1.6 | 3.2 |
| width of bright lines, round plies, um | 20.4 | 22.6 | 1.6 | 8.6 |

Bright lines are followed for 173 and 183 um in real, 146 in ours (2.6 and 2.7 errors). Inside the spread: the lines' contrast and spacing (ours 10 % sparser), dark against bright, the number of thin gaps (17 and 21 a mm2 under 25 um), their length against their width (3.3 and 3.0), the unevenness of their rims (4.0 and 3.6 um). The ruler follows noise for some 120 um, so only what goes over that tells of length. Some 60 figures were read; one alone at 3 errors is weak.

*Tried, not enough: hairline partings* (28 December 2026). On top of the floor and the longer lumps, wood leans to the bright and lacks strong dark lines. Thin cracks inside a ply were drawn, along its fibres, .25 to .4 mm long, 30 to 60 um wide, open 4 to 10 um, and slits that run on past their rim. No label changes by a byte. At the best number, .6 of the places, on the nine looks the number was taken from:

| | real | floor and long lumps | with partings | allowed |
|---|---|---|---|---|
| lean in round plies, spreads off (in the layer; across) | | +4.4; +2.8 | +3.5; +2.6 | 1.5 |
| strong dark lines, upright plies, spreads off | | -4.5; -2.6 | -3.8; -2.5 | 1.5 |
| valley 36 um past a gap's tip, spreads off | | -1.9 | -.8 | 1.5 |
| dark half of the fine detail, mean square x 1000 | 12.2 | 7.5 | 8.5 | 9.2 |

A crack that thin is less than a voxel wide and hardly shows. No fresh place was drawn, no critic trained, and the renderer on main has neither. The likelier cause of the lean is the floor itself: it draws the dark half of the grain together, where real papyrus keeps dark grain that stops short of air.

*What the fine detail lacks* (nine looks, mean square x 1000): real 33.4, ours on main 28.8, with floor and long lumps 19.2. Two thirds of what the latter lacks is on the bright side, and most of that is missing on main too. The critic hardly goes by it (docs/critic.md), so it is left.

*The faces* (28 December 2026). The same boxes; the grey along lines at right angles to a face, 53 figures: levels from 20 um in the air to 40 um in the wood, steepness, unevenness, ruggedness over 18, 36 and 72 um, stray bits, by the width of the gap. One is off by the rule above: beside gaps of 60 to 200 um, 48 % of the faces have a bright rim (over 1.25 within 30 um) in real, 34 % in ours (3.2 spreads, 5.5 errors). It is no matter of the face: 30 to 60 um deeper on the same lines the share is 47 % and 36 %, so ours has .69 of real's at the face and .70 behind it. That is the bright detail our papyrus lacks everywhere. **Of their own, our faces have nothing wrong that these figures see.** The critic loses 35 to 39 % of its gap when faces are covered (docs/critic.md), but that cover also hides the fine detail of 2.5 voxels to either side, which is much of a thin sheet.

### Report card: set U against real boxes (27 December 2026)

`tools/measure.py REAL.json OURS.json --compare`: 256^3 of 9.6 um (real: 7.9 to 9.6), places by chance on both sides, two boxes a look, three of a few. Of 85 figures 80 have our middle inside the range of the real boxes; the others are `a4`, `g2_10`, `g3_10`, `bz_50`, `touch_len`.

| | real, 68 boxes, 34 scans: middle (10 to 90 %) | set U, 64 boxes |
|---|---|---|
| bending in the slice, 1/mm | 2.11 (1.72 to 2.60) | 1.79 |
| bending along the scroll, 1/mm | 2.09 (1.77 to 2.65) | 1.76 **out** |
| lean against the axis, degrees | 22 (11 to 45) | 16 |
| angle between normals .06 mm apart, degrees | 10.0 (8.2 to 12.4) | 9.1 |
| thickness of a loose piece, um | 108 (75 to 133) | 115 |
| the thinnest tenth, um | 37 (31 to 56) | 38 |
| spacing of ridges, um | 61 (60 to 69) | 67 |
| papyrus without air, um | 51 (42 to 56) | 53 |
| air without papyrus, um | 28 (22 to 35) | 29 |
| share of air | 0.43 (0.36 to 0.64) | 0.46 |
| pieces that split, a mm | 23 (16 to 32) | 24 |
| that join a neighbour, a mm | 21 (15 to 28) | 21 |
| share of the way under 60 um thick | 0.34 (0.23 to 0.47) | 0.24 |
| length of such a thin stretch, um | 54 (41 to 70) | 53 |
| thickness of a piece, um | 81 (61 to 110) | 104 |
| length of contact, um | 30 (28 to 32) | 32 **out** |
| dark in pressed ground, % | 15.1 (11.0 to 18.0) | 12.2 |
| ground without layers, % | 18 (11 to 55) | 15 |
| finest noise, share of its power | 0.039 (0.033 to 0.049) | 0.025 **out** |

- **What the aims asked for is met:** bending, lean, angle between normals, thickness, spacing, and how often a sheet splits and rejoins lie inside the real range, most of them near its middle.
- **What still differs,** all to one side: too few thin stretches (a quarter of the way, a third in real), so pieces are a quarter thicker; sheets bend a sixth less; the finest noise is too weak (the painter's part). By eye ours is too orderly: straight dark lines side by side, sheets cut off cleanly where real ones wander, wrap round each other and fray.
- **The critic's own count** (`tools/ground.py`, 31 looks): dark places inside sheets 8.1 %, real 8.7; middle grey of papyrus .93, real .92.
- These are middles of single figures. That each fits does not say that they fit together: a net still tells ours from real nearly always (docs/critic.md).

### The dials

| dial | middle (lowest - highest), 34 looks |
|---|---|
| `um` | 9.11 (7.91 - 9.61) |
| `air` | 48 (43.1 - 79.7) |
| `sheet` | 156 (143 - 174) |
| `blur` | 0.656 (0.374 - 1.18) |
| `fringe` | 1.57 (0.319 - 2.63) |
| `fringe_wide` | 2.04 (1.27 - 4.85) |
| `noise` | 4.08 (0.39 - 8.53) |
| `noise_sheet` | 2.61 (1.18 - 3.89) |
| `noise_wide` | 0.584 (0.437 - 1.87) |
| `hollow` | 0.444 (0.1 - 0.687) |
| `grain_rate` | 45.4 (16 - 194) |
| `noise_fine` | 0.894 (0.363 - 2.03) |
| `mottle` | 0.199 (0.0746 - 0.553) |
| `stand` | 0.417 (0.285 - 0.548) |
| `plies` | 0.705 (0.394 - 1.09) |
| `slit` | 0.279 (0.205 - 0.332) |
| `holes` | 1.15 (0.59 - 1.89) |
| `fibres` | 0.465 (0.317 - 0.765) |
| `plates` | 0.452 (0.172 - 0.979) |
| `solid` | 0.359 (0.116 - 0.537) |
| `press_deep` | 0.483 (0.262 - 0.882) |
| `press_slits` | 8.73 (4.44 - 12) |
| `slit_high` | 15.1 (9.33 - 24.1) |
| `muddle` | 0.124 (0.04 - 0.284) |
