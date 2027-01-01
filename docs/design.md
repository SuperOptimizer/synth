# Design

Three rules:

1. **Geometry comes only from the simulation.** Labels are read off it and are exact.
2. **Painting only fills in material.** It never moves a sheet.
3. **The unrolling networks never see a real scan.** The painter does, without labels.

## The scroll

| stage | what happens | what it leaves |
|---|---|---|
| 1. Sheet | one flat sheet, full length and height: two crossed layers of strips, glued joins, thickness and stiffness that vary | thickness, layers, joins and fibre directions over the flat sheet (u, v) |
| 2. Rolling | wound in 3D about a core that need not be straight or central; tight and loose stretches, ends that slip | the wound sheet, no two turns crossing |
| 3. Crushing | pressed from the sides and from the ends, slowly, sheets touching and sliding: buckles, folds, collapsed hollows, flat and leaning stretches | the crushed sheet |
| 4. Burning and breaking | shrinking, cracks, layers parting, sheets fusing, pieces lost or moved, loose outer turns, grit | the final sheet and its damage |
| 5. Scanning | fibres, cells and grains as density; then blur, edge fringes, noise, rings, 8-bit grey | CT and labels of any box asked for |

**Only the sheet is stored,** about 20 million points at .3 mm and its properties: some hundred MB a scroll. A scroll the size of PHerc0332 is about 8 trillion voxels at 2.4 um;
boxes and whole slices are rendered on the GPU when asked for, at 2.4 um or 9.6 um, from the same sheet. Finer detail (fibres, cells) is a function of (u, v, depth) and a seed, so it comes out the same in every box.

**Labels** at every voxel: turn (whole, and as a running number that is also defined in the gaps), u, v, depth in the sheet, the sheet's direction, which layer, touching, fused, damaged, missing, and how
hard the place is.

**If crushing the whole sheet by contact simulation fails,** the fallback is a smooth 3D warp of the rolled scroll (which cannot make sheets cross) with contact simulation in boxes only.

## The bad places it has to have

Each of these has broken unwraps of real scrolls:

| place | needed |
|---|---|
| turns pressed to half their usual spacing and less | pressing whose strength changes over the scroll |
| sheets leaning or lying flat | tilt up to 90 degrees |
| sheets fused with no seam to see | contact, then fusing |
| one sheet's layers looking like several sheets | layers that part and meet again inside one turn |
| wide air gaps | collapsed hollows, loose turns |
| sheets doubled back | folds from buckling, the count along a ray going up and down |
| cracks, moved pieces, loose outer turns | breaking after crushing |
| a bent, off-centre or crushed core | the same in rolling and crushing |
| crinkled sheets with air between | uneven shrinking of the two layers |

### The papyrus itself: leaves and bends (`src/fray.h`)

A real sheet is not a band. It parts into its two layers and into thin strands, which wander over the gap, lie against the next sheet and come back; its thickness changes within a millimetre, and neighbours do not run parallel. The points of a `.scr` are .3 mm apart, too coarse for any of that. Three ways were weighed:

- **Two sheets of layers with a glue that fails, in the crush.** The true mechanics, but twice the points and the time, and still .3 mm: nothing shorter than a millimetre could part. A finer grid costs the square.
- **Moving points after the crush, stored in the `.scr`.** The same limit of .3 mm, and a file many times larger to get past it.
- **A function of the seed and the place, worked out where a box is rendered.** Nothing is stored, any fineness, the same in every box and at every voxel size. Chosen.

Two parts, both unable to make a crossing:

1. **Leaves.** Every sheet is six thin leaves, three in each layer. The renderer's rays measure the gaps beside it; a smooth 3D field shares out each gap between its two sheets, seen alike from both sides. A sheet's own air is spread over the slots between, before and behind its leaves by noise with a threshold: a slot is shut or open, never less than nothing, so the order of the leaves never changes, and no leaf leaves its sheet's own air. The bond of the two layers gives way first. Slots, tears and thick places are long along the fibres, narrow across them: along u in the recto layer, along v in the verso one. A leaf with air on both sides tears into strands and ends.
   A sheet's own air grows by at most .45 mm a mm along it, slots are at most some hundredths of a millimetre wide, and what is left is shifted by smooth noise given in millimetres: else leaves climb steeper than they lie apart and fold over each other. Where two sheets are closer than they are thick, and inside sharp folds, the air is less than nothing and the leaves are pressed thinner; where even that is not enough the sheet has snapped and is missing. Every point asks with five rays, both sheets must agree, and flakes look back at the sheet.
   Finer than the leaves: loose fibres bridge narrow openings and shallow pits open the faces that touch, both by one noise of some .05 mm. They only add or take papyrus inside the sheet's own air, so they cannot cross either.
   Leaves are worked out at the corners of the small triangles the renderer draws, and run straight between them; so they are surfaces, `render --leaves` writes them out, and `cross` judges them (`tests/leaves_check.py`): **no crossing at 20 places**, two in each of ten crushed scrolls, 160 voxels of 9.6 um wide.
2. **Bends.** Space itself is put through six smooth shears, cells of .55 and .23 mm. Each moves points along one direction by a function whose slope along it stays under 1, so the map is one to one. Neighbours bend alike but not the same, and come nearer to each other and part. Every sample is taken back through the map first; all else is worked out in the scroll as crushed.
   *Longer and weaker since 26 December 2026.* Until then the cells were .55 and .23 mm at full strength, set to bring `tools/measure.py`'s bending up to the real 2.0 per mm. That figure compares two normals .12 mm apart and so counts their noise in crumbly papyrus as bending. Followed along the sheets instead (`tools/waves.py`, ways of 1.8 mm), 91 real boxes of 31 scans bend .92 per mm in the middle, and the power of their direction (degrees squared) falls off evenly towards short waves; ours had a hump at .5 to .9 mm, whole packs of sheets swinging together:

   | wavelength, mm | .28 | .35 | .45 | .56 | .89 | 1.78 | bending, 1/mm | neighbours .15 mm apart bend alike |
   |---|---|---|---|---|---|---|---|---|
   | real, 91 boxes | 5 | 6 | 10 | 16 | 30 | 39 | .92 | .35 |
   | before: `bend 1`, `bend_mm .55`, 6 boxes | 12 | 18 | 31 | 50 | 84 | 56 | 1.47 | .64 |
   | no bends, the crush alone, 6 boxes | 3 | 3 | 5 | 9 | 14 | 14 | .57 | .43 |
   | `bend .65`, `bend_mm 1.4`, 6 boxes | 4 | 3 | 6 | 12 | 31 | 35 | .72 | .61 |

   Still wrong: too smooth under .6 mm, and neighbours bend too much alike. `bend 1` with `bend_mm .55` gives the old drawing. Boxes of the sets `frayed` and `pressed` have the old waves.
   *Weaker again the same day.* On whole sections (`tools/sections.py`) our sheets turned every 1 to 2 mm, real ones run on for 3. Half of that was the bends' doing: neighbours bend alike, .61 against .35, so a pack swings as one. The crushed roll 214 drawn with other strengths:

   | the way along a sheet until it has turned by 15 degrees, mm | middle | longest tenth | bend in the outer half, 1/mm | tighter than 2 mm |
   |---|---|---|---|---|
   | real, 28 scans: middle (a sixth below, above) | 3.0 (2.1, 4.1) | 7.9 (6.1, 11.8) | .17 (.15, .20) | .12 (.09, .14) |
   | drawn plain, without leaves and press | 5.1 | 9.0 | .09 - .12 | .07 |
   | `bend .65` | 1.8 | 3.8 | .23 - .24 | .17 |
   | `bend .15` (kept) | 2.6 | 5.8 | .14 - .16 | .07 |
   | `bend 0` | 2.7 | 6.0 | .14 - .15 | .07 |

   So the fine bends of single sheets (the table above, under 1 mm) are too weak now. They can come back when neighbours bend each their own way.
   *Back at under half strength since 27 December 2026:* `bend .42`, `bend_mm .55`, and since the evening of that day `bend_long 1.6` (below). Against the new scans, 63 to 68 boxes, the drawing was too smooth at every length, by half and more; not only the finest crinkle was missing. The same 20 places drawn with both, ways of 1.86 mm (power in degrees squared; real, `bend .15` with 1.4 mm, and this):

   | wavelength, mm | .28 | .35 | .45 | .56 | .89 | 1.78 | neighbours .15 mm apart bend alike |
   |---|---|---|---|---|---|---|---|
   | round the scroll: real | 4.9 | 5.7 | 9.1 | 16 | 29 | 35 | .34 |
   | `bend .15`, 1.4 mm | 3.6 | 3.0 | 4.4 | 6.7 | 12 | 13 | .46 |
   | **`bend .42`, .55 mm** | 4.6 | 4.5 | 7.0 | 11 | 29 | 30 | **.61** |
   | along it: real | 4.9 | 6.4 | 9.9 | 16 | 41 | 47 | .37 |
   | `bend .15`, 1.4 mm | 4.2 | 3.3 | 5.0 | 7.4 | 16 | 23 | .43 |
   | **`bend .42`, .55 mm** | 5.6 | 5.5 | 8.6 | 17 | 39 | 42 | **.56** |

   *Read again on allowed boxes, 27 December 2026, evening: calmer along the scroll.* 42 of those 68 boxes lie in scrolls that nets are judged on, from which no look and no aim is to be taken (tools/boxes.py now asks). On the other 26, of 11 scrolls, `bend .42` holds round the scroll and is too much along it. Cells longer along the scroll (`bend_long`) mend that; five drawings of 20 places, looks of free scrolls only:

   | wavelength, mm | .28 | .35 | .45 | .56 | .89 | 1.78 | off by, in errors |
   |---|---|---|---|---|---|---|---|
   | round the scroll: real | 4.7 +- .4 | 5.9 +- 1.3 | 7.2 +- 1.6 | 15.5 +- 2.8 | 26.5 +- 4.5 | 25.8 +- 2.7 | |
   | `bend .15`, 1.4 mm | 3.8 | 3.2 | 4.6 | 6.2 | 10 | 9.2 | 2.95 |
   | `bend .42`, .55 mm | 4.6 | 4.4 | 7.3 | 11 | 19 | 20 | .80 |
   | **the same, `bend_long 1.6`** | 4.9 | 4.9 | 8.8 | 12 | 19 | 15 | .87 |
   | along it: real | 3.2 +- .6 | 3.6 +- 1.8 | 5.8 +- .8 | 12.0 +- 1.0 | 22 +- 5 | 29 +- 5 | |
   | `bend .15`, 1.4 mm | 6.5 | 4.7 | 6.9 | 11 | 20 | 21 | .85 |
   | `bend .42`, .55 mm | 7.1 | 6.6 | 9.1 | 18 | 32 | 35 | 1.84 |
   | **the same, `bend_long 1.6`** | 6.5 | 5.0 | 8.1 | 14 | 24 | 24 | 1.07 |

   Over both ways .97 errors off, for 1.32 without and 1.90 for the old bends; `bend .30` 1.59, `bend_long 1.3` 1.22. The rule (the least of these) was set before anything was drawn; 1.6 was the longest tried. Neighbours .15 mm apart bend alike by .50 and .39, before .55 and .56, real .28 and .32. Still too much: the finest waves along the scroll, twice the real power, and they were there without any bends.

   What it costs (measured before `bend_long`): the way a sheet runs until it has turned by 15 degrees, middle, on whole sections: roll 214 2.23 mm for 2.30, roll 221 1.69 for 1.77 (real 3.0; a sixth of the scans below 2.2). What it does not mend: neighbours bend more alike than before, and still as one pack.
   *Tried and left out: every sheet waves on its own.* Each sheet of the crushed roll was moved along its normal by noise of .7 to 2.2 mm, as far as the way to its neighbours allows, before drawing. In pressed ground there is no way to go. A turn's height then changes along the sheet (middle way of all ground, as a share of itself; real .092) by .067 with it for .068 without, over these bends, and .056 for .045 over the old ones, +- .006; neighbours bend alike by .56 for .61. Not worth a step of its own. For more, sheets would have to be pressed unevenly in the crush.
   **`cross` does not judge the bends**: the leaves above are those before them. That a sample falls in one leaf only rests on the map being one to one, which `tests/fray_check.cu` tests on random places (back within .0001 mm, least volume .18, never turned over). As a check on top, `render --leaves-bent` writes the corners after the bends: in three boxes of 128 voxels, 1,234 quads reach into them and none cross there. More than .6 mm outside a box some do: neighbours have not all been gathered there, and nothing is drawn.

Labels: a leaf keeps T, u, v and w of its sheet, w counted through papyrus alone. T runs on without a step inside a sheet and through its own air, and in the gap goes on to the next sheet's; where a strand lies against the next sheet T has a true step. There `see` stays what the contrast is, and the mask says so: `PARTED` on papyrus is a leaf come away from its sheet, with a touch bit one that lies against the neighbour. In crumbled places, where sheets are pressed together beyond telling, `see` goes to 0.

Aims, written down on 25 December 2026 before the dials were turned. The middle of at least 24 of our boxes inside the 10 - 90 % range of the real boxes (33 at 9.6 um, 27 at 2.4 um; PHerc1451, the ladder's scrolls and the reserved thirds left out). Before: 24 boxes of seed 7.

| | real 9.6 um, 10 - 50 - 90 % | before | real 2.4 um | before |
|---|---|---|---|---|
| air, share | .30 - .37 - .53 | .46 | .35 - .47 - .71 | .46 |
| bending in the slice, 1/mm | 1.7 - 2.1 - 3.1 | .96 | 1.0 - 1.8 - 2.4 | 1.0 |
| bending along the height, 1/mm | 1.8 - 2.2 - 3.3 | 1.5 | 1.1 - 1.7 - 2.6 | 1.6 |
| angle between normals .06 mm apart (`crink`), degrees | 8.3 - 10 - 14 | 4.3 | 4.6 - 8.0 - 11 | 4.5 |
| pieces' thickness, middle, um | 65 - 72 - 78 | 91 | 58 - 67 - 81 | 89 |
| share of pieces two layers thick (`s_two`) | | | .07 - .38 - .79 | .81 |
| a piece parts, times a mm along it, in the slice | 14 - 21 - 29 | 2.6 | 5 - 17 - 26 | 4.9 |
| a piece ends, times a mm | .23 - .38 - .72 | .05 | .27 - .91 - 2.8 | .09 |
| share of the way under 60 um thick | .13 - .24 - .41 | .31 | .43 - .55 - .86 | .49 |
| mean run under 60 um, um | 44 - 60 - 83 | 105 | 48 - 74 - 149 | 123 |

What came of it (`render --fray 1`, defaults), the middle of 60 boxes from ten crushed scrolls at 9.6 um and of only 6 boxes from two at 2.4 um. **Bold**: outside the real range.

| | 9.6 um | 2.4 um |
|---|---|---|
| air, share | .44 | .41 |
| bending in the slice, 1/mm | 2.3 | 2.1 |
| bending along the height, 1/mm | 2.4 | 2.4 |
| `crink`, degrees | 9.6 | 9.0 |
| pieces' thickness, middle, um | 72 | 65 |
| share of pieces two layers thick | | .31 |
| a piece parts, times a mm along it, in the slice | **8.8** | 14 |
| a piece ends, times a mm | .34 | .42 |
| share of the way under 60 um thick | .41 | .55 |
| mean run under 60 um, um | **99** | 76 |
| how far contact goes on along the sheet (`touch_len`), um; real 30 - 33 - 37 and 27 - 32 - 46 | 37, at the edge | 34 |
| papyrus runs over 1.8 spacings (`fused`); real .08 - .12 - .16 and .00 - .05 - .19 | **.045** | .056 |
| neighbours alike (`coh`); real .56 - .78 - .91 and .74 - .91 - .98 | **.94** | .94 |

Part of the touch length and the partings is owed to pits, small dark openings in rows that real boxes do not have: a number in range is not yet a true shape. The linear classifier, real against ours, has not been run again.

Later the same day, for 2.4 um: openings became slits along the fibres that run out to a point, crumbs stay in patches only, a strand may lift off into the sheet's own air (`lift`), and each layer has a grain along its fibres (`streak`). On 28 of the 60 boxes at 9.6 um nothing moved by much: contact runs 40 um along the sheets (36 before), sheets part 8.2 times a mm (8.8). At 2.4 um, against the organisers' raw scans of six scrolls (384^3 boxes, the middle 192^3): grain 2, 4 and 8 voxels along the fibres is alike by .83 .62 .46 (real .82 .60 .45; without `streak` .70 .41 .32), edges rise from a quarter to three quarters in 4.6 um (real 4.5). The public copies at q 8 have a third to a half less of the finest grain (amplitude, above 100 cycles a mm) than the raw scans.

`see` against the picture (`tools/seecheck.py`, 6 boxes, places between close sheets): above .75 a dip shows at 98 % of them; below .05, a fifth of all, one shows at 87 %, against 59 % in the middle of sheets by texture alone: there `see` is more careful than it need be. The turn and the greys (`tools/leak.py`, 60 boxes): r .12, limit .3, chance alone under .08 in 99 of 100. Where it comes from: the inner third of the scroll (r .22 over whole scrolls, .29 within a box), and there from the shape. With the sheets' curvature, thickness, spacing and share of air taken out by a flexible regression fitted on the other scrolls, .03 and .02 are left (chance: .11 and .08): near the core sheets are more strongly curved, in real scrolls too. Over all turns r .11 (chance .10) and .105 within a box (chance .06) stay after the same regression; that rest is small and **not explained**. So nets are to be trained on differences of turns, not on their number. Measured at 9.6 um only. A 256^3 box at 9.6 um takes about 6 s on the laptop with the card shared, against some 1.5 s for whole sheets.

**Fibres** (25 December 2026, `--fray 1`; `bundle 0` with `streak 1.7` gives the drawing of before). A real sheet at 2.4 um is two different things: *ribbons*, straight straps of fibres some 100 to 250 um wide by eye, full of fine lines, seen right across 2.4 mm; and *pith* between them, soft, without lines from the face, lower, with holes. In a cut the layer whose fibres run along it is a bundle of long fine lines, the other one is lumpy. Ours was fine wavy lines everywhere. Now each layer is drawn so: ribbons are rounded, rooted in the ground and standing a little out of it, unevenly spaced, up to 3 cm long, some cut off square; the pith is in thin plies, long along the fibres and narrow across them. A ribbon is stiff: the renderer's bends push the sheet sideways by up to .2 mm, and the ribbons are drawn where they were before that push. Only the material changes; of the labels only the mark for holes is new (`LM_HOLE`).

A first drawing looked right from the face and was wrong in the cut: ribbons lay loose in the air like bricks. So every change is judged by both: `tools/flat.py` lays sheets flat (`straps`) and measures the cut (`body`), by the greys alone, real and ours alike. Middle (lowest - highest):

| 2.4 um, raw scans | real, dials set on these: Paris 4, MANB, 0500P2 | real, not used: MANBp | 0343P | ours before, 3 places | ours now |
|---|---|---|---|---|---|
| face: share with lines | .42 (.25 - .53) | .56 (.43 - .64) | .36 (.25 - .44) | .47 (.36 - .61) | .40 (.31 - .54) |
| face: share without a direction | .15 (.10 - .23) | .11 (.07 - .14) | .17 (.13 - .24) | .09 (.05 - .12) | .17 (.09 - .23) |
| face: lines turn from the usual direction, degrees | 7.9 (5.3 - 14) | 8.4 (6.2 - 11) | 10 (8.4 - 12) | 13 (8.6 - 16) | 11 (5.2 - 15) |
| face: steepest slopes | 33 (24 - 37) | 49 (46 - 53) | 31 (27 - 34) | 31 (26 - 34) | 36 (29 - 42) |
| cut: share of the sheets' body without material | .22 .25 .26 | .37 | .17 | .27 - .29 | .29 - .33 |
| cut: bodies' thickness, middle, um | 66 - 77 | 86 | 80 | 106 - 134 | 91 - 110 |
| cut: papyrus over air, greys | 64 - 79 | 81 | 64 | 89 - 98 | 80 - 85 |

One box a real scroll, so its spread within a scroll is not known. Still different: wide air beside clusters of sheets, and sheets pressed together without a line between them (0343P: .75 of the box is papyrus, ours .53 - .60); loose bits curled up in the gaps; ribbons fewer and softer than in Paris 4 and 0500P2. The turn and the greys (`tools/leak.py`, 60 boxes at 9.6 um): r .03 - .09 (limit .3), on the drawing just before the last small change of density and edges; not measured at 2.4 um.

**Pressed places** (`press`, `press_line`; 0 by default, given box by box by `tools/presslist.py`). A net trained on the frayed boxes counts each layer of a sheet as a sheet of its own where real sheets are pressed on each other. In pressed real boxes the line between two sheets is about as dark as the one between a sheet's own two layers, .15 to .45 of the way from papyrus to air for each; ours had .22 and .72. So there is one more smooth field in space, masses of some millimetres. In it

- each sheet swells into its own share of the gap, whatever the two sheets' rays left over is halved between them, and crumbs fill the last 15 um, by the nearer sheet; wide gaps stay open;
- the same thin broken line is left at the bond of the layers and between two sheets; slits, relief and holes at the faces fade. What still tells the two apart is what tells them apart in real papyrus: the order of the fibres' directions, the thickness, and where the sheets come out of the mass;
- labels: a swollen sheet's `ph` runs to the border itself, so the turn goes on evenly through a mass; `see` does not fall because the line is gone, only deep inside a mass.

The scroll file has to give way too: crushed sheets end up 93 to 102 um from sheet to sheet where they are pressed, real pressed ones 132 to 165. `tools/spread.py` moves every point outwards along its radius, up to 1.7 times where the sheets are dense and not at all where they are loose. Along a radius the order of all points stays; `cross` found 0 crossings on ten widened scrolls. (New scrolls do not need it: "Pressed as loosened papyrus" below.) Loose sheets keep their thickness, and u is stretched with the sheet (half of it under 1.3 times in the densest scrolls, 1.9 at most).

**A height of a turn for each roll** (`tools/spread.py --turn UM,SD`; not in any recipe yet). Real scrolls outside the ladder have turns of 118 to 154 um (19 scrolls, 40 boxes; twice the way across the sheets from a traced fibre to the crossing family's nearest; 7 um from scroll to scroll beside 8 within one). In solid places the middle is 127 +- 2, in loose ones 133 +- 2. Our 26 rolls of 201 to 226 have 90 to 178, middle 138, by the scroll's own points, and about 147 in solid places by the labels of eight of them; the two rolls that nets are tested on, 203 and 216, are wide ones, 157 and 160. The old rolls 21 to 28, as widened for training, have 104 to 132 by their points.
`--turn` makes the whole scroll as many times as large as brings the middle to UM, and then lets the height wander by exp(SD x a smooth noise) over about 6 mm every way, by moving points along the scroll's radius as above; sheets and the air in them get as much thicker as the room they are given. Fibres, lines and noise are drawn in um and keep their size. A roll takes about 10 s; `cross` finds 0 crossings.
*What a net makes of it* (roll 203 and 216 made .8 times as large, solid turns 120 for 158 um, bends 1.25 times sharper; lines, greys and shades as before but for +.007 +- .002 of fine grain and -.005 +- .003 of crossing lines): ours lose one sheet in 1.15 mm in 15.0 % of the solid ways, 9.0 before (+6.0 +- 1.4), WSM v3 in 3.1, 2.3 before (docs/runs-december.md).
*What it is for, and what not.* Rolls of many heights take away a crutch: on our drawings our nets count turns partly by the height they learned from (one per 113 to 118 um where the labels have 158; the same picture stretched across the sheets moves their count by half of the stretch), WSM v3 does not. They are not expected to mend solid ground: on real papyrus v3 leans on a height of its own as much as ours do and still loses few sheets (docs/runs-december.md, "do our nets count, or look?").

Measured at 9.6 um (voxels 10/50/90 %; "line": how far from papyrus to air the grey falls between two layers of papyrus that touch, in the middle of the places):

| | ours | real pressed boxes |
|---|---|---|
| line inside a sheet, three pressed boxes, `press_line` 5 / 12 / 22 | .32 / .35 / .41 | .15 to .45 |
| line to the next sheet, the same boxes | .31 | .19 to .42 |
| sheet to sheet where pressed, the same boxes | 9.0/13.5/22.5 | 14 to 17 in the middle |
| crossings, ten widened scrolls | 0 | |

What misses: 17 to 19 of 100 pressed places are still under 10 voxels from sheet to sheet, so the sheets there are too close. Loose places are a little wide at the far end (33.7 to 35.8 voxels at 90 % against 31.0 on the frayed boxes). Real pressed scrolls have large open pockets right beside the masses, with loose leaves curled in them; ours hardly have any. All of this was measured at 9.6 um only; the pressed places were not yet judged at 2.4 um.

### Pressed as loosened papyrus

Real sheets that touch lie 132 to 165 um from middle to middle, though whole ones are about 107 um thick: their loosened faces keep them apart. The crush knew only the bare thickness, and gave under pressure to .38 of it. Now a scroll is rolled and crushed as sheets `--pad` times as thick (1.6; with it they give to .9 at most), and the `.scr` is written with the papyrus' own thickness: what the pad leaves over is the room the renderer lets the leaves part and swell in. Swelling a finished scroll instead cannot work: papyrus does not stretch, so a pile that grows thicker has to buckle; the thickness has to be there from the rolling on.

The last load opens **pockets**: spots of the sheet, some millimetres long, longer along the fibres of the verso, ask for .25 to .8 mm of room in small steps and push the turns on both sides away; 3 to 12 % of the sheet, drawn by the seed. When it is over they are simply air: wide openings right beside packed sheets, as in PHercMANB, which no pressing from outside gives.

Rolls of radius 14 mm, 40 mm high, 50 to 63 turns, 1.3 to 1.5 million points, um from middle to middle at 10/50/90 % of the places (`tools/pitch.py`):

| seed, how thick the rolled sheets | all turns apart | where they touch | papyrus | crossings |
|---|---|---|---|---|
| 101, bare (.145 with --pad 1.35, --floor .8) | 99/134/228 | 90/115/144 | 63/82/108 | 0 |
| 101, .170 | 130/165/257 | 121/150/214 | 71/90/120 | 0 |
| 103, .170 | 137/174/270 | 128/162/230 | 75/97/130 | 0 |
| 111, .153 | 121/152/241 | 110/137/200 | 67/82/117 | 0 |
| 112, .158 | 127/159/231 | 117/145/211 | 74/88/122 | 0 |
| 113 | 156/193/289 | 143/164/240 | 90/101/144 | 0 |
| 120, radius 16 mm, 80 mm high, 3.0 million points | 146/179/249 | 128/161/218 | 84/98/133 | 0 |
| real, five scans, the middle | 157 | 132 to 165 | about 107 for whole sheets | |

The first row is a first try, with less pad. 101 and 103 had their thickness and pitch given by hand and the pocket too (.55 mm, 8 %); 111 to 113 are `--pad 1.6` and nothing else. The pockets pull at the sheet: in 111 and 112 single edges were 5.6 and 7.5 % longer than they came, over the 5 % allowed. Since then the pockets let go when they are open and the sheet goes back a little: 2.8 % in 112, drawn again, which is the row above; the other rows are from before. Such a roll takes some 5 to 13 minutes of an RTX 5060 Ti, the longer times with other work on the card; the large one took 14 minutes, also with other work beside it, and its longest edge is 2.9 % longer than it came. Not tried yet: more than 3 million points.

**Uneven** (26 December 2026). Pressed so, one distance to the next turn was too much like the one before it: .76/1.01/1.39 at 10/50/90 % of places, where real scrolls have .55/.94/1.54 (by WSM v3's turns, whose own mistakes look uneven too). Now the thickness the sheets are pressed with changes from place to place (`crush --uneven`, the spread of its logarithm, .5): a part goes with the sheet, in stretches of some millimetres, the greater part with the place in the roll before it was pressed, in lumps of 1.5 to 3.5 mm, so that a pack of a few turns lies close and the next few loose. It comes over the first 20 steps and is divided out when the papyrus is written.

| seed 112, radius 12 mm, 16 mm high | one distance over the one before, 10/50/90 % | halves of a 1.8 mm window, larger over smaller, 50/90 % |
|---|---|---|
| even | .76/1.01/1.39 | 1.16/1.46 |
| .35, half and half | .70/1.02/1.51 | 1.25/1.70 |
| .5, mostly with the sheet | .68/1.01/1.54 | 1.25/1.70 |
| .5, mostly with the place (kept) | .71/1.02/1.49 | 1.31/1.91 |
| real, five scans | .55/.94/1.54 | 1.21/1.74 |

`tools/pitch.py` follows single lines and reads wider than `tools/evenness.py`, which takes the middle over a window: the kept row is .70/1.05/1.65 and 1.26/1.64 there. Two mends came with it. The papyrus is now thinned only where it does not fit at its own thickness; before, the thick contact layers were fitted and the papyrus shrank with them, by a fifth in places. And a stretched edge grows a hundred times as stiff past 3.5 %, ten times past 2 % as before: seed 115 had an edge 7.2 % longer than it came, now 3.8 %, with the same spacing; 116 to 119 end at 3.6 to 3.8 % too.

**Pressed on between plates** (26 December 2026). Rolls crushed so were ovals, loose all over: .55 of the section papyrus where real scrolls have .69, and what is open lay spread evenly; real scrolls have straight packs of sheets with their open ground at the core and in the corners. So a crushed roll is pressed once more (`crush --again`), by flat plates, with other words. What each of them mends, seen on whole sections:

- *Less push.* The plates first took a tenth to a fifth of the section away. The sheet keeps its length, so what was too long rippled, every one to two millimetres. Now `tools/rolls.py` measures the crushed roll: the sheets as thick as they shall lie fill at most .87 of the section, and the plates push to .95, taking a tenth of it at most (211, by .17: the longest tenth of straight runs from 7.2 to 4.5 mm).
- *Sheets not under some 150 um* (`--least`, by roll): touching sheets had been squeezed to 100 to 120 um from middle to middle, real ones lie 130 to 165. They grow into the gaps beside them, slowly, and the papyrus is written thicker by as much; now 118 to 140 in the middle.
- *The waves go out first* (`--iron`, `--rigid`, `--yield`). The first press leaves waves of 1 to 2 mm in every sheet, set there by the crinkles its loads add. Over 100 steps the sheet's rest shape goes over to its own mean over 3 to 4 mm to either side, the sheet is six times as stiff where it lies straight, and as soft as before where it has bent beyond .6 per mm: so it runs straight, and what is too long goes into few sharp creases that whole packs share. Over 40 steps, with 6 mm, edges came out 11 % longer.
- *Pressed flatter, not rounder.* Plates that push the narrow way, as measured on the crushed roll, leave the flanks straight. Another way, or three of them at a time, they push the flanks together and those ripple (218, 56 degrees off: the longest tenth of straight runs from 7.8 to 3.3 mm; 213, 212, 206); so six in ten are pressed flatter, three in ten shrink evenly, and few get three plates.

**Packs of sheets, and how large a section is** (`tools/packs.py`; 26 December 2026). In a real cross-section packs of straight sheets lie at different angles and meet along creases. A pack here is joined ground whose sheets lie within 15 degrees of one angle, the largest taken first, down to 1 mm2; directions as `tools/sections.py` reads them, layers at 38 um. Real: 24 raw scans, three heights each (`data/packs-real.tsv`); ours: nine pressed rolls (201, 204, 207, 210, 213, 217, 220, 223, 226), two heights each. Middle, in brackets what a sixth lie below and above:

| | real | ours |
|---|---|---|
| **area of the whole section, mm2** | **1250** (867, 1960) | **443** (400, 521) |
| packs in a whole section | about 100 | about 33 |
| packs a cm2 | 8.3 (5.7, 9.4) | 7.4 (6.2, 8.9) |
| mean pack, each place counted, mm2 | 74 (56, 127) | 45 (32, 77) |
| turn over 1 mm across a border between two, degrees | 24 (21, 30) | 19 (18, 25) |
| borders over 40 degrees | .29 (.24, .36) | .21 (.14, .28) |
| **such sharp creases, mm a cm2** | **17** (13, 25) | **12.5** (6.5, 18) |
| squares of 7.2 mm, as the ladder's boxes: packs a cm2 | 12.1 (9.7, 13.5) | 12.5 (9.0, 13.9) |
| mean pack, mm2 | 16.7 (14.0, 22.6) | 17.0 (11.9, 22.1) |
| borders over 40 degrees | .34 (.25, .38) | .28 (.18, .40) |
| sharp creases, mm a cm2 | 12.6 (10, 19) | 11.9 (5.6, 18) |
| squares of 2.5 mm, as a net's box: packs a cm2 | 29.3 (27.8, 31.9) | 30.9 (29.6, 32.2) |
| sharp creases, mm a cm2 | 1.4 (.9, 1.9) | .65 (.4, 1.1) |

A real section is nearly three times as large as one of ours. **So never set a real section beside one of ours and count packs by eye: the real one holds three times as many because it is three times as large.** For the same area their number and size are alike, in whole sections as in the boxes the nets see. What is somewhat too rare in ours is the sharp crease, most of all by the size of a net's box, and rolls differ: 201 and 213, whose sheets run straightest, have 5 to 6 mm a cm2, 204 has 24. The measure also counts small patches of 1 to 3 mm2, and in solid ground the direction is noisy.

**Leaning.** In 94 real boxes 22 % of the papyrus leans over 45 degrees by its grey values' gradients, in 93 of ours 10 %. Four of five rolls now get a leaning load of 25 to 85 degrees, some a second one another way; before it was every second one, 15 to 75.

`tools/rolls.sh DIR SEED..` makes the rolls of a training set, each with other sizes, pads and loads, and writes a line for each (`DIR/rolls.tsv`); one that crosses itself or has an edge over 5 % longer is thrown out.

### What papyrus is like inside

The critic (`tools/critic.py`) saw it first: where a box holds nothing but papyrus, a real one is never quiet. At 9.6 um 6 to 11 % of it is darker than half way to air (10/90 % of 38 scans, the middle 8.5), in small spots some 75 um long and 20 wide, 340 of them in a mm^3, and hardly a cube of .43 mm is without one. Ours had 4 % in spots of 140 um, long quiet stretches between, unbroken bright lines, and sheets that lay beside each other like the teeth of a comb. Four things were added on 26 December 2026, none of which moves a label:

- **`holes`:** where fibres have come apart: flat slits, some 15 um high, .05 to .3 mm wide and long, at any depth and most of all at the face, so that a closed seam between two sheets is a broken line. The place keeps its turn, `m` says 1 and 128. (In pressed ground: below, "Solid ground is one grey".)
- **`fibres`:** light and dark lines along the fibres through the whole of a layer. A sheet cut along its face used to be smooth ground with single short cuts in it; real ones are lines, one layer across the other. `plates` does the like for thin plates within a layer, for 2.4 um.
- **`touch`:** single neighbours touch by themselves, by a noise at the middle of the gap between them, which both sides read alike; so nothing crosses, and the gaps of a pack are no longer all the same.
- **`solid`,** the dense plies of pressed papyrus, now ends after some tenths of a millimetre instead of one or two whole ones.

| places of 95 % papyrus and more, 9.6 um | spread under 10 um, 10 to 19, 19 to 38, over 38 | darker than half way, % | darkest hundredth |
|---|---|---|---|
| real, 38 scans | .150/.140/.118/.136 | 8.1 | .09 |
| ours before, pressed | .086/.084/.082/.118 | 4.4 | .24 |

The slits' first shape, as long as now but round across the fibres, gave the right share (9 % at 2) and the wrong picture: rows of round dots in every sheet that is cut across its fibres. Look at a slice beside the real one before believing a share.

`touch` is drawn box by box (`tools/presslist.py`); the others belong to a scan and are fitted with its style: `tools/styles.py` now also asks for the dark and the bright share within papyrus and for the unevenness by size.

**Solid places** (`press_break`; given to every box by `tools/presslist.py`). Our nets held a sheet through drawn solid papyrus nearly as well as WSM v3, and lost it in real solid papyrus. The critic told such places apart at .97, all others at .86. Three things were wrong:

- *Which line is the dark one.* In 13 real boxes at 2.4 um, the line inside a sheet and the one between two sheets told apart by the way the fibres run (round the scroll on a sheet's inner side, along it on the outer; checked on loose sheets), both are equally dark: .41 and .43 of the way to air, middle over boxes. Ours were .43 and .61.
- *How long lines run.* Ours ran through the whole box. It was not the line between pressed sheets: with `press_line` 0 they stayed. `slit`, `plates`, `fibres` and the bright plies were drawn millimetres long, as in a loose sheet, where that is right. In pressed places they now waver up and down by some 20 um and end after .1 to .3 mm.
- *Whether the seam is there at all.* With `press_break` the line between two sheets is there in under half of the way, drawn from the middle of the gap, so that both sheets know of it; the one inside a sheet by the same draw.

Measured with `tools/shapes.py` at places over 95 % papyrus, 9.6 um. Before: the drawing up to f3e6f51, 184 boxes. Now: 47 boxes of rolls 201 and 204 through `looks.py`, `presslist.py` and `render`; only 23 boxes, real and ours together, have such places, so take the last column with .05 of play.

| | real | before | now |
|---|---|---|---|
| how alike a layer is .1 mm on along the sheet | .17 - .22 | .49 | .32 |
| .2 mm on | .08 - .11 | .35 | .16 |
| .4 mm on | .02 - .05 | .21 | .06 |
| closed holes a mm3 | 52 - 70 | 15 | 65 |
| greys from the 10th to the 90th of a hundred, air to papyrus 1 | 1.27 | not taken the same way | 1.26 |
| ends and breaks, share of the faces | .28 - .31 | .16 | .21 |
| how parallel all sheets lie | .30 - .36 | .59 | .49 |
| how regularly it repeats from sheet to sheet | .01 - .02 | .10 | .06 |

At 2.4 um (24 boxes, 20 with both kinds of line in solid places) the line inside is .46 of the way to air, the one between .50; real .41 and .43. Still wrong: sheets end too seldom and lie too parallel. That is the crush's and the breaking's doing, not the lines'.

**Solid ground is one grey** (`press_faint` over 0; drawn box by box by `tools/presslist.py`). The drawing above shortened the lines, but its lenses and plates, short, many and dark, ate the papyrus: places over 90 % papyrus all but vanished, and no seam was faint. Real solid papyrus at 2.4 um is nearly one grey, with soft bands of crossed fibres, a few thin black lines and here and there a gape. So where a place is pressed there are now no lenses and no dark plates; the fibres' bands are stronger and a tenth to a quarter of a millimetre long, and black lines 5 to 10 um high run for one to three tenths. In patches of one to three millimetres, `press_faint` of the ground, the seams are hardly darker than papyrus. `presslist.py` now presses .85 of the boxes (was .5), each in .6 to 1 of its room (was .4 to 1).

Rolls 201 and 207, 48 boxes at 9.6 um through `looks.py`, `presslist.py` and `render`, middle. The first four rows: real is 64 boxes drawn by seed over whole scrolls, volcomp copies at q 8. The rest is `tools/shapes.py` at places over 95 % papyrus, `tools/faint.py` and `tools/weave.py`.

| | real | lines shortened | now |
|---|---|---|---|
| places over 95 % papyrus | .06 - .11 | .02 | .06 |
| 80 to 95 % | .19 - .20 | .09 | .22 |
| 50 to 80 % | .33 - .35 | .38 | .34 |
| under 50 % | .36 - .38 | .52 | .39 |
| ways across a seam that show hardly any dip (over .47) | 6 - 7 % | 0 | 8 +- 2 % |
| how alike .1 mm on along the sheet | .17 | .31 | .26 |
| .4 mm on | .025 | .062 | .046 |
| lines bright (up) or dark (down) | -.11 | -.06 | -.14 |
| greys from the 10th to the 90th of a hundred | 1.41 | 1.20 | .98 |
| closed holes a mm3 | 79 | 65 | 45 |
| ends and breaks, share of the faces | .33 | .21 | .23 |
| how parallel all sheets lie | .27 | .47 | .46 |

Two aims pulled against each other: at 9.6 um solid places were too even (.98 for 1.41), while at 2.4 um the grey changed too much. Both had one cause, and the drawing was changed once more (26 December 2026, afternoon):

- *The thin black lines and the gapes are gone.* At 2.4 um they were what made the grey change by 15 steps instead of 8. Instead there are swarms of short black lenses with a sharp edge, .05 to .2 mm long and 10 to 25 um high, and quiet ground between the swarms.
- *Fibres are as bright as they are dark.* Their dark lines went down to air. Where a fibre runs through a slice such a line is a black dot, and at 9.6 um pressed ground was strewn evenly with dots, which ate the solid places. Now they are softer both ways and up to .4 mm long.
- *One side of a sheet stands out more than the other*, which one is drawn by the box: seen in the sheet's plane real papyrus has one way of fibres more often than two.
- *Fewer faint seams:* `presslist.py` draws `press_faint` from 0 to .25 (was .75), and presses .92 of the boxes (was .85) by .7 to 1 (was .6).

47 boxes at 9.6 um of 201, 207, 210, and 47 of the held-back rolls 203 and 216, on which nothing was tuned; real: 94 raw boxes, and scans of the same looks for the rows on solid places (over 95 % papyrus).

| | real | 201, 207, 210 | 203, 216 |
|---|---|---|---|
| places over 80, 90, 95 % papyrus (`tools/pressed.py`) | .40, .21, .11 | .38, .22, .10 | .26, .12, .06 |
| ways across a seam that show hardly any dip (`tools/faint.py`) | 6 +- 2 % | **21 +- 4 %** | **19 and 20, +- 6 %** |
| lines on the reduced picture, .1 and .4 mm on (`tools/shapes.py`) | .27, .050 | .25, .065 | .26, .064 |
| greys from the 10th to the 90th of a hundred | 1.0 | .93 | .93 |
| two ways of fibres, one way | .11, .10 | .13, .14 | .15, .18 |
| broad shades of 30, 60, 120 um (`tools/shades.py`) | .050, .080, .077 | .039, .068, .073 | .042, .073, .078 |

At 2.4 um, twelve fully pressed places of four rolls: air under .08 in 12 of 12 (wanted 6), the pattern 120 um on .11 (.16 +- .05), 240 um on .02 (.03 +- .05), the fibres' change .45 (about .55, none over .7), grey steps 9.25 (8 +- 3). What still misses: seams are faint too often, since the dark dots that cut them are gone.

**Layers that lead off the sheet** (`askew`, um per mm; 0 by default, in no list yet; 26 December 2026). In solid real papyrus the layers one sees often do not keep to the sheet: over 1.15 mm they lead off it by more than half a spacing in 4 of 10 places, in the drawing above in 1 of 10 (docs/runs-december.md). Every fibre, lens and shade was a function of its own sheet's coordinates, so it could not be otherwise.

- *One depth for the whole pack:* turn plus depth in the sheet. It runs on without a step where one sheet lies on the next. A slow wave of the place (cells of `askew_mm` in all three ways) is added to it, whose slope is `askew`, the root of the mean square; `askew_fine` adds a short one, `askew_spread` makes both steeper here and flatter there.
- *What follows it:* broad shades of 35, 70 and 140 um, the short lenses and their swarms, the dense plies, all read by place and by that depth, so both sides of a seam read the same and a shade goes on into the next sheet. A fine fibre is still read in its sheet's coordinates, at the lifted depth, and ends where the ply does, for the next ply's fibres run the other way.
- *What does not:* the seams, the gaps, the sheets, the fibres' ways and every label. They come from the geometry, before any grey is drawn. **The label follows the sheet, not the layers:** T, phase, depth, normals and `see` are the same bytes with and without it, in all 48 boxes tried and in tests/fray.sh; in `m` only the marks for holes move, with the lenses. At 0 the picture too is the same bytes as before.
- *Only in pressed ground* drawn with `press_faint` over 0, fading out with the press.

- *It is another noise too.* Any `askew` over 0 reads shades and lenses by place and not by sheet, and adds a factor for the broad shades. That alone, without a slope (`askew .01`), makes lines .1 mm on more alike (.253 to .286) and the greys wider (.91 to .97), and changes a voxel by 7 greys in the mean. So a drawing with a slope is to be set beside one with `askew .01`, not beside one with 0. The first reading here did the latter; it was put right with a control.

48 boxes of 203 and 216, same seeds, waves of 2.5 mm, layers smoothed by 96 um, % of ways that lead off by over half a spacing (65 um per mm is just that):

| `askew` | solid (seam over .47) | loose | seams over .47 |
|---|---|---|---|
| 0 | 9 +- 2 | 3 | 36 |
| .01 | 6 | - | - |
| 50 | 19 +- 3 | 12 +- 3 | 35 |
| 100 | 38 +- 4 | 23 +- 4 | 36 |

Against `askew .01`, paired by box: at 50 greys, lines and shades stay but for lines .4 mm on (-.007 +- .003 on .078). At 100 the greys stay, lines .1 and .4 mm on fall by .010 +- .003 and .021 +- .003 (on .286 and .078; the straight drawing has .253 and .058, real papyrus .27 and .050), and shades of 30, 60 and 120 um get 4 to 8 % weaker in the fullest places. Nets read them so (one sheet wrong in 1.15 mm, % of the solid ways, docs/runs-december.md): ours 9 at .01, 23 at 50, 41 at 100; WSM v3 2, 4 and 9. By the rule written before, the test is open in name, as lines moved between .01 and 100.

*How steep real layers are* was measured on 40 boxes of 20 scrolls outside the ladder along traced fibres (docs/runs-december.md). They waver more over short ways than one wave of 2.5 mm does, and boxes differ little. `askew 60`, `askew_mm 1.5`, `askew_fine 100`, `askew_spread 1`, the same for every box, was found by calculation (waves smoothed as the ruler does, plus the straight drawing's own slopes) and then drawn (`tools/presslist.py --askew 60,1.5,100,1`). Slope without its sign, um per mm, same ruler:

| | 10 | 25 | 50 | 75 | 90 | 95 % |
|---|---|---|---|---|---|---|
| solid, .29 mm on, real | 14 | 36 | 79 | 142 | 226 | 299 |
| ours, 96 boxes of 8 rolls | 10 | 27 | 61 | 120 | 204 | 277 |
| solid, 1.15 mm on, real | 8 | 21 | 47 | 93 | 162 | 221 |
| ours | 7 | 17 | 39 | 74 | 125 | 164 |
| loose, 1.15 mm on, real | 6 | 15 | 34 | 62 | 99 | 129 |
| ours | 5 | 12 | 26 | 51 | 88 | 121 |

- The long part of the real slopes is left out: real layers go on leading the same way for over 2 mm, ours do not. Whether that is papyrus or the traces is not known.
- The traces wander too, so the real rows are too steep by an unknown share; where WSM v3 holds the trace's sheet they are 42 and 134 in solid and 30 and 81 in loose places (middle and 90th, 1.15 mm).
- Lines, shades and seams of this setting against real papyrus are not measured yet.

**The level of pressed ground** (`press_less`, `press_bright`, `press_holes`, `press_flat`; all off by default, in no list yet; 27 December 2026). Solid papyrus in our drawing was too bright and had too few dark places. Cubes of .43 mm that are over 95 % papyrus, as densities by the scan's own style (air 0, `sheet` 1); real: the old scans, raw:

| | mean | brightest 2 %, over the mean | darkest 2 %, under it |
|---|---|---|---|
| real, looks of the 8 boxes it was set on | .538 | .600 | .771 |
| as drawn before | .620 | .645 | .638 |
| set | .535 | .652 | .781 |
| real, looks of 17 to 23 other boxes | .570 | .547 | .729 |
| as drawn before | .631 | .688 | .685 |
| **set, not tuned on these** | **.570** | .648 | .776 |

- *Set:* `press_less` by scan (ours less real over .84, .05 in the middle; a scan without a figure takes the middle), `press_bright` .5, `press_holes` 5, `press_flat` .7, `solid` .4. The mean is met on boxes it was not set on; **the brightest places are still a tenth to a sixth too bright.**
- *The dark places* are now as much of the room as in real solid papyrus (4.2 against 3.9 %), but fewer and larger: 217 to 323 a cubic millimetre, 51 against 45 um wide, 33 against 28 high; as long (98 and 93 um). Lenses drawn longer looked better to the eye and were twice too long by this figure.
- *Loose papyrus* well inside a sheet is as dense as solid papyrus in real scans (.60 and .61), so solid ground is no brighter than the rest by nature.
- *Not only solid ground:* inside pieces of papyrus our greys run from 135 to 184 where the old scans have 116 to 161 (10 and 90 %, four looks, 16 and 8 boxes). Measured in units of the picture itself, solid ground lies at 1.07 of the way from air to papyrus in 51 real scans and at 1.03 in ours. In a style's own units, inside pieces of papyrus: loose ground .66 in ours against .60 in the old scans, solid ground .68 against .63 (five looks, 20 and 10 boxes, +- .01 to .02). So all our papyrus is too bright by a style's scale, not the solid alone, and `press_less` alone would make solid ground darker than its surroundings: **mend the level of all papyrus first, then look again:** the styles were fitted before the renderer drew pressed ground, fibres and plates as it does now, so a new fit has to come first. Until then these dials stay off.
- *Withdrawn:* a pattern that lasts along a sheet (it was the tracer that made it, not the papyrus), a dial for the broad shades.

**Solid ground without layers** (`muddle`; 27 December 2026). Real solid papyrus loses its layers for some tenths of a millimetre at a time; ours showed them nearly everywhere, and a painter that was given our drawing did not take them away either. Counted by the slopes of the greys (3 voxels wide,
over 4.5): how far one way stands out before the two others, 0 to 1; noise that has no way at all gives .15. Solid: over 95 % papyrus for .15 mm round.

| solid places | real, 74 boxes | ours before, 64 boxes |
|---|---|---|
| hardly any layers (under .3) | 27 %; by scan 24 % (tenths 3 to 43) | 7 %; by look 6 % (1 to 15) |
| layers over 45 degrees off the sheet and plain to see | 1.4 % | .1 % |
| over 45 degrees off, but hardly any layers | 9.9 % | .9 % |
| one way stands out, middle of all other places | .46 | .55 |

- So what looked like missing steep layers is missing patches without layers: where there are none, the way that is measured is chance. The turn lines of WSM v3 run through these patches along what can be seen on either side.
- *Drawn:* in patches the seams are shut, the bands along the pack's depth give way to lumps of 60, 110 and 200 um, the fibres' lines are weaker. Around them, the same lumps at a sixth of the strength. With the looks of the new scans `muddle` .05, .15 and .29 give 21, 34 and 46 % of bare places, middle of three boxes (one of them has 1, 6 and 20).
- *Size:* bare places are alike with .40 at .17 mm, .17 at .29 mm and .07 at .46 mm in real boxes; ours, with the looks of the old scans and `muddle` .25, .48, .23 and .08.
- *By scan:* the share asked for lies between 12 % (MAN5) and 47 % (0608p); a scan with few solid places is drawn towards the middle, 27 %.

**Stripes and lumps in solid ground, measured** (tools/stripes.py; 27 December 2026, 22:30 UTC). To the eye real solid papyrus has fine, even stripes that follow the sheet, and little change of brightness over wide patches; ours looked cloudy, with spots as long as they are wide. An earlier ruler gave .32 for both: it could not see it. The new one looks only at cubes of .38 mm without gaps (at most a tenth darker than half way to air), only at waves of 33 to 134 um, and compares along the sheet with across it. 85 boxes of 14 scrolls that may be looked at, 53 of ours in the 13 looks fitted to the newest scans, compared scroll by scroll (10 scrolls have solid ground on both sides), drawing of b80d0c5:

| | real | ours less real | in errors |
|---|---|---|---|
| alike 48 um further along the sheet | .47 | -.128 | 4.5 |
| the same 96 um further | .26 | -.104 | 4.6 |
| along less across | .62 | -.137 | 3.5 |
| strength of that band, papyrus less air = 1 | .143 | +.020 | 5.2 |
| spread of what is slower than the band | .102 | +.010 | 1.9 |

- *The signs are the same* whether a twentieth, a tenth or .15 of a cube may be dark.
- *What makes it,* found by switching the parts of the drawing off one after the other (8 places, 6 looks): the fine lumps without a way that `press` adds to `mottle`. Without them the likeness at 48 um goes from .42 to .58 (real .51) and the band from .171 to .152 (real .147). They also make the round dark dots, 68 a mm^2 with them and 39 without; `holes` do not (73 without). Fibres, plates, `solid`, the scanner's noise: hardly anything. The broad shades of `askew` make the slow clouds (.110, .083 without them).
- *What was changed* (28 December 2026): where layers are to be seen the fine lumps keep .45 of their strength and the broad shades .65 (`press_lumps`, `press_shades`); the patches without layers keep all of both. A first try that took them down there too left 6 % of the places without layers (real 14, before and now 11).

| ours less real (errors) | before | now |
|---|---|---|
| alike 48 um further | -.128 (4.5) | -.036 (1.2) |
| along less across | -.137 (3.5) | -.031 (.8) |
| strength of the band | +.020 (5.2) | +.010 (2.0) |
| slower than the band | +.010 (1.9) | +.003 (.6) |
| share darker than half way | +.013 (2.3) | -.002 (.3) |
| **critic, solid places** (AUC, unseen scrolls and rolls) | .969 | **.869**, less by .100 +- .033 |
| critic, all places | .954 | .902, less by .051 +- .021 |
| v3's count of the turns, mean of four spacings | | -.003 +- .009 |
| the same at 180 to 230 um a turn | .995 | .960, less by .035 +- .015 (real 1.19) |

  The critic: trained from nothing on each drawing, 52 boxes of 320^3 at the scans' own voxel in the 13 looks, the same places and looks on both sides, against 60 real ones; three parts by whole scrolls and rolls, 4500 steps. Every part and every group of looks fell. No label moves. **What got worse:** v3 counts wide ground a little lower than before, further from real; a next change here is to be read against the drawing before this one.
  A second start of the critic says the same: solid .972 against .858 (2.3 errors), all .948 against .899 (3.2).
- *Two impressions of the eye, measured (28 December 2026).* That real stripes are finer and run on further is not so: along the sheet both are alike after 48, 96, 192 and 288 um within .023 (1.3 errors at most, 10 scrolls). That ours have no bright faces and dark middle is not so either (tools/facecut.py, 11 scrolls): faces less middle .08 in real loose sheets, .09 in ours. What does differ: under a free face our grey rises too steeply (10 um in, real .92 of papyrus, ours .97; 6.7 errors), and at 70 to 100 um into a pack ours is .02 to .03 too bright (up to 5.8).
- *Still to the eye:* round white grains stand out.
- *Three looks were wrong here in the other way,* PHerc0525, 1482p and 1756p: fitted before pressed ground was measured, too soft, their slow clouds a third too strong against the band. Fitted anew; mean distance from their own scan in three of these figures, in spreads between scans: 2.3 to .7, 2.2 to 1.6, 2.4 to .7. 1482p's stripes are now too short. cass94snumero had the same fault, but its boxes hold no ground solid enough to judge a new fit by: no drawn box wears its look (`nolook` in data/real.tsv).

**Slits and a dark tail in solid ground** (`press_slits`, `press_deep`; 27 December 2026). Beside vctomo's boxes our solid ground gave itself away at once: real sheets that are pressed shut gape again here and there, in long slits pointed at both ends; ours had short round pits or nothing, and was too even. In cubes of .43 mm that are over 95 % papyrus:

| | real, 215 boxes, middle (tenths) | ours before, 12 boxes, 6 looks | ours now, 57 boxes, 34 looks |
|---|---|---|---|
| darker than half way to air, % | 9.8 (6.7 to 12.0) | 2.4 | 10.1 (8.5 to 12.7) |
| half as bright again as papyrus, % | 1.7 (0.5 to 5.4) | 3.5 | 1.9 (0.8 to 3.9) |
| the darkest hundredth (air 0, papyrus 1) | 0.03 (-0.05 to 0.15) | 0.41 | 0.02 (-0.04 to 0.06) |
| unevenness under 10 um | 0.22 (0.16 to 0.29) | 0.10 | 0.19 (0.15 to 0.25) |
| 10 to 19 um | 0.15 (0.13 to 0.18) | 0.10 | 0.15 (0.13 to 0.17) |
| 19 to 38 um | 0.12 (0.10 to 0.14) | 0.09 | 0.12 (0.11 to 0.14) |
| over 38 um | 0.13 (0.11 to 0.16) | 0.12 | 0.13 (0.11 to 0.15) |

- *Slits,* first drawing (cd03cda, 27 December, 08:17 UTC): .1 to .5 mm long and 10 to 40 um high, in layers of the depth through the whole pack, so at any depth of a sheet. **That was wrong, and the figures above did not see it.** A net reads a slit as the border between two sheets: v3 was wrong on 22 % of solid ways (9 before), and in four of five boxes without the slits on 0 to 2 %. Read twice, 48 voxels apart, it agreed with itself as rarely as on real solid ground (37 % of places differ, real 35), but far more rarely than on real ground of 80 to 95 % papyrus (38 for 22) and on looser (36 for 20).
- *Slits, now:* where sheets that were pressed together come apart again, along the seam between two turns, within some 18 um of it; short ones, fewer, between a sheet's two layers as well (`slit_in`). Each is a wedge, highest in the middle, that runs out to a point: many of .05 to .2 mm, a few of .1 to .6, in swarms a millimetre wide. None in patches without layers. Of the new dark, about 73 % lies in the outer two fifths of a sheet (39 evenly spread) and 16 % in its innermost fifth.
  v3 read twice on them (`tools/twice.py`), share of steps where the two readings differ, 31 boxes, 23 looks:

  | ground | real, 92 boxes | slits at any depth | at the seams | **looks fitted with them** | **fitted again** | seams only (`slit_in` 0) | none |
  |---|---|---|---|---|---|---|---|
  | over 95 % papyrus | 35 +- 5 | 42 +- 8 | 21 +- 7 | **20 +- 9** | **8 +- 9** | 8 +- 2 | 24 +- 6 |
  | 80 to 95 % | 22 +- 3 | 38 +- 5 | 20 +- 5 | **16 +- 3** | **19 +- 4** | 12 +- 3 | 28 +- 6 |
  | looser | 20 +- 3 | 34 +- 5 | 18 +- 5 | **16 +- 4** | **18 +- 4** | 12 +- 4 | 19 +- 6 |

  So outside solid ground the drawing is nearly as hard as real papyrus. In solid ground little can be said: **the dark that is added fills seams, and solid ground gets rare.** Of the same 3,204 ways 343 lay in it with slits at any depth, 149 with the looks first fitted, 92 with these. There v3 is still far surer than on real papyrus.

  *Also the slits hold the layers to their sheet, and real layers lead off.* Share of solid ways on which they do so by over half a turn (`tools/leadoff.py`): real 28 to 30 %, slits at any depth 43, looks first fitted 17, these 23. Half the slits and layers twice as steep (`press_slits` times .5, `askew` 110) bring back 26, and twice as many solid ways.

  **Slits at the seams alone make it easier than none:** each then marks a border between two sheets. Whoever asks for more of them has to let those inside sheets grow as well.

- *Where slits lie, once more (27 December 2026).* At the seams they hold the layers to their sheet; along the layers one sees (which climb through the pack by `askew`) they pull v3 off it. `slit_lean` says where the short ones lie, `slit_lean_long` the long high ones: 0 at the seams, 1 along the layers. 30 places of ten rolls, the same in every arm; the last two rows with the finer waves (`bend .42`) as well, all others without. Real: v3's own turns on solid ground of 40 boxes; wrong ways there 1.5 % where two traces confirm the turn, 6.2 % by one. All in %; "twice": steps at which two readings 48 voxels apart differ.

  | short, long | layers lead off by over half a turn: solid | loose | v3 wrong: solid | loose | twice: over 95 % papyrus | 80 to 95 % | looser |
  |---|---|---|---|---|---|---|---|
  | real | 28 to 30 | | 1.5 to 6.2 | | 35 +- 5 | 22 +- 3 | 20 +- 3 |
  | 0, 0 (before) | 12 +- 5 | 11 | 2 +- 2 | 5 | 13 +- 8 | 16 +- 3 | 19 +- 4 |
  | .5, .5 | 26 +- 7 | 20 | 15 +- 6 | 10 | 48 +- 14 | 35 +- 5 | 36 +- 5 |
  | 1, 0 | 20 +- 6 | 19 | 10 +- 3 | 8 | 25 +- 10 | 23 +- 5 | 21 +- 5 |
  | 1, .5 | 25 +- 6 | 23 | 16 +- 4 | 13 | 33 +- 8 | 31 +- 4 | 29 +- 3 |
  | 1, 0, waves | 27 +- 4 | 19 | 7 +- 3 | 9 | 48 +- 21 | 25 +- 4 | 24 +- 4 |
  | .5, 0, waves | **29 +- 6** | 15 | 6 +- 3 | 6 | **27 +- 12** | **23 +- 4** | **22 +- 5** |

  The rule was set before the last two were drawn: the one nearer to real in the three columns of "twice", summed in errors; within one error, the one with fewer wrong ways on solid ground. The half is 1.0 errors off, the whole 1.9, so the wrong ways decided, 5.9 against 6.9. **Kept: `slit_lean .5`, `slit_lean_long 0`: half, by the rule, not shown to be better.** Solid ground is rare in these boxes (137 of 3,300 ways), so its columns are rough. And for a small net trained on drawings only it is still easier than real papyrus: wrong on 15 % of these solid ways, on 29 % of the real ones. An earlier trial of 20 places had all slits along the layers: v3 wrong on 20 % of solid ways, too hard. The looks need no new fit for the waves and the leaning slits: over the 30 places drawn before and after, no figure of `tools/styles.py` moves by more than .3 of what it is known to (the share of thin dark slits, -.3; all others under .15).
- *The dark tail:* what is darker than the middle of pressed ground is put 1 + `press_deep` times as far from it.
- *Tried and dropped:* more and larger lenses (`press_holes` 5) met the same figures and looked wrong, black round pits where real ground has slits. The figures do not know shapes; **the pictures decided,** and of where in a sheet a slit lies they know nothing either: that a net had to tell.
- *Cracks* across sheets are shut where these are pressed solid: they stood in solid ground as short black strokes, which real scans do not show.

### Less even stacking, on paper (26 December 2026; not built)

One whole turn away the direction of the fibres tells the layer in our drawing (.75 of the ways that end on fibres end on the same family; by chance .5), in real papyrus hardly (.52). Why, and what to draw?

*What was measured.* For pairs of points on fibres, one above the other: how many turns v3 counts between them, whether they are of one family, and how far apart they lie. 27 real boxes in solid ground (18 scrolls), 39 in loose (20 scrolls); of ours 40 and 48, all from two rolls, read by v3 too and with the points put off by 15 um as traces are.

| | .5 turn | 1 | 1.5 | 2 | a turn's height within a box, sd of the logarithm |
|---|---|---|---|---|---|
| real, solid | .09 | .62 | .36 | .71 | .24 |
| ours, solid | .13 | .87 | .15 | .87 | .16 |
| real, loose | .12 | .63 | .33 | .69 | .30 |
| ours, loose | .12 | .85 | .17 | .80 | .21 |

*What it says*, held against a pile of sheets on paper:
- **Nothing wanders off.** By the count the share does not sink from one turn to two, it rises a little (+.10 +- .03, +.05 +- .01; why is not known). Had the order of the layers slipped from turn to turn, it would sink. A single layer lost or swapped here and there would not show in this.
- **Turns are more unevenly high than ours**, by .18 (solid) and .21 (loose) on top of what we have. That is the part to draw. In loose ground a turn's height says nothing of the next one's (likeness +.06, -.08, -.10 one, two and three turns on), and along the sheet the likeness falls to a third over some .7 mm. For solid ground only 3 real cubes had enough points, so there both are taken from loose ground.
- **That explains about half of the gap, not all.** On paper a sd of .27 brings .75 down to about .65. The rest (.62 and not .87 by the count itself, where heights play no part) is what points .20 of a turn off their layer would give. If each trace strayed for itself, the share at half a turn would be .19 and not .09. So it is rather whole sheets that lie off the count, the two layers together: v3 counting wrongly over a sheet or more, or evening out heights that are more uneven than it says. In the second case .18 is too little. This cannot be told from these figures.
- **Not the cause: two layers of unequal thickness.** Even strongly unequal ones (sd .6) leave .95 at one turn. A dial for it was written, and dropped before anything was drawn.

*How it would be drawn.* In the `.scr`, not in render: `tools/spread.py` already stretches a scroll along its radius by a factor that is never negative, so no sheet can cross another, and labels come from the moved sheets, so they stay exact. It would get a second, fine factor: exp(sd x noise), free from turn to turn, over .7 mm along the sheet. Air goes first; where there is none, the sheet itself gets thinner or thicker, as it does today.

*Weak points.* Along the radius is not across the sheet where a fold stands on end, and there it does little. Points lie .3 mm apart, so .7 mm is about the shortest length they carry. A free height each turn adds up over many turns; it has to be drawn back to the mean over some six.

*Cost:* two to three hours of work, one turn of the card for 48 boxes of the two rolls already there, no new roll. *Passed if* `cross` finds nothing, the sd within a box reads .24 and .30 (+- .03) by v3 as real ones do, and the middle height stays.

### Where real unrolls fail, measured

Faults a centimetre of sheet followed, against the average place; unrolls made with WSM v3 (24 December 2026). The judges lean on networks themselves, and this says where faults are, not why.

| place | PHerc0332 | PHerc0841, two ordinary boxes |
|---|---|---|
| sheets under 9 voxels (of 9.6 um) apart | 1.5 | 2.7 |
| 9 to 11 voxels apart | 1.5 | 1.7 |
| tilt over 60 degrees | 1.6 | 1.5 |
| hardly any air between sheets | 1.3 | 1.3 - 1.4 |

A crushed box of PHerc0841 has 4.5 faults a centimetre, the two others 1.1 and 1.2, and they are spread evenly over it, whatever the spacing or tilt nearby. **So whole crushed regions are needed, not tight spots in good
papyrus.** Of 40 faults of another scroll looked at, 35 % lay in papyrus pressed or fused beyond telling even at 2.4 um, 18 % where it is torn or crumbled. Folds are rare (.7 % of PHerc0332's papyrus).

## The networks

- **Slice net:** whole cross-sections, 8 to 32 slices thick. It sees every turn, so it can count them.
- **Cube net:** cubes of up to about 768 voxels a side. It sees how sheets run in all three directions.
- Their answers are joined into one winding, with "cannot tell" as an allowed answer.
- They train at 2.4 um and 9.6 um from the same scrolls.

## The painter

A 3D diffusion network: a simple render in, a realistic one out. It is trained on real CT without labels or pairs. Real CT is reduced to a coarse picture (smoothed, noise taken off), and the network learns
to put the detail back; our simple render is reduced the same way and handed to it. So where the sheets are comes from the simulation and the look from real CT. The style (scroll, scanner) is an input. Its
noise is tied to the place in the scroll, so that boxes match where they meet. Every painted box is tested: a box in which a sheet has moved is thrown out. The unrolling networks train on painted and on
simply rendered boxes, mixed.

## Style

Three groups of dials, apart from each other: **papyrus** (sheet and layer thickness, fibre and strip width, grain), **condition** (tightness, lean, waviness, cracks, air) and **scanner** (voxel size, energy,
distance, blur, contrast, noise). For each real scroll: measure grey levels, noise and its spectrum, the profile across a sheet, spacing, tilt and bending on boxes without any label; then search for the
dials whose renders measure the same. A scroll scanned two ways tells the papyrus from the scanner.

In training half the scrolls carry one real scroll's dials; the others mix the groups freely and go beyond the measured ranges.

**Real scans used for measuring and for the painter** never come from the reserved thirds of the Vesuvius Challenge's Grand Prize scrolls. **PHerc0332 is the test scroll:** nothing is fitted to it.

## Steps

Each step ends with the canary (below), so that polish never runs ahead of use.

1. A full-size rolled scroll, not crushed, and the renderer at both resolutions, shown beside real CT.
2. Crushing.
3. Breaking, fusing, parting layers.
4. Fibres and the scanner; dials fitted to real scrolls.
5. The networks at full size, and PHerc0332 unwrapped from nothing else.

**The canary:** a small net, trained in a few hours on what the generator makes that day and on nothing real, is run on the same few real boxes, easy to hard. Its score there is the one that counts.
