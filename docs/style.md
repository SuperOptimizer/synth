# Style files

`render --style FILE`: text, one `key value` a line, `#` starts a comment. A key left out keeps its default; a key not listed here stops the program. Measured ones: `styles/NAME.txt`.
Lengths in micrometres on the unpressed sheet unless said otherwise. **Grey** is the 8-bit grey of `ct.u8`. The scanner's widths are in voxels of the render, so a style belongs to one voxel size: say which with `um`.

The defaults are the middles of the fitted styles, none of a scroll of the ladder: at 9.6 um, and at 2.4 um where that differs (any `--um` under 3.5).

| key | default | |
|---|---|---|
| `um` | 0 | the voxel size the style was measured at; 0: any. Rendering at another size prints a warning |
| **papyrus** | | |
| `cell_long` `cell_wide` `cell_high` | 100 30 15; 85 25 16 | the hollow cells of the pith: along the fibres, across them, through the sheet |
| `wall` | 3.5 | thickness of a cell's wall |
| `hollow` | .56; .6 | how empty the cells are: 0 solid, 1 air |
| `fuzz` | .32 | fine unevenness of the burnt material, relative |
| `streak` | 0; 1.7 (.9 with `--fray 1`) | fine streaks along the fibres (cell walls), some 7 to 13 um wide, 60 to 90 long: relative unevenness. Where there are ribbons: in them only, 140 to 220 um long |
| `fibre_pitch` `fibre_radius` | 260 34 | the bundles of fibres: distance from one to the next, middle radius |
| `bundle` | 0; 1 with `--fray 1` | over 0: each layer is ribbons of fibres in soft pith; 0: evenly spread round bundles, as before (then `streak` 1.7) |
| `bundle_pitch` | 230 | um from one place for a ribbon to the next; 1 to nearly 10 of 10 places are taken, by region; ribbons are some .3 to 1.2 of it wide |
| `lines` | 1.7 | the fine lines along a ribbon, 12 and 26 um wide: relative unevenness |
| `pith` `relief` `perish` | .8 .3 .55 | the ground between the ribbons: its density over a cell wall's; how much lower than the ribbons it lies, share of the layer; how much of it has holes |
| `plies` | .8 | thin plies through the depth of a layer, long along the fibres, narrow across them: relative unevenness |
| `stand` | 1 | how far a ribbon's grey stands off the ground's: 1 as solid as its walls, 0 not at all |
| `tube` | 0 | some ribbons are empty inside, over some .2 mm at a time: how empty the emptiest are |
| `sizes` | 0 | the ribbons' widths are spread by a factor of up to e^sizes either way |
| `broken` | 0 | lines and plies chopped into pieces of some .1 mm |
| `cloud` | 1 | slow changes of the ground's density, .1 to .4 mm wide |
| `mottle` | 0 | fine lumps everywhere in the papyrus, 13 and 24 um, no way before another: collapsed cells and ash. Together with `fringe` this is how strong the grain is, and it differs from scan to scan |
| `fibres` | 0 | light and dark lines along the fibres through the whole layer, 20 to 90 um wide and millimetres long, not in its ribbons alone. A real sheet cut along its face is all lines, one layer across the other |
| `plates` | 0 | for 2.4 um: thin plates within a layer, one on the other, 8 to 20 um thick and wide as the sheet runs; from the side fine light and dark lines, some of them open |
| `holes` | 0 | where the fibres have come apart: flat slits of air in the papyrus, some 15 um high, .05 to .3 mm wide and long, at any depth and most of all at the face. 1.5: some 8 % of whole papyrus is darker than half way to air, as in real boxes; without them 5 %. In pressed ground (`press_faint` over 0) they are few and other ones: black lenses with a sharp edge, .05 to .2 mm long and 10 to 25 um high, in swarms, with quiet ground between. The place keeps its turn in the labels, `m` has 1 and 128 there |
| `solid` | 0 | pressed places only: thin plies all but as dense as wood here and there, some tenths of a millimetre long, at any depth. Real pressed papyrus has such a bright tail of greys |
| `specks` | .15 | fine bright specks, 3 to 8 um: share of the places, 40 um apart, that have one |
| `fibre_dense` | 1.04; 1 | their density; 1: solid papyrus |
| `strip_wide` | 14000 | the strips each layer is laid from |
| `slit` | .6 | share of the sheet's area where a layer has split into leaves inside |
| `slit_open` | 30 | how far such a split opens at most, never more than an eighth of the sheet; a third of it where sheets are pressed on each other |
| `rough` | 12; 12.8 | height of the faces' pits and bumps |
| `uneven` | .12 | slow changes of density along the sheet, relative |
| `grain_rate` | 73; 20 | bright mineral grains per cubic mm of papyrus |
| `grain_size` | 14 | their middle radius |
| `grain_dense` | 3 | their density |
| **scanner** | | |
| `blur` | .88; 1.84 | voxels: sigma of the blur |
| `fringe` | .9; .46 | strength of the bright and dark lines at edges (phase contrast): out = x + fringe (x - x blurred by `fringe_wide`) |
| `fringe_wide` | 1.45; 2.25 | voxels, sigma |
| `noise` | 1.6; 3.8 | grey, standard deviation in open air |
| `noise_sheet` | 5.3; 11.6 | the same inside papyrus of density 1 |
| `noise_wide` | 2; 2.46 | voxels: sigma of the noise's own blur (the figures above are after it) |
| `noise_fine` `noise_fine_wide` | 0 1.3; .75 1.27 | a second, finer noise on top: its strength over that of the first (both in air and in papyrus), and its sigma in voxels |
| `ring` | .7 | grey: standard deviation of the rings round the axis |
| `drift` | 3 | grey: slow changes over the volume |
| `drift_mm` | 8 | mm: how slow |
| **grey** | | |
| `air` | 58; 42 | grey of open air |
| `sheet` | 170; 172 | grey of solid papyrus, density 1: density d has air + d (sheet - air) |
| `mask_mm` | 1.5 | mm outside the scroll's outline beyond which the volume is 0; negative: no mask |
| **fine shape** (`src/fray.h`) | | the defaults here are those of `render --fray 1`; without it `fray`, `bend` and `crumble` are 0. Labels follow the shape, so one scroll takes one set of these |
| `fray` | 1 | how far a sheet's leaves part, 0 .. 1.5; 0: whole sheets, as the `.scr` has them |
| `lift` | 1 | how often a strand of a layer lifts off and hangs in the sheet's own air, 0 .. 1.5 |
| `dense` | .5 | how much of the scroll is dense masses with short openings; 0: none is closed |
| `litter` | 0 | crumbs in the gaps: the inside of sheets broken down to a sponge of cells, in heaps on their faces, up to .35 mm high or to the next sheet. 1 covers some three quarters of the faces thinly, 1.5 nearly all, .5 a third. In the labels the place keeps its turn, `m` has 64 there, and `see` falls by up to half |
| `rolls` | 0 | strips of skin rolled up along their fibres and pressed flat, lying in the gaps, .1 to .3 mm wide: the share of the places that have one, 0 .. 1.5 |
| `press` | 0 | how much of the box is pressed, 0 .. 1: masses of some millimetres where the sheets swell until they touch (.4: a third of the room, .7: five sixths). `tools/presslist.py` gives each box of a list its own |
| `touch` | 0 | how often two neighbours touch, by themselves, over some tenths of a millimetre, in and out of the pressed masses. Each gap by its own place, so sheets do not lie like a comb, all as far apart; `press_gap` holds here too |
| `press_line` | 12 | um: how wide the line between two layers stays there, a sheet's own bond and the next sheet alike; in places it is not there at all, for a tenth of a millimetre or for several, and seldom it opens to a lens three times as wide |
| `press_gap` | 240 | um: the widest gap between two sheets that pressing closes whole; one of 1.5 times that it closes by half, one of twice that not at all. A sheet grows by at most as much, so 240 makes sheets twice too thick where the turns lie 270 um apart; `tools/presslist.py` draws 40 to 90. With `press` near 1 and 30 to 50 here, sheets that touch have no telling line anywhere and gaps that are open stay so |
| `press_break` | 0 | 1: the lines waver, stop and go on, over half of the way there is none; the one inside a sheet and the one between two are drawn alike. `slit` ends where a place is pressed. (That fibres, plates, slits and dense plies are short in pressed papyrus, .1 to .3 mm, and waver, holds with and without) |
| `press_faint` | 0 | 0: pressed ground is drawn with the lenses and plates of a loose sheet. Over 0 it is drawn as real solid papyrus looks: one grey with the soft bands of its crossed fibres, no plates, and swarms of short black lenses (`holes`). `fibres` counts there up to 1.2 only, and their dark lines are no deeper than their bright ones are high: seen end on, deep ones are black dots. The number itself: about this share of the pressed ground, in patches of a millimetre to three, has its seams hardly darker than papyrus, on both sides of a sheet at once. `tools/presslist.py` draws it box by box |
| `askew` | 0 | um per mm: in solid papyrus (`press_faint` over 0) the layers one sees do not keep to the sheet: slow greys, lenses and the depth of the fine lines run at a slant to it, as steep as this (root of the mean square), by a wave with cells of `askew_mm`, and go on over a seam into the next sheet. Seams, sheets, the ways of the fibres and all labels stay the sheet's own; only the marks for holes in `m` move. Half a turn's height over 1.15 mm is 65. A test so far (docs/design.md), drawn by no list |
| `askew_mm` | 2.5 | mm: the cells of that wave |
| `askew_fine` | 0 | um per mm: slope of a short wave on top, cells of .5 mm: the layers waver on their way |
| `askew_spread` | 0 | how unevenly both slopes are spread from place to place, by a field with cells of 2 mm: 1, from a third to three times. `askew 60`, `askew_mm 1.5`, `askew_fine 100`, `askew_spread 1` come near 40 real boxes (docs/design.md) |
| `askew_far` | 0 | um per mm: a steady tilt on top, mostly round the scroll: the layers lead off the same way for a millimetre and more, in the next place another way (docs/critic.md, the trial) |
| `askew_far_mm`, `askew_far_long` | 5, 2.5 | mm: the cells of that tilt; how many times as long they are along the scroll |
| `press_less` | 0 | how much less dense pressed ground is (`press_faint` over 0): so much is taken off, but no papyrus vanishes, and no label moves but the marks for holes. Real solid papyrus is hardly denser than loose, ours came out .05 to .1 too bright; what to take is the scan's own affair (docs/design.md) |
| `press_bright` | 1 | how strong the bright half of the fibres' lines is there |
| `press_holes` | -1 | swarms of lenses there: takes the place of `holes`, up to 5; below 0 `holes` counts as before |
| `press_flat` | 1 | the length and width of those lenses, 1 as before; their height stays |
| `press_deep` | 0 | how much darker what is darker than the middle of pressed ground gets: .4 puts it 1.4 times as far from the middle. Scans have a long dark tail there. No label moves |
| `press_lumps` | .45; 1 | how much is left of the fine lumps without a way (`mottle`, and what pressed ground has of them besides) where layers are to be seen; the patches of `muddle` keep all of them. 1: as before 27 December 2026, too loud, with round dark dots, the stripes along the sheet drowned (docs/design.md). At 2.4 um not measured, so left at 1. No label moves |
| `press_shades` | .65; 1 | the same for the broad shades that `askew` draws, .3 to .9 mm long |
| `press_slits` | 0 | pressed sheets gape again where they touch: thin wedges with pointed, ragged ends along the seams between turns, many short ones (.05 to .2 mm) and a few long ones (.1 to .6 mm), in swarms; 4 few, 8 as real solid papyrus, 11 many. None in patches of `muddle`. Needs `askew` and `press_faint`. No label moves but the marks for holes |
| `slit_high` | 15 | how high these slits are: 15 as most scans, 25 half as many voxels again |
| `slit_in` | .5 | how many of the short ones lie between a sheet's two layers beside those at its seams: 0 none, 1 as many |
| `slit_lean` | .5 | where the short slits lie: 0 at the seams between turns (and a sheet's own two layers), 1 along the layers one sees, which `askew` lifts off the sheet. The nearer to 1, the more a net takes them for the wrong seam |
| `slit_lean_long` | 0 | the same for the few long, high ones. Over 0 the drawing gets harder than real papyrus (docs/design.md) |
| `crossed` | 0 | how impure a sheet's two layers are: here and there, by depth and place, the lines of the other way run in a layer as well as its own, or instead of them. 0: each layer shows only its own way; 1: over many places as much of the other. In all papyrus, pressed or loose |
| `muddle` | 0 | patches of solid ground in which no layers are to be seen, one to four tenths of a millimetre wide: no seams, no bands, their greys are lumps with no way before another. By the figure `bare` of `tools/measure.py`: .05 gives 21 % of solid ground, .15 34 %, .29 46 %, with the looks of vctomo's scans; 0 none. Needs `askew`. Labels stay the sheet's |
| `press_bond` | 1 | the line inside a sheet, over `press_line` |
| `press_even` | 0 | 1: at pressed places nothing in one spot says which line is inside a sheet and which lies between two: both come from the same draw, one line each, as wide and as broken, the papyrus as firm beside both. A place is then pressed or not, with an edge of some .1 mm between: half pressed, the line to the next sheet would still be the wider one |
| `press_way` | 1 | how strong the fibres' fine lines are at pressed places: 0 leaves the ribbons and plies alone to show which way a layer runs |
| `crooked` | 0 | cracks through a sheet: 0 straight slots, 1 they wander, lean from leaf to leaf and are bridged here and there |
| `bend` | .42 | strength of the fine bends, 0 .. 1.2, crumbled places included. The labels go with it. Until 26 December 2026 1 with `bend_mm` .55, too much; until 27 December .15 with 1.4, too smooth: sheets drawn so wave half as much as real ones (docs/design.md) |
| `bend_mm` | .55 | their size, mm; a second set is .42 times as large |
| `bend_long` | 1.6 | their size along the scroll, times `bend_mm`, 1 .. 4: real sheets wave less along the scroll than round it, for their length. 1: as they were until 27 December 2026 |
| `crumble` | .5 | how much of the scroll is crumbled and pressed together beyond telling, 0 .. 1.5 |

Papyrus of the default style is about .6 dense on average, its walls and fibres 1 and more, so a sheet's own mean grey is well below `sheet`.
Everything but the outermost mask is in 1 .. 255; 0 means outside only.

## The drawing of 26 December 2026, afternoon: what it meets and what it misses

`tools/presslist.py` as it stands (`press` .7 to 1 in .92 of the boxes, `press_faint` 0 to .25), on looks of 8 to 9.6 um scans. Rolls 201, 207 and 210 were looked at while the drawing was changed; **203 and 216 were not, nothing was fitted on them.** 47 boxes each; +- is one error over boxes. Real: 94 raw boxes, and scans of the same looks for the rows on solid places (over 95 % papyrus).

| at 9.6 um | wanted | real | 201, 207, 210 | 203, 216 | |
|---|---|---|---|---|---|
| ways across a seam that show hardly any dip (`tools/faint.py`) | 7 to 13 % | 6 +- 2 | **21 +- 4** | **19 +- 6, 20 +- 6** | **missed** |
| lines on the reduced picture, .1 mm on (`tools/shapes.py`) | at most .25 | .27 | .25 | .26 | at the edge |
| the same, .4 mm on | at most .045 | .050 | **.065** | **.064** | **missed** |
| places over 80, 90, 95 % papyrus (`tools/pressed.py`) | as real | .40, .21, .11 | .38, .22, .10 | **.26, .12, .06** | **missed on the held-back rolls** |
| mean papyrus of the boxes | as real | .69 | .63 | .59 | low |
| papyrus of a whole section, all of it pressed by .85 (`tools/sections.py`; real: 30 scans) | .65 to .70 | .70 | **.81, .78, .81** | **.79, .73** | **missed, too full** |
| how far a sheet runs straight there, mm, the middle of it | 3 to 4 | 3.0 | **2.1, 2.2, 1.5** | **2.2**, 2.9 | **missed**, 216 near |
| greys, from the 10th to the 90th of a hundred | as real | 1.0 | .93 | .93 | near |
| two ways of fibres | as real | .11 | .13 | .15 | somewhat high |
| one way of fibres | as real | .10 | .14 | .18 | somewhat high |
| broad shades of 30, 60, 120 um (`tools/shades.py`) | over .041, .070, .071 | .050, .080, .077 | .039, .068, .073 | .042, .073, .078 | low, at the edge |

| at 2.4 um, 12 fully pressed places of 201, 204, 207, 210 | wanted | found |
|---|---|---|
| places with air under .08 | 6 of 12 | 12 of 12 |
| the pattern 120 um on | .16 +- .05 | .11, at the edge |
| the pattern 240 um on | .03 +- .05 | .02 |
| the fibres' change from layer to layer | about .55, none over .7 | .45, none over .7 |
| steps of grey | 8 +- 3 | 9.3 |

How solid a box is differs from box to box far more than between the two groups of rolls: from 0 to 84 % of its places are over 80 % papyrus, so .38 and .26 are .36 +- .04 and .27 +- .03 by boxes. It goes neither with the gaps between the sheets, nor with the place in the roll, nor with any dial, and over whole sections 203 is as full as the three; 216 is a looser roll. Straight runs are read from the picture: an earlier drawing, perhaps pressed less, gave 4.0 mm and .68 papyrus for 201 with the same sheets. So part of the miss is what can be read in solid ground, not the sheets.

The share of faint seams goes neither with `press_faint` nor with `press_line`, and a little with `press_gap` (.28) and `blur` (.27), each some two errors over 48 boxes. A hint, no finding: `--gap 40,60` has not been tried.

The faint seams are the price of the other rows: what cut a seam before were black dots strewn over the pressed ground, and those ate the solid places and made the grey at 2.4 um jump twice as far as it does in real scans.
