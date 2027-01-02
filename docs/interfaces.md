# Who gives what to whom

One file type for scrolls, `NAME.scr` (`include/scroll.h`), and one for boxes. Change either only by a commit of its own that says so.

    roll   OUT.scr  --seed N [--like KIND] [--mm-high H --radius R --pad F ..]   a rolled scroll, not crushed; --pad: for sheets F times as thick as their papyrus
    crush  IN.scr OUT.scr --seed N [--loads ..] [--pad F] [--uneven S]               pressed; points move, thickness gives, T stays. --pad: takes one rolled so, writes the papyrus' thickness
    crush  IN.scr OUT.scr .. --again ROLLED.scr [--iron MM --rigid R --yield K --least MM --most R] --loads ..   IN, crushed from ROLLED with the same --seed, --pad and --uneven, pressed on
    breakup IN.scr OUT.scr --seed N [--damage ..]                            cracks, holes, flakes, parted layers, fusing
    cross  IN.scr                                                            exact test: prints crossings, exit 1 if any
    render IN.scr OUTDIR --um 9.6|2.4 --org Z,Y,X --n NZ,NY,NX [--style FILE --seed N] [--labels 1]
    rollvol ROLL.scr OUT LIST [--name N]                                     boxes drawn side by side as the winding net reads a scroll: one picture, one winding volume, the middle line; `rollvol grid ROLL.scr UM SIDE` names the boxes that cover a roll
    script lay|draw|say                                                     Greek text to the strokes of a made-up papyrus strip (docs/text.md)
    ink2d  train|draw|judge|reader ..                                       pen strokes to ink as our ink maps show it; judges of made ink (docs/text.md)
    sh tools/text/strip.sh TEXT OUT --style NAME ..                          from a text to OUT.ink, OUT.pen, OUT.letters, OUT.txt (below, "From a text to a scroll")
    sh tools/text/measure.sh, fit.sh ..                                      how a real scroll is written, without reading it, and the dials that write like it
    rollink STRIP ROLL.scr LIST [--depth UM]                                 a strip of ink laid on a roll's written face: ink.u8 beside the labels (below, "From a text to a scroll")
    rollink .. --into GREYS                                                  besides, the ink laid into the boxes' pictures, without a net: PICTURE.ink/ct.u8
    python tools/rollflat.py cut|put|check ROLL.scr LIST ..                      a made roll unrolled by its own surface: the flat windows that ink nets read, out of a crushed roll's picture; `put`: what was changed in such windows (`sheet make --keep`) laid back into the roll's picture; `check`: the labels asked at the same places
    sheet  train|make|page|cut ..                                            made-up CT of flat sheets with ink where it is asked for (docs/sheet.md); `page`: a piece of an ink strip as one sheet of any size
    boxes  IN.scr DIR --n COUNT --um U --side VOXELS --seed N                where to render: lines for render --list, each box round a random place of the sheet
    paint  SIMPLEDIR OUTDIR --net FILE --style NAME [--seed N]               the look of real CT on a simple render; the seed is the scroll's own unless given
    critic train|score|maps LIST ..                                          real or ours, for every place of a box (docs/critic.md); it sees real CT, so no unrolling net learns from it
    tools/boxes.py  (import)                                                 how a measuring tool opens a box: one of a real scan only after FORBID=forbid.py has been asked, `look` unless REAL_FOR says otherwise (run: a net is judged there); a box.txt that names neither a scan (`real`) nor a roll (`scroll`) is refused
    python tools/shapes.py boxes OUT.tsv --real DIR .. --made DIR ..            what the shapes at a place are like, real beside ours, without a net; then: shapes.py weigh OUT.tsv (docs/critic.md)
    python tools/stripes.py NAME=LIST ..                                      does the grain of solid papyrus run in stripes along the sheet or stand in lumps without a direction: real and drawn boxes alike, no net, some 5 s a box; EACH=1 scan by scan (docs/design.md)
    python tools/grit.py NAME=LIST ..                                         the bright grains in papyrus: how many, how large, how bright, how round; real and drawn boxes alike; EACH=1: scroll by scroll
    python tools/facecut.py NAME=LIST ..                                      the mean grey across a sheet from face to face, faces found by the step to air: loose sheets, and packs by the depth under their free face; EACH=1; DUMP=FILE.npz
    python tools/pressed.py made OUT.tsv BOX ..                                how much of a scroll is pressed solid, to hold against real scrolls (docs/critic.md)
    python tools/covers.py cut LIST FOLD DIR .. | say DIR                       what a trained critic goes by: a part of the picture covered in real and ours alike, and how much of the gap in its answers that takes away (docs/critic.md)
    python tools/sections.py made OUT.tsv NAME=BOX .. [--pics DIR]              a whole cross-section: where the open ground lies, how far gaps run, how flat the section and its sheets lie (docs/critic.md)
    python tools/packs.py made OUT.tsv NAME=BOX .. [--win MM] [--pics DIR]    a whole cross-section: packs of sheets that lie one way, their number and size, and how sharply they meet (docs/design.md)
    python tools/shades.py OUT.tsv NAME=BOX,..                               broad shades of solid papyrus, 30 to 120 um across the sheets, and how far they go on along them (docs/design.md)
    python tools/blurbox.py LIST [K]                                         K smoothed copies of each box's CT beside it, for `cube train --blurred K`
    python tools/faint.py real='REAL/*_r?' ours='OURS/*'                     how faint the seams between sheets are over 1.15 mm, real beside ours, without a label or a net
    python tools/pressgate.py NAME=FILE.tsv,.. [--choose]                    do nets hold pressed boxes of unseen rolls as well as plain distance: gate P of docs/bignet.md, from `bignet window --turns 1`
    python tools/places.py OUT.tsv [--ranks 7,12] [--scans STYLE ..]          new places by chance for data/painter.tsv, only below the reserved thirds
    python tools/drawnplaces.py ROLL.scr [--n 9] [--side 256] [--clear LIST]   places for boxes in a drawn roll by the same rule, no card needed
    sh tools/judgeset.sh A|A2|B|T|U|H OUTDIR [ROLL ..]                            the drawn boxes the painter is tuned and judged on, from the seeds (data/judgeset.tsv)
    python tools/leadoff.py NAME=GLOB ..                                    how far a sheet's layers lead off it, by one rule in real boxes (turn.i8) and drawn ones (ph.f32)
    python tools/turnjoin.py BOX ..                                         v3's turns of a real box as one field, BOX/turn.i8: cos, sin and how sure, i8 [3][n/2], counted as ph.f32 is
    python tools/newscan.py BOX .. OUTDIR                                   real boxes cut from an old scan, found again in its new reconstruction (data/real.tsv: "new of") by the picture itself; points along fibres move along
    python tools/onfield.py CUBES.tsv OUT.scr OUT.tsv [--ph DIR]             flat sheets along a given field of turns (a net's, of any cube), to draw our papyrus in that shape; folds within a cube are left out
    fullrun/lists.sh ROLLS OUT                                              the full run's lists of boxes from any folder of rolls (needs no card); PRESSED: the share of strongly pressed boxes. docs/bignet.md
    python tools/hold.py prep|run|read ..                                    does a net hold one sheet over 1.15 mm on the ladder's hard boxes: gate R of docs/ladder.md, for scoring only
    python tools/coarse.py SCROLL.scr LIST                                   boxes at 2.4 um, each as its own scanner sees it: coarser looks drawn at their own voxel and enlarged (docs/bignet.md); LIST from tools/looks24.py and presslist.py
    meshbox SURF CT OUTDIR --n N [--um 2.4] [--off V] [--measure 1]           a box from a real scan and surfaces laid along its sheets (tools/surfs.py writes SURF): labels where two neighbouring sheets are known, see = 0 elsewhere. Its text must say "real"; bignet takes it only with --real 1
    cube   train|tiles ..                                                    the unrolling net; `tiles` writes max's `wsm tiles` files

`make.sh OUT SEED` runs them all, from a seed to a list of boxes.

**A box** is a folder, arrays raw, C order z y x. A program may also hand it on in memory, same contents.

| file | type | |
|---|---|---|
| `box.txt` | text | `um U`, `org Z Y X` (mm), `n NZ NY NX`, `scroll NAME`, `seed N`, `grey AIR PAPYRUS` (the renderer's: what the painter takes for air and papyrus), one a line. `axis Y0 X0 Y1 X1`, if there: the roll's middle in the box's first plane and in the one past its last, voxels of the picture from the box's corner, mostly outside the box (`tools/axis.py SCROLL.scr BOX ..`; `coarse.py` writes it): for nets that may be told which way is outwards. In a painted box also `painted STYLE SEED ..`, and `checked ok` or `checked FAILED` once `paintcheck.py check` has seen it: `cube` refuses a painted box without `checked ok` |
| `ct.u8` | u8 [n] | the picture; 0: outside |
| `T.f32` | f32 [n/2] | the running turn, also in the gaps; NaN: no turn (outside the scroll, inside the core) |
| `ph.f32` | f32 [n/2] | the sheet coordinate: a whole number on a sheet's middle, one more on the next sheet outwards, constant along a sheet apart from the step at the winding's start line. T = ph + angle / 2 pi of the material. A net learns cos and sin of 2 pi ph and its differences |
| `uv.f32` | f32 [n/2][2] | place on the flat sheet, mm; NaN: no papyrus |
| `w.f32` | f32 [n/2] | depth in the sheet, -.5 recto .. .5 verso; NaN: no papyrus |
| `n.i8` | i8 [n/2][3] | the sheet's normal towards verso x 127, z y x; in the gaps the nearest sheet's; 0 0 0 where none is within reach |
| `m.u8` | u8 [n/2] | 1 papyrus (the sheet's body, for the turn), 2 touches the next sheet inwards, 4 outwards, 8 fused, 16 parted: on papyrus of a frayed box a leaf that has come away from its sheet by over .01 mm (with 2 or 4: it lies against the next sheet), without 1 the air between the layers; 32 crushed, 64 flake (no turn), or, without 1, crumbs lying loose in a gap (style `litter`, `rolls`): no papyrus of any sheet, `T` and `ph` there are the gap's, 128 papyrus missing here; 1 and 128 together (`LM_HOLE`, `--fray 1` with ribbons only): inside the sheet's body, but no material in the middle of the cell, a hole or low ground between ribbons: a mask of papyrus is `(m & 129) == 1` |
| `see.u8` | u8 [n/2] | 0..255: how much contrast is left to tell this sheet from its neighbours at this resolution. 0: cannot be told: also in air over .1 mm from the last sheet present where the next one is lost, in wide hollows, and where the turn jumps between neighbours at a sharp fold |
| `part.u8` | u8 [n/16] | only where `cube part` was run: how far the picture's grain runs off the sheet in a block of 8 cells, 1 + 1000 x the mean difference between the two directions, unit vectors (about the angle in radians; 255: that or more); 0: hardly any papyrus there. `cube train --part` draws its windows by it |

n / 2: every even voxel's 2^3 cell, value at the cell's middle.
`render --ask tight` puts something else into `see.u8`, to check drawings by: how firmly the sheets are pressed on each other on both sides of the place, 0 .. 255 (docs/style.md, `press`). Everything else stays the same.

`render --cell 4` or `8` makes the labels' cells 4 or 8 voxels wide (labels at 9.6 um beside a CT at 2.4): then `box.txt` has a line `cell C`, every [n/2] below reads [n/C], and origin and sides are multiples of C. No such line: 2.
A box whose picture was drawn at a coarser voxel and enlarged (`bignet enlarge`) has lines `scan U`, that voxel in um, and `look umU`.
A box with `press` over 0 has a line `press P LINE`, the two dials it was drawn with.

What the renderer makes of this where it leaves room:

- **Origin:** rounded to even voxels of one lattice that starts at 0 mm; `box.txt` has the rounded one. So boxes of one scroll at one size fit together, and a box cut from a larger one is the same bytes. *Not quite so on crushed rolls:* how far a layer parts is worked out on the sheets some 2 mm round the box, and a run of parted places that comes from further out is cut there. Labels and picture of one box always come from the same run and fit each other; but the same place drawn in a larger box may differ in a few voxels. (Until 28 December 2026 a box without labels gathered a narrower ring than one with them: 12 of 52 boxes of 320^3 differed, in 36 to 9,400 of 33 million voxels, up to 105 voxels inside. Now it is one ring.)
- **Between two middles** `T` and `ph` rise in proportion to the distance, so where two sheets touch, `ph` is half way: also in a fold, where both sides rise (or fall) to the same value at the contact and the gap holds that value.
- **NaN in `T` and `ph`:** outside the last turn, in the core inside the first, beyond the ends, in flakes. A hole keeps its turn (`m` 128). The air between parted layers has a turn and `m` 16 without 1.
- **Many boxes in one run:** `--list FILE`, a line each: `OUTDIR Z,Y,X NZ,NY,NX [STYLE]` (a style file for this box alone). `--ct 0`: labels only. `m`'s bits have names in `include/labels.h`, the look's keys are in `docs/style.md`.

# From a text to a scroll

The stages of docs/next.md. What stage 1 writes is settled with the people who write it; this is what stages 2 to 4 read.

**An ink strip** is NAME.ink, NAME.pen and NAME.txt (and NAME.letters, which no later stage needs). `tools/text/strip.sh` writes all four (docs/text.md):

| file | type | |
|---|---|---|
| `NAME.ink` | u8 [H][W], raw | ink as the readers' maps show it, worn: 1 + 254 p, 0 not known. Blank ground is not p = 0: the mean of our three readers says some .24 there, and the net of stage 2 has never been told less |
| `NAME.pen` | the same | the same strokes before wear: what the scribe wrote. The teaching ink nets need this one, for a letter that has faded is still a letter |
| `NAME.txt` | text | `um 18.724`, `n H W`, `hand NAME`, `like SCROLL`, `text SOURCE`, `seed N`, one a line; also `wear`, `grain`, `net`, and a first line that says it is made up |
| `NAME.letters` | tab table | which letter stands where: its number, the letter in Unicode and Beta Code, place in the text, column, row, place in the row, box x0 y0 x1 y1 in pixels of the strip, form. Boxes are of the whole stroke, worn or not |

- **Row 0 is the upper edge. Column 0 is the left end of the strip as one reads it**, which is the roll's *outer* end: a book begins outside. A scroll file counts u from the *inner* end, so column c lies at u = L - (c + .5) 18.724 um. Which way is up depends on the roll's hand, or the book comes out as its mirror image: with hand +1 row r lies at v = V - (r + .5) 18.724 um, with hand -1 at v = (r + .5) 18.724 um (less the bare papyrus above the strip). `src/rollink.c` turns this round, and nothing else does. Its test (in `tests/rollvol.sh`) asks by geometry alone what a reader at the middle of a spiral sees; the one through a crushed roll is still to come.
- **The written face is recto,** towards the core: w = -.5.

**A flat sheet** (stage 2) is a bank as `flat2d pack` of SuperOptimizer/max writes it: windows of 640 x 640 pixels of 9.362 um (two of the strip's pixels to a side), 32 layers, papyrus first, the written face at layer 16; the maps in it are the ink that was asked for. Made ones have `made` in their name. `sheet page NET STRIP OUT --style S --top MM --left MM --high MM --wide MM` draws any piece of a strip as one sheet without seams, OUT.made.raw (one such piece, of its own height and width) and OUT.made.txt.

**A box of a scroll with ink** (stage 4) has one array more: `ink.u8`, u8 [n/2], on the cells of the winding volume: 1 + 254 p of the pen's strokes where the cell lies in the ink's depth (`box.txt`: `ink NAME DEPTH_UM`), 1 elsewhere on papyrus and in air, 0 where the strip does not say. Written by `rollink STRIP ROLL.scr LIST` into boxes that were drawn with labels.

# Accepted when

- **roll:** no crossings; length and area of the sheet within .1 % of flat; T rises by 1 from a turn to the next; same seed, same bytes.
- **crush:** no crossings by `cross`, which shares no code with it; area within 2 %, no edge over 5 % longer; T, u, v untouched; forces at rest.
- **render:** a perfect spiral's labels equal the formula's; 9.6 um labels equal 2.4 um ones averaged (.02 turns); a box cut from a larger one is the same bytes; one box of 256^3 at 9.6 um in under a second on a 5090.
- **paint:** sheet middles within a quarter of the sheet's thickness of the simple render's, tested on every box; two neighbouring boxes agree where they overlap.
- **cube:** trained on synthetic boxes only; the loader refuses anything that has no `scroll` line of ours.
- **All:** the turn cannot be guessed from grey values; nothing of the reserved thirds or of PHerc0332 went into anything but the last test.
