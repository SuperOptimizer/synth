# Questions

What has to be known or solved before a net trained on synthetic scrolls alone can unwrap a real one. **Kind:** M measure on real scans, B build and see, D decide.
Nothing here is settled unless it says so.

## A. The goal

| | question | kind | how it gets settled |
|---|---|---|---|
| A1 | What counts as success? | D | **settled: it replaces WSM v3.** First on the ladder of real boxes, better than v3 by the ladder's own scores, beyond their errors; then PHerc0332 unrolled better than our best unroll made with v3, by fibres followed round and along the scroll and hand-followed sheets; then a look by people |
| A2 | What may touch real data? | D | **settled:** measuring, and the painter's training. The unrolling networks may not learn from real scrolls. Choosing between nets only on development boxes, never on PHerc0332 |
| A3 | Which real boxes are for development? | D | **fixed 24 December 2026:** PHerc0139, 1667, 0009B, 0814, 0841: docs/ladder.md |
| A4 | May a net learn the look from real CT? | D | **settled: yes,** a diffusion painter. It may not move a sheet, and is tested for that box by box |

## B. The sheet

| | question | kind | how it gets settled |
|---|---|---|---|
| B1 | How thick is a sheet, by scroll and within one? | M | **measured:** whole loose sheets 107 um in the middle (10 - 90 % of boxes: 62 - 193), turns 157 um apart (132 - 198), by the crosswise fibres of the two layers at 2.4 um, no net: docs/style-measured.md. .2 mm is too thick for all scrolls but one |
| B2 | How thick are the two layers, and what lies between them? | M | **measured:** one layer about 1.8 times the other (the direction turns at .36 of the thickness); single layers 71 um (32 - 171). What lies between them: air wherever they have parted, else no seam that stands out |
| B3 | How wide are strips and fibres, how do they overlap and wander? | M | flattened 2.4 um pieces of single sheets |
| B4 | How do glued joins look, how far apart are they? | M | published surfaces; the literature on papyrus making |
| B5 | How long and how high are real rolls? | M | the literature; published unwraps |

## C. Rolling and crushing

| | question | kind | how it gets settled |
|---|---|---|---|
| C1 | Can 20 million points in contact be simulated without sheets passing through each other? | B | **works so far:** 3.5 million points (69 turns, 84 mm high) crushed without a crossing by the exact test. Full size (22 million, 119 turns) is rolled and its crush begun, not finished: docs/runs-december.md |
| C2 | How stiff is papyrus, along and across, and when does it fold rather than bend? | M, B | bend radii and fold shapes on real scans; stiffness is chosen so that the simulated ones match |
| C3 | Was it soft (wet, hot) when it was crushed? | B | both ways, compared with real sections: soft gives round folds, brittle gives cracks |
| C4 | What pressed it, from where? | M | outlines and tilt by height of whole real scrolls; loads drawn at random over that range |
| C5 | Where do long leaning and flat stretches come from? | B | end-on pressing, and turns sliding along the axis; whichever gives real tilt maps |
| C6 | In what order do rolling, crushing, burning, breaking and fusing happen? | B | the order above first; changed if sections look wrong |
| C7 | Is .3 mm between points enough for tight folds? | B | the same small roll at .3, .15 and .08 mm; finer only where it bends hard |
| C8 | How do we know the shapes are real ones? | M | **measured:** the table of docs/style-measured.md; rolled, uncrushed scrolls bend a third to a half as much as real ones. Crushed ones (seed 7, 8 boxes): 1.7 a mm along the axis (real 2.0), .95 in the slice (real 2.0): still half as crumpled in the slice as real ones |

## D. Damage

| | question | kind | how it gets settled |
|---|---|---|---|
| D1 | How often do layers part, how far, over what length? | M | **measured:** of loose pieces at 2.4 um 27 % (7 - 77 % by box) are seen to be whole sheets; up to 7 in 10 are single layers. Half of all gaps along the normal are under 24 um. Over what length: not measured |
| D2 | What does a fused pair look like, and does 2.4 um show a seam that 9.6 um hides? | M | **measured** at four places of PHerc0139 in both scans: gaps over 12 um show at 9.36 um (80 %; over 16 um 96 %), under 8 um 93 % are gone. Pairs with no seam at 2.4 um either: a quarter of neighbouring ridges |
| D3 | How are cracks, holes, loose pieces and grit spread? | M | counts on whole slices |
| D4 | What is the right label where a sheet is gone, or loose and belongs to no turn? | D | missing: the turn is still defined; a loose flake: no turn |
| D5 | What should the net say where the CT holds no answer? | D | "cannot tell"; the renderer knows how much contrast is left at each place, and the loss asks for no more than that |

## E. Painting and the scanner

| | question | kind | how it gets settled |
|---|---|---|---|
| E1 | How fine must the material be for 2.4 um to look right? | B | cells and fibres drawn at 1.2 um or finer, averaged down; compared with coarser |
| E2 | What does the scanner do: blur, fringes, noise, rings, slow changes of grey, grey window? | M | **measured** for 47 scans or levels: docs/style-measured.md; as the renderer's dials: styles/ |
| E3 | Is 9.6 um from averaging the 2.4 um scan the same as a scan made at 9 um? | M | **measured: no.** On four places in both scans of PHerc0139 the 9.36 um scan is the averaged one times a curve: 1.3 - 1.4 at .125 cycles a voxel, half at .28, nothing over .4; its noise is twice as strong |
| E4 | Can a render and a real box be told apart? | B | **yes, easily:** AUC .999 simple, .992 painted by the trial net (docs/painter.md); people see it at once (below). A small classifier, and people. What it uses to tell them is the next thing to mend, geometry before texture |
| E5 | Can the net cheat, by reading the turn off some pattern of ours? | B | tests that try to guess the turn from grey values alone, and that find grids and seams |

## F. Style

| | question | kind | how it gets settled |
|---|---|---|---|
| F1 | Which figures make up a style? | B | those by which a simple test names a real scroll from a box |
| F2 | Can the dials be found by search? | B | first on a render whose dials are known |
| F3 | How far beyond the real ranges should training go? | B | two or three widths, by the canary |
| F4 | Does it work on a style never fitted? | B | several real scrolls are left out of all fitting |

## G. The networks

| | question | kind | how it gets settled |
|---|---|---|---|
| G1 | What does the net give out? | D | proposed: running turn number, its direction, sheet or air, how sure. Slice net: the turn from the core outwards; cube net: up to one unknown whole number |
| G2 | How does the slice net count 100 turns without slipping by one? | B | the hardest question for the nets. Losses on differences between places at every distance; tested on synthetic scrolls first, by turns off against distance |
| G3 | How far does each net really see? | B | measured, not taken from its design: how much the answer changes when far places are changed |
| G4 | Can it be one net for slabs and cubes? | B | two first; one if they learn the same from shared layers |
| G5 | How are the two joined? | B | the slice net gives whole numbers, the cube net the shape between them; a solve over both |
| G6 | 2.4 um as a teacher for 9.6 um, or 9.6 um straight from the exact labels? | B | both, small. With exact labels a teacher may bring little |
| G7 | How many scrolls, how different? | B | the canary with 1, 4, 16 and 64 |

## H. When the canary fails

In this order, each with its own test:

1. **Does it work on a synthetic scroll it has not seen?** If not, it is the net or the training.
2. **Does a synthetic box fitted to that very real box work?** If not, the place is hard, not strange.
3. **Do errors go with spacing, tilt, gaps, damage or grey style?** That names the stage to mend.
4. **Does a net trained on real scans do well on the synthetic box?** If it finds it much easier or harder than the real one, the box is not like it.

## Frayed papyrus (`render --fray 1`): what still looks wrong (25 December 2026)

Leaves, bends, pits and crumbled places (docs/design.md, "The papyrus itself") mend much of the list below; the switch is off by default. Beside PHerc1451 again, most telling first:

1. **Sheets do not come apart far enough where it is crowded.** Real ones lie as bundles of single strands with thin air between, rolled up or ending in the air; in airy places ours do so too, in packed ones they stay bands. Pieces part 8 times a mm, real ones 14 - 28, and thin stretches run on for 100 um, real ones 44 - 83.
2. **Sheets still run too parallel** (`coh` .97, real ones .56 - .91) and are too much of one stock side by side.
3. Whole pressed blocks are too few (`fused` .06 against .08 - .16).
4. Here and there a loose crumb with square ends.
5. At 2.4 um papyrus stands out from air by some 95 greys, in the raw scans by 56 - 82: that is the default style's, a fitted one mends it.
6. The outline and the lengthwise zigzag come from the crush and are as they were.

## What still looks wrong without it, by eye (25 December 2026)

A crushed and broken scroll of seed 7 (69 turns, about 27 x 36 mm across) beside PHerc1451, a real one of the same size, whole slices and boxes at 9 and 2.4 um. Greys, noise, blur and grit look alike. The rest does not, most telling first:

1. **Our sheets stay whole.** Real ones part into many thin leaves and single strands that cross the gaps, end and join others; ours run on as clean bands, their layers parted only here and there. At 2.4 um it shows most.
2. **Ours keep an even distance** and follow each other for centimetres; real ones wander, bunch and leave gaps of every size. Fused blocks of ours have straight, sudden ends; real ones fade in.
3. **Too few small crumples in the slice** (the figures above); our bends are wide and smooth, or one kink passed on through many turns.
4. **No crumbled places:** real boxes have stretches with no sheet to follow at all.
5. **The outline** is an oval with corners; real ones have deep dents and folded flanks.
6. Cracks are drawn as short, straight, dark cuts across a sheet, more regular than any seen in the real boxes.

The first is the one to mend first: a net that has only seen whole bands has never seen what most of a real slice is made of.
