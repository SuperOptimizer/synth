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
