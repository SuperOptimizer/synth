# Who gives what to whom

One file type for scrolls, `NAME.scr` (`include/scroll.h`), and one for boxes. Change either only by a commit of its own that says so.

    roll   OUT.scr  --seed N [--like KIND] [--mm-high H --radius R ..]      a rolled scroll, not crushed
    crush  IN.scr OUT.scr --seed N [--loads ..]                              pressed; points move, thickness gives, T stays
    breakup IN.scr OUT.scr --seed N [--damage ..]                            cracks, holes, flakes, parted layers, fusing
    cross  IN.scr                                                            exact test: prints crossings, exit 1 if any
    render IN.scr OUTDIR --um 9.6|2.4 --org Z,Y,X --n NZ,NY,NX [--style FILE --seed N] [--labels 1]
    paint  SIMPLEDIR OUTDIR --style NAME --seed N                            the look of real CT on a simple render
    cube   train|tiles ..                                                    the unrolling net; `tiles` writes max's `wsm tiles` files

**A box** is a folder, arrays raw, C order z y x. A program may also hand it on in memory, same contents.

| file | type | |
|---|---|---|
| `box.txt` | text | `um U`, `org Z Y X` (mm), `n NZ NY NX`, `scroll NAME`, `seed N`, one a line |
| `ct.u8` | u8 [n] | the picture; 0: outside |
| `T.f32` | f32 [n/2] | the running turn, also in the gaps; NaN: no turn (outside the scroll, inside the core) |
| `ph.f32` | f32 [n/2] | the sheet coordinate: a whole number on a sheet's middle, one more on the next sheet outwards, constant along a sheet apart from the step at the winding's start line. T = ph + angle / 2 pi of the material. A net learns cos and sin of 2 pi ph and its differences |
| `uv.f32` | f32 [n/2][2] | place on the flat sheet, mm; NaN: no papyrus |
| `w.f32` | f32 [n/2] | depth in the sheet, -.5 recto .. .5 verso; NaN: no papyrus |
| `n.i8` | i8 [n/2][3] | the sheet's normal towards verso x 127, z y x; in the gaps the nearest sheet's |
| `m.u8` | u8 [n/2] | 1 papyrus, 2 touches the next sheet inwards, 4 outwards, 8 fused, 16 layers parted here, 32 crushed, 64 flake (no turn), 128 papyrus missing here |
| `see.u8` | u8 [n/2] | 0..255: how much contrast is left to tell this sheet from its neighbours at this resolution. 0: cannot be told |

n / 2: every even voxel's 2^3 cell, value at the cell's middle.

# Accepted when

- **roll:** no crossings; length and area of the sheet within .1 % of flat; T rises by 1 from a turn to the next; same seed, same bytes.
- **crush:** no crossings by `cross`, which shares no code with it; area within 2 %, no edge over 5 % longer; T, u, v untouched; forces at rest.
- **render:** a perfect spiral's labels equal the formula's; 9.6 um labels equal 2.4 um ones averaged (.02 turns); a box cut from a larger one is the same bytes; one box of 256^3 at 9.6 um in under a second on a 5090.
- **paint:** sheet middles within a quarter of the sheet's thickness of the simple render's, tested on every box; two neighbouring boxes agree where they overlap.
- **cube:** trained on synthetic boxes only; the loader refuses anything that has no `scroll` line of ours.
- **All:** the turn cannot be guessed from grey values; nothing of the reserved thirds or of PHerc0332 went into anything but the last test.
