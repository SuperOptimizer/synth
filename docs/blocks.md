# Blocks shared by the three painters

`src/blocks.h` holds what the nets for ink (`ink2d.c`), flat sheets and volumes (`paint.c`) have in common: the residual block as they always had it, attention along rows, columns and depth, long strip convolutions, and settings for teaching. Its head says how to use it; `sh tests/blocks.sh` checks it.

New branches end in zeros: an old net gives the same answer, to the bit, until it is taught further. Their parameters' names begin with `x.` and go to the end of a net's file, so old files still load.

**Attention knows distances only, and only those it was taught.** A net taught on 24 cells and read on 48 had a loss of .69, against .03 with its reach held to 24. So `far` is the window taught at; a larger window then runs, and each place sees as far as it was taught to.

## Memory and time

One step of teaching (forward, back, optimiser), best of ten, RTX 5060 Ti 16 GB, on 1 January 2027 (`tests/blocks.sh bench`); another program used the card lightly, so times are good to some 20 %. 2D: a U-net like the ink net's, 64 to 256 channels; 3D: 24 layers deep, like the sheet painter's. Branches stand after each block of the two coarsest levels.

| net | window | batch | no branch | rows and columns | strips of 31 |
|---|---|---|---|---|---|
| 2D | 256 x 256 | 16 | 144 ms, 1.6 GB | 152 ms, 2.5 GB | 133 ms, 1.8 GB |
| 2D | 512 x 512 | 4 | 119 ms, 1.6 GB | 174 ms, 2.5 GB | 134 ms, 1.8 GB |
| 2D | 1,024 x 1,024 | 1 | 120 ms, 1.6 GB | 178 ms, 2.5 GB | 135 ms, 1.8 GB |
| 2D | 512 x 1,536 | 1 | 93 ms, 1.2 GB | 125 ms, 1.9 GB | 104 ms, 1.4 GB |
| 3D | 128 x 128 | 4 | 98 ms, 1.1 GB | 107 ms, 1.3 GB | 101 ms, 1.2 GB |
| 3D | 256 x 256 | 1 | 125 ms, 1.1 GB | 109 ms, 1.3 GB | 103 ms, 1.2 GB |
| 3D | 512 x 512 | 1 | 395 ms, 4.5 GB | 422 ms, 5.2 GB | 410 ms, 4.7 GB |

Parameters, their means and the optimiser's state take .12 to .35 GB more. Asking for bf16 attention changed nothing beyond the spread. Memory grows with the batch, so by this table, not by trial, a 16 GB card holds some 7 windows of 512 x 1,536 in 2D with attention or 2 of 24 x 512 x 512 in 3D, a 32 GB card twice that. No 1,024 window was tried in 3D; by the same rule it needs about 21 GB. Nothing had to be computed twice to save memory; where it must, nwc does it by itself (`nt_set_vram`).
