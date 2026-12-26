# Number formats

What may be stored or multiplied in fewer bits, for the winding net at 2.4 um (`bignet --cell 4`), the cube net and the painter. Everything here is off until it has passed the rule below.

nwc multiplies in bf16 by default and keeps the maps between layers, the weights and Adam's averages in f32 (*as it is*). What can be asked for on top:

- **`NWC_STORE_BF16=40`:** maps of 40 MB and more are kept in bf16. At 1024^3 the step takes 17.2 GB instead of 25.4, so a card of 24 GB does, or a batch of two on 48, or one more block at the fine end.
- **`NWC_ACT=fp8`** (e4m3 with a scale for every block of 32) and **`NWC_ACT=mx4`** (e2m1 likewise): the maps that convs read, and the products.

## The rule for bf16 maps in `bignet`, written on 25 December 2026, 23:12 UTC, before any run

**Data:** ten crushed rolls of 30 to 40 turns, 24 mm high (seeds 201 to 210), widened (`tools/spread.py`) and drawn frayed at 2.4 um, half of the boxes pressed (`tools/presslist.py`), two boxes of 1152^3 a roll, styles as `make.sh` draws them. Rolls 201 to 208 to train on, 209 and 210 to score on.

**Runs:** net and losses as on main (`--norms 5`, eps 1e-15), on an RTX 5060 Ti. Two arms, *as it is* and *bf16 maps*, with the same seed, first weights, windows and order. From random weights 3,000 steps at 256^3, batch 8; each arm goes on from its own net for 3,000 at 512^3, batch 1. Seeds 1, 2, 3: six runs. Then from the net of *as it is*, seed 1, both arms 2,000 steps at 1024^3, batch 1.

**bf16 maps pass if all of these hold:**

1. **Loss.** For each seed the difference (bf16 less as it is) of the turns' loss, mean of the last 1,000 steps at 512^3. The mean of the three differences is not over the standard deviation of the three values of *as it is*. The same for the whole loss. At 1024^3, one pair: the difference over the last 1,000 steps is not over that same deviation, taken as a share of the loss.
2. **Gradients.** At steps 500 and 2,000 of the first stage and 5,900 (near the end of the second), seed 1, on the next window: against a gradient with nothing rounded (`NWC_GEMM=f32 NWC_PREC=f32`) the cosine over all weights is at least .999, and the tensors under .99 hold at most 1 % of its squared length. Where *as it is* does not reach that itself, bf16 maps may be off by at most 1.5 times as much (1 - cosine).
3. **Scores.** `bignet check` at 512^3 on the four boxes of rolls 209 and 210: next sheets wrong, mean over the seeds, not over *as it is* by more than the deviation between its seeds; turns kept likewise.
4. **Nothing dies.** Of every weight tensor the share of its gradient under 1e-8 (`--watch`), mean over the last 1,000 steps of a stage: none that is over 5 % with bf16 maps, mean of the seeds, and under 1 % *as it is* in every seed. Left out: the biases of the answers (`p2.b` to `p5.b`, `out.b`): the loss sees differences only, a constant gets no gradient in any run. No loss that is not a number. (*Changed on 26 December, 00:10 UTC, still before any of these runs:* it compared single steps of one seed, but in two runs of this net in f32 such shares went up and down between 0 and 20 % within a few hundred steps.)

If the deviation between the seeds of *as it is* is over 10 % of the value, the runs were too noisy for that line: then two seeds more for both arms, once, and no further.
A pass means: may be switched on where memory is short. It is no claim that it learns better, and the word on real scrolls stays with the ladder.
