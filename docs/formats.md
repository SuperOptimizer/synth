# Number formats

What may be stored or multiplied in fewer bits, for the winding net at 2.4 um (`bignet --cell 4`), the cube net and the painter. Everything here is off until it has passed the rule below. Passed: bf16 maps in `bignet`, and in the cube net's training, where they are now on. Failed: fp8 in the cube net's training. Not tried: fp8 in the painter's.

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

### Result, 26 December 2026: passed, every line

Each line gives *as it is*, then bf16 maps.

| line | 512^3, seeds 1, 2, 3 | allowed |
|---|---|---|
| 1. turns' loss | .853, .931, .809; with bf16 maps -.028, -.044, +.068 more, mean -.002 | .062 |
| 1. whole loss | 1.164, 1.253, 1.111; -.029, -.038, +.071 more, mean +.001 | .072 |
| 3. next sheets right | .686, .621, .604; .694, .668, .667 | .043 worse |
| 3. turns kept | .705, .596, .655; .717, .698, .713 | .055 worse |

- **1024^3** (one pair, last 1,000 steps): turns' loss 3.371 and 3.369, whole loss 3.668 and 3.666, -.06 % both; about 7.1 and 6.1 % were allowed.
- **Gradients** (line 2): cosine over all weights .9998 to .999997, no tensor of 191 under .99.
- **Nothing dies** (line 4): no tensor in any stage, and no loss that is not a number.
- **Time and memory** on the RTX 5060 Ti (16 GB): a step at 1024^3 1.07 s instead of 1.20, since 49 maps are computed again instead of 128 to fit the card; at 512^3 and 256^3 5 and 8 % less, read off one run each.

The better scores with bf16 maps are no finding: three seeds, and the losses do not differ.

The 1024^3 run with bf16 maps was killed at step 7,300, most likely because the machine's memory ran out under test programs of ours beside it. It went on from its file of step 7,000 and gave the same losses for the 300 steps it repeated, to the last digit; they are counted once here.

So `NWC_STORE_BF16=40` may be switched on for `bignet` where memory is short. It stays off by default.

*On an RTX 3090* (27 December, 512^3, batch 1, four rounds in turns) it also saves time: .084 s a step instead of .092, 1.72 GB instead of 2.53. From 5 MB on instead of 40 it is no faster.

## The rule for fp8 in the cube net and the painter, written on 26 December 2026, 01:38 UTC, before any run

**What is tried:** `NWC_ACT=fp8`, and the same with `NWC_ACT_SR=1` (gradients rounded up or down at random, so that they are right on average), against *as it is*. By speed on an RTX 5060 Ti: cube net 208 ms a step as it is, 147 in fp8; painter 435 and 296. 4 bits are not tried for training: after 100 steps the cube net's loss was 6.52 against 5.82 as it is (fp8 5.95).

**Runs:** three arms, seeds 1, 2, 3, the same windows and first weights for a seed.
- **Cube net:** `--side 192 --batch 2 --w 32 --bridge 1 --eps 1e-15`, 5,000 steps, on the 9.6 um boxes of the rolls above: 64 to train on, the 16 of rolls 209 and 210 to score on.
- **Painter:** `--patch 96 --batch 8 --lr 2e-4`, 3,000 steps, one real box a style from `data/painter.tsv`. For scoring it paints the 16 boxes of rolls 209 and 210, 8 steps, `--whole 1`.

**An fp8 arm passes for a net if all of these hold for it:**

1. **Loss.** Mean of the last 1,000 steps, difference to *as it is* by seed; the mean of the three differences not over the standard deviation of the three values of *as it is*. Cube net: the whole loss and the phase loss. Painter: the loss, and each of its four bands.
2. **Gradients**, from the weights of *as it is*, seed 1, half way and at the end, on 8 different windows, against f32 with nothing rounded. On each window the cosine over all weights is at least .99. The error of the mean gradient over the 8 windows is at most 10 % of that mean gradient's length, or at most 1.5 times what *as it is* has: errors that always point the same way stay while the windows' own noise averages out. (*Changed on 26 December, 01:53 UTC, before any run by this rule:* it asked that the error of the mean be at most half of a single window's, as if all rounding were chance. A trial of the scripts on nets of 20 to 60 steps showed that this cannot be asked: weights are rounded alike for every window, and *as it is* had .6 to 1.0 there itself.) By layer: the tensors with a cosine under .9 are named; they hold at most 1 % of the squared length.
3. **Scores.** Cube net: `cube check`, next sheets wrong and turns kept, mean over the seeds, worse than *as it is* by no more than the deviation between its seeds. Painter: `tools/paintcheck.py check`, as many boxes pass, less one at most, over all seeds.
4. **Nothing dies:** as line 4 above, for the cube net; no loss that is not a number.

If both arms pass, the faster one is taken; if neither, it is said so here and the net stays as it is. The same clause for noisy runs as above: two seeds more, once. A run in fp8 is also scored in fp8 and in bf16, for a net may lean on the rounding it was trained with; the better counts, both are given.

### Result, 26 December 2026: the cube net fails on its gradients, so it trains as it is

The gradient line failed in both fp8 arms, after which no pass was possible, so the runs were stopped there: seed 1 alone, and with random rounding not even that one trained. Lines 1 and 4 were not judged.

| line 2, by the 8 windows | half way | at the end | allowed |
|---|---|---|---|
| lowest cosine of a window, fp8 | **.9888** | .9957 | .99 |
| the same with random rounding | **.9890** | .9960 | .99 |
| error of the mean gradient, fp8 | .074 of its length | **.168** | .10 |
| the same with random rounding | .074 | **.166** | .10 |
| *as it is*: lowest cosine, error of the mean | over .9999, .003 | over .9999, .006 | |

- **Why it matters:** at the end a single window's error is .055 of its gradient's length and that of the mean .168. The windows' own differences average out, the rounding's error does not. Random rounding does not help, so the error does not come from how the gradients are rounded.
- **Scores of the one pair** (seed 1, 5,000 steps): next sheets right .875 as it is, .867 in fp8; turns kept .852 and .848; loss on the scored boxes 1.232 and 1.248. A little worse in all three, and one pair says no more than that.
- **What is given up:** .148 s a step instead of .238 on the RTX 5060 Ti, 38 % less.

The painter was not run in fp8: the three-seed test was called off as not worth its hours. It trains as it is.

## The rule for bf16 maps in the cube net, written on 27 December 2026, 06:21 UTC, before any run by it

**What is tried:** `NWC_STORE_BF16=5` (every map of 5 MB and more is kept in bf16) against *as it is*. The products are in bf16 in both.

**Known beforehand:** a step of .093 s instead of .111 on an RTX 4070 Ti Super and about a tenth less on an RTX 5080 Laptop, 2.7 GB of maps instead of 4.6. Three seeds of 400 steps on other boxes ended at a loss of 1.401, 1.311 and 1.218, against 1.421, 1.359 and 1.244 as it is. That is what made it worth a test; it counts for nothing below.

**Runs:** as for fp8 above: `--side 192 --batch 2 --w 32 --bridge 1 --eps 1e-15 --lr 4e-4`, 5,000 steps, seeds 1, 2, 3, the same windows and first weights for a seed, 64 boxes at 9.6 um of rolls 201 to 208 to train on, the 16 of rolls 209 and 210 to score on. The rolls and boxes are made again from their seeds, with today's programs, so they are not that test's bytes; both arms read the same ones. On an RTX 3090.

**It passes if lines 1 to 4 of the rule for fp8 hold for it**, unchanged:

1. **Loss**, the whole and the phase loss: mean of the last 1,000 steps, the mean of the three differences not over the standard deviation of the three values of *as it is*.
2. **Gradients** from the weights of *as it is*, seed 1, at steps 2,500 and 5,000, on 8 windows, against f32 with nothing rounded: cosine at least .99 on each; the error of the mean gradient at most 10 % of its length or 1.5 times that of *as it is*; tensors with a cosine under .9 hold at most 1 % of the squared length.
3. **Scores** by `cube check` on 64 windows: next sheets wrong and turns kept, mean over the seeds, worse by no more than the deviation between the seeds of *as it is*.
4. **Nothing dies**, read off what `cube train` prints at its saves (`dead`, the share of a level's weights with a gradient under 1e-7; the rule above says 1e-8, which this program does not print): at steps 4,500 and 5,000, mean of the seeds, no level over 5 % that is under 1 % *as it is* in every seed; no loss that is not a number.

The clause for noisy runs as above: two seeds more, once. If it passes, `cube train` does it by default. The painter and the critic stay as they are.

### Result, 27 December 2026: passed with five seeds, so `cube train` does it by default

After three seeds every line passed, but the runs *as it is* lay 22 % apart in the loss, so the clause asked for two more. With five they lie 23 % apart: today's rolls, pressed with room between their sheets, are harder than those of the fp8 test, and at step 5,000 some seeds have begun to count turns well and others have not.

| line | *as it is*, seeds 1 to 5 | bf16 maps | mean difference | allowed |
|---|---|---|---|---|
| 1. whole loss | 2.522, 1.621, 2.225, 1.538, 2.556 | 2.343, 1.530, 2.498, 1.712, 2.252 | -.025 | .486 |
| 1. phase loss | 2.105, 1.223, 1.808, 1.148, 2.136 | 1.926, 1.139, 2.072, 1.318, 1.836 | -.026 | .473 |
| 3. next sheets right | .587, .699, .595, .827, .460 | .565, .711, .506, .703, .523 | .032 worse | .138 worse |
| 3. turns kept | .534, .674, .563, .756, .473 | .513, .689, .502, .706, .508 | .016 worse | .114 worse |

- **Gradients** (line 2): cosine .9997 to 1.0000 on all 16 windows, as for *as it is*; the error of the mean gradient .017 of its length half way and .007 at the end (*as it is* .018 and .011); what lies under a cosine of .9 holds nothing of the length.
- **Nothing dies** (line 4): no level.
- **Time and memory:** .106 s a step instead of .121 on an RTX 3090 at 300 W, .130 instead of .159 on one held at 240 W; 2.7 GB of maps instead of 4.6.

**How much that proves.** The gradients are the strong part: they are as near to exact ones as before. The scores are the weak part: seeds differ so much that five pairs would not show a loss of under some .1 in next sheets right. Of the five pairs two came out better and three worse, .032 worse in the mean, with an error of .034. If a longer training ever hangs behind, `NWC_STORE_BF16=0` gives the old step, to the last digit of the losses it prints.
