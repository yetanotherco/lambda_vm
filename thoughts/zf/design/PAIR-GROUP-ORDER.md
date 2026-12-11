# Pair owner group order: STOP at step 2 (12-11)

**Verdict: STOP by the plan's step-2 gate.** No admissible adjacent exchange projects 1.5 ms/M. The best is about 0.6 ms/M (MODEL), and even an arbitrary order is bounded below about 0.7 ms/M. The binding gate is the overlap plan's **price of the next group's argue**, not the service order. No B arm was built and no A/B was run. Lane plan: `D-PAIR-SLOPE-astra.md` "One lab lane", row 1.

## Run

- Branch `zf/pair-group-order`. Base: `origin/zf/zc-compiled-all` with `origin/zf/gkr-round-kernels` merged (signed merge aaa55dfe7). One measurement commit on top, 4b72a1396: the phase-B stamps record the openings and next-columns parts of the plan, and `open_owner` prints one `owner-group-dump` line per slot. There is no behaviour change and no env word.
- Built on Oklahoma; cli sha256 cb2eb5f95fc7a299 was copied to `/root/zf/gorderbin/` on n20 and n24. Harness: `thoughts/zf/box/gorder.sh` (a variant of v031-final run_arm, resident worker, c3).
- Control run `ctl1` (n20:/root/zf/gorder/ctl1/0-A0) had a warm-up and then three blocks. READ: 26603912 (43.69 M) levels 4.050 / wall 4.179 s; 26605597 (74.94 M) 4.981 / 5.003 s; 25481021 (110.52 M) 6.599 / 6.625 s. All were pair attempts.
- Owner overlaps, READ as admitted transitions out of all transitions (44 / 75 / 110 M): C 5/7, 7/9, 8/14; W 4/5, 6/9, 9/13. There were zero refusals, zero store-promise refusals and no latch. Every serial transition was `planned_out` by the plan, not refused by the card.

## Transition dump (READ, ctl1; warm-up block omitted)

Attempt ids: 3c74e018 = 26603912 (44 M), 760ab6b1 = 26605597 (75 M), 3b1e4f69 = 25481021 (110 M). Times are in s and memory in GiB. `paid` is the opening time the driver waited for. `span` = end_b - start_b. `pout` = the plan kept the opening alone. Columns `need`, `free` and `open` are the plan's sum, the budget free, and this group's openings. `nup` = the next group's columns were already up beside the argue. `lane` = the zerocheck lane state.

```
== coordinator.log 3c74e018 n=8 ovl=5
 sl grp  cells(M) argue  enc+open  paid  span   ovl pout  need  free  open  ncols nup  sref lane
  0   6    457.2 0.133 0.050   0.050 0.201  0   1  19.52 17.54  3.25  0.00 1   0   Off
  1   7    482.3 0.146 0.076   0.003 0.223  1   0  14.76 17.32  3.25  0.00 1   0   Off
  2   8    485.4 0.073 0.066   0.013 0.144  1   0   8.02 20.19  3.27  0.00 1   0   Ran
  3   9     97.5 0.055 0.076   0.000 0.145  1   0   9.59 22.32  1.09  0.00 1   0   Ran
  4  10    199.2 0.077 0.046   0.046 0.123  0   1  24.07 19.06  1.75  0.00 1   0   Off
  5  11    535.6 0.217 0.140   0.000 0.387  1   0  15.52 18.48  3.27  0.00 1   0   Ran
  6  12    277.8 0.169 0.068   0.000 0.267  1   0   3.51 22.02  2.51  0.00 1   0   Off
  7  13     59.8 0.097 0.043   0.043 0.141  0   0   0.00  0.00  0.00  0.00 0   0   Off
== coordinator.log 760ab6b1 n=10 ovl=7
 sl grp  cells(M) argue  enc+open  paid  span   ovl pout  need  free  open  ncols nup  sref lane
  0  10    457.2 0.133 0.051   0.051 0.202  0   1  20.77 17.54  3.25  0.00 1   0   Off
  1  11    482.3 0.146 0.095   0.000 0.361  1   0  14.76 17.02  3.25  0.00 1   0   Off
  2  12    526.4 0.214 0.096   0.000 0.407  1   0  14.35 16.84  3.25  0.00 1   0   Off
  3  13    505.9 0.192 0.094   0.013 0.288  1   0  14.54 17.15  3.25  0.00 1   0   Off
  4  14    485.4 0.082 0.102   0.005 0.198  1   0  16.77 17.30  3.27  0.00 1   0   Ran
  5  15    485.4 0.098 0.099   0.000 0.256  1   0  15.52 17.93  3.27  0.00 1   0   Ran
  6  16    400.6 0.154 0.044   0.044 0.198  0   1  23.48 17.59  2.50  0.00 1   0   Off
  7  17    531.4 0.214 0.106   0.000 0.413  1   0  15.17 17.36  3.27  0.00 1   0   Ran
  8  18    431.1 0.199 0.084   0.000 0.304  1   0   4.26 20.84  3.26  0.00 1   0   Off
  9  19     65.1 0.105 0.043   0.043 0.147  0   0   0.00  0.00  0.00  0.00 0   0   Off
== coordinator.log 3b1e4f69 n=15 ovl=8
 sl grp  cells(M) argue  enc+open  paid  span   ovl pout  need  free  open  ncols nup  sref lane
  0  14    457.2 0.133 0.050   0.050 0.201  0   1  20.67 17.54  3.25  0.00 1   0   Off
  1  15    482.3 0.146 0.084   0.000 0.336  1   0  14.76 17.08  3.25  0.00 1   0   Off
  2  16    518.0 0.190 0.102   0.000 0.375  1   0  14.43 17.02  3.25  0.00 1   0   Off
  3  17    491.3 0.185 0.055   0.055 0.240  0   1  19.20 17.41  3.26  0.00 1   0   Off
  4  18    465.6 0.141 0.050   0.050 0.192  0   1  25.15 17.45  3.25  0.00 1   0   Off
  5  19    485.4 0.058 0.052   0.052 0.110  0   1  21.97 16.93  3.27  0.00 1   0   Ran
  6  20    534.8 0.206 0.096   0.000 0.382  1   0  13.86 17.02  3.25  0.00 1   0   Off
  7  21    474.5 0.176 0.076   0.005 0.252  1   0  11.75 17.38  3.25  0.00 1   0   Off
  8  22    485.4 0.072 0.052   0.052 0.128  0   1  19.27 17.30  3.27  0.00 1   0   Ran
  9  23    485.4 0.050 0.120   0.000 0.173  1   0  11.00 18.65  3.27  0.00 1   0   Ran
 10  24    304.1 0.123 0.041   0.041 0.164  0   1  24.56 18.56  2.50  0.00 1   0   Off
 11  25    497.3 0.151 0.110   0.000 0.445  1   0  16.71 16.91  3.27  0.00 1   0   Ran
 12  26    526.7 0.294 0.094   0.000 0.396  1   0   4.38 19.64  3.26  0.00 1   0   Off
 13  27    129.7 0.102 0.052   0.000 0.189  1   0   4.95 23.03  1.09  0.00 1   0   Off
 14  28     72.7 0.087 0.059   0.059 0.147  0   0   0.00  0.00  0.00  0.00 0   0   Off
== worker.log 3c74e018 n=6 ovl=4
 sl grp  cells(M) argue  enc+open  paid  span   ovl pout  need  free  open  ncols nup  sref lane
  0   0    485.4 0.050 0.058   0.059 0.112  0   1  19.43 17.81  3.27  0.00 1   0   Ran
  1   1    485.4 0.056 0.106   0.000 0.235  1   0  17.95 18.02  3.27  0.00 1   0   Ran
  2   2    457.2 0.179 0.084   0.007 0.264  1   0   9.25 18.75  3.25  0.00 1   0   Off
  3   3    388.4 0.077 0.126   0.000 0.218  1   0   9.83 20.00  2.52  0.00 1   0   Ran
  4   4    289.4 0.133 0.063   0.000 0.442  1   0  18.50 19.53  2.50  0.00 1   0   Off
  5   5    451.1 0.308 0.092   0.092 0.401  0   0   0.00  0.00  0.00  0.00 0   0   Deferred(Tail)
== worker.log 760ab6b1 n=10 ovl=6
 sl grp  cells(M) argue  enc+open  paid  span   ovl pout  need  free  open  ncols nup  sref lane
  0   0    485.4 0.049 0.054   0.054 0.106  0   1  23.80 17.81  3.27  0.00 1   0   Ran
  1   1    485.4 0.050 0.056   0.056 0.106  0   1  19.28 17.81  3.27  0.00 1   0   Deferred(Tail)
  2   2    485.4 0.050 0.101   0.006 0.153  1   0  14.99 17.81  3.27  0.00 1   0   Deferred(Memory)
  3   3    485.4 0.096 0.058   0.058 0.160  0   1  20.42 17.98  3.27  0.00 1   0   Deferred(Memory)
  4   4    463.5 0.143 0.106   0.000 0.342  1   0  13.62 17.83  3.25  0.00 1   0   Off
  5   5    505.4 0.198 0.082   0.007 0.281  1   0  11.75 18.39  3.25  0.00 1   0   Off
  6   6    388.4 0.075 0.087   0.039 0.171  1   0   7.26 21.37  2.52  0.00 1   0   Ran
  7   7    104.9 0.048 0.050   0.000 0.364  1   0  18.29 20.36  1.09  0.00 1   0   Off
  8   8    524.7 0.275 0.096   0.000 0.436  1   0   8.33 20.34  3.27  0.00 1   0   Deferred(Tail)
  9   9    106.7 0.160 0.052   0.052 0.213  0   0   0.00  0.00  0.00  0.00 0   0   Off
== worker.log 3b1e4f69 n=14 ovl=9
 sl grp  cells(M) argue  enc+open  paid  span   ovl pout  need  free  open  ncols nup  sref lane
  0   0    485.4 0.050 0.057   0.057 0.110  0   1  18.86 17.81  3.27  0.00 1   0   Ran
  1   1    485.4 0.049 0.057   0.057 0.107  0   1  18.86 17.81  3.27  0.00 1   0   Ran
  2   2    485.4 0.049 0.085   0.003 0.135  1   0  14.34 17.81  3.27  0.00 1   0   Deferred(Memory)
  3   3    485.4 0.083 0.081   0.005 0.167  1   0  14.34 17.81  3.27  0.00 1   0   Deferred(Memory)
  4   4    485.4 0.076 0.104   0.000 0.283  1   0  14.34 17.81  3.27  0.00 1   0   Deferred(Memory)
  5   5    485.4 0.201 0.102   0.006 0.305  1   0  15.39 17.81  3.27  0.00 1   0   Deferred(Memory)
  6   6    485.4 0.097 0.058   0.058 0.161  0   1  24.86 17.98  3.27  0.00 1   0   Deferred(Tail)
  7   7    463.5 0.147 0.111   0.000 0.350  1   0  14.52 17.87  3.25  0.00 1   0   Off
  8   8    499.1 0.202 0.093   0.000 0.406  1   0  15.22 17.71  3.25  0.00 1   0   Off
  9   9    485.4 0.203 0.096   0.000 0.301  1   0   4.27 20.70  3.27  0.00 1   0   Deferred(Memory)
 10  10     97.5 0.097 0.050   0.000 0.274  1   0  12.15 20.52  1.09  0.00 1   0   Deferred(Tail)
 11  11    510.1 0.176 0.084   0.084 0.261  0   1  21.36 17.33  3.25  0.00 1   0   Off
 12  12    525.5 0.346 0.111   0.000 0.488  1   0  11.77 19.77  3.27  0.00 1   0   Deferred(Tail)
 13  13    182.6 0.142 0.057   0.057 0.199  0   0   0.00  0.00  0.00  0.00 0   0   Off
```

## Step 2: pricing

**The plan is separable, and the model reproduces every observed decision.** The transition g -> n is admitted iff `X(g) + Y(n) <= budget`. Here `X(g)` = g's openings (the max of its revive and its prepared stack's revive) + the ledger held at the plan, excluding n's pre-uploaded columns + the 1 GiB margin. `Y(n)` = 1.25 x (n's phase-A commit growth + streamed-not-held) + n's columns (cells x 8). Each X and Y comes from the dump (`price.py`, INFERRED). Budget: C 25.13 and W 25.08 GiB. On all 8 owner-blocks, including the warm-up, the modelled admits equal the observed ones, transition by transition.

INFERRED X (as `group:X`) and Y (as `group:Y`) per owner-block:

```
    7:X8.3 8:X8.4 9:X8.5 10:X7.0 11:X8.1 12:X8.8 13:X6.4
    8:Y18.9 9:Y17.7 10:Y18.9 11:Y10.8 12:Y22.6 13:Y13.6 14:Y0.5
coord 3c74e018 groups 8 observed ovl 5 model ovl 5 improving swaps []
    6:X8.3 7:X8.4 8:X8.5 9:X3.4 10:X4.8 11:X8.9 12:X6.2
    7:Y18.9 8:Y14.1 9:Y4.5 10:Y9.0 11:Y25.3 12:Y13.3 13:Y0.4
coord 760ab6b1 groups 10 observed ovl 7 model ovl 7 improving swaps []
    10:X8.3 11:X8.4 12:X8.8 13:X8.6 14:X8.5 15:X8.5 16:X7.1 17:X8.8 18:X8.1
    11:Y20.1 12:Y14.4 13:Y13.9 14:Y13.9 15:Y16.1 16:Y14.2 17:Y23.9 18:Y14.1 19:Y0.5
coord 3b1e4f69 groups 15 observed ovl 8 model ovl 8 improving swaps [(9, '23', '24', 1)]
    14:X8.3 15:X8.4 16:X8.7 17:X8.5 18:X8.3 19:X8.5 20:X8.8 21:X8.4 22:X8.5 23:X8.5 24:X6.4 25:X8.6 26:X8.8 27:X3.7
    15:Y20.0 16:Y14.4 17:Y13.8 18:Y18.4 19:Y24.5 20:Y21.7 21:Y13.1 22:Y11.1 23:Y18.6 24:Y9.0 25:Y24.8 26:Y16.4 27:Y1.1 28:Y3.4
    0:X7.9 1:X7.9 2:X7.9 3:X7.7 4:X5.7 5:X7.8
    1:Y23.1 2:Y14.3 3:Y15.8 4:Y18.6 5:Y18.5 6:Y18.8
worke 3c74e018 groups 6 observed ovl 4 model ovl 4 improving swaps []
    0:X7.9 1:X7.9 2:X7.7 3:X6.5 4:X5.7
    1:Y18.8 2:Y17.1 3:Y7.9 4:Y8.5 5:Y18.4
worke 760ab6b1 groups 10 observed ovl 6 model ovl 6 improving swaps []
    0:X7.9 1:X7.9 2:X7.9 3:X7.9 4:X7.7 5:X8.1 6:X6.5 7:X2.9 8:X8.2
    1:Y23.1 2:Y18.6 3:Y14.3 4:Y19.6 5:Y13.1 6:Y10.4 7:Y4.5 8:Y20.1 9:Y4.9
worke 3b1e4f69 groups 14 observed ovl 9 model ovl 9 improving swaps [(10, '10', '11', 1), (11, '11', '12', 1)]
    0:X7.9 1:X7.9 2:X7.9 3:X7.9 4:X7.9 5:X7.9 6:X7.9 7:X7.7 8:X8.0 9:X7.9 10:X2.9 11:X8.1 12:X8.2
    1:Y18.2 2:Y18.2 3:Y13.7 4:Y13.7 5:Y13.7 6:Y14.7 7:Y24.0 8:Y14.0 9:Y14.6 10:Y0.7 11:Y13.9 12:Y21.0 13:Y8.9
```

The list after `improving swaps` gives each single adjacent swap (first and last slots fixed) that raises the modelled admit count, in the form (slot, a, b, +k).

- **Adjacent swaps (the lane's B arm), scored blocks:** 44 M none on C and W; 75 M none on C and W; 110 M C +1 (groups 23<->24; the new 24->23 edge fits with only 0.13 GiB to spare) and W +1 (10<->11 or 11<->12, which overlap, so take one).
- **Any order (bipartite-matching upper bound, first and last fixed, ignoring the path constraint):** C +1 / +0 / +2 and W +1 / +1 / +1 at 44 / 75 / 110 M.
- **Time per recovered transition.** A serial transition pays the opening alone (READ `paid` 0.041-0.059 s on the full-size groups). An admitted one pays the overlap's interference instead. At the plan's 0.035-0.040 s net per transition (MODEL), the large block's later last piece (C, 0.088 s ahead in the Astra note) advances about 0.035-0.04 s, and the other two blocks do not move. The fit over (43.69, 74.94, 110.52) M of (0, 0, -0.035..-0.040) s gives **-0.54 to -0.61 ms/M** (MODEL). With the any-order bound, (-0.04, 0, -0.08) s gives **-0.64 ms/M** (MODEL). Both are below the 1.5 ms/M gate.

**Which gate dominates: the argue price Y.** Groups whose Y is above about 17 GiB can follow only a small group (X 2.9-6.5). Every full-size predecessor has X 7.7-8.9. On C at 110 M the six refused next groups (15, 18, 19, 20, 23, 25) have Y 18.4-24.8. Their price comes from the phase-A commit growth x 1.25 (6.0-10.8 GiB of growth, of which about 6 GiB is streamed-not-held). Their **measured** argue windows (`argue_reserved - argue_base`, READ) are 8.29, 7.59, 7.57, 7.95, 5.12 and 8.14 GiB: among the smallest on that owner. Conversely, group 16 grows 2.4 GiB at commit but its argue window is 11.4 GiB. The commit-growth proxy does not track the argue footprint. The ledger peak over the whole owner phase B was 20.86 GiB on C and 22.75 GiB on W, against budgets of 25.13 and 25.08 GiB (READ).

**Next lever (not this lane's scope):** a better predictor of the argue's card footprint at plan time. MODEL upper bound: admit every serial transition, that is 6 on C and 4 on W at 110 M and 2 on C and 1 on W at 44 M, at 0.035 s each. The 110 M later piece advances about 0.21 s and 44 M about 0.05 s, about **-2.4 ms/M**. This is memory planning with OOM risk. FAILED-LEVERS 11-20 (F1) shows that an honest price is required and that refusals latch phase B serial. It needs its own design and a refusal-safe A/B.

## What changed / what is left

- Code: the measurement-only commit 4b72a1396 (stamps + dump). It can be dropped or kept; it adds no env word. `prover/src/env_words.rs` was not touched.
- Nothing to deploy. No B arm, A/B, byte-identity pass or verify pass was run, because the lane stopped at step 2 by its own gate.
