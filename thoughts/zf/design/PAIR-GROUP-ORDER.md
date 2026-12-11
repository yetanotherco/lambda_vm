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

---

# Second PoC (lead's go, 12-11): the argue price, then B' = the one-card overlap policy on the owners

## Step A: a code-derived argue price. STOPPED (the formula route)

- **Correction to the first report.** `argue_reserved - argue_base` is the whole argue WINDOW. It contains the argue itself, the next group's column upload beside it (cells x 8, about 3.6 GiB for a full group) and, when the transition is overlapped, the previous group's openings. Group 16 on C at 110 M (11.4 GiB) was overlapped: about 3.7 GiB of upload plus about 3.3 GiB of group 15's openings leaves about 4.5 GiB of argue. It is not a case where the proxy is too low. The bare argue of the refused groups is about 1.5-4.7 GiB, against a priced 15-21 GiB (INFERRED).
- **Why a fixed formula is the wrong tool (VERIFIED in code).** The phase-B argue is elastic. Each GKR bin reads the ledger before it builds (`bin_cannot_carry`, `batched_tree_attempt` with hand-back and trims, `crypto/stark/src/multilinear_table/batched.rs` around 2100-2140). The sumcheck, gkr, columns, card_rows and fill reservations fall to the host on refusal and are counted (`math_cuda::device::DEVICE_FALLBACKS`, 12 sites). Its eager demand therefore grows to what is free. A formula for "what it allocates" is either the eager maximum (about as large as today's price, admitting nothing) or a statistic. Under the lead's rule that is a stop. No per-site formula was completed: there are about 20 reservation sites with adaptive lifetimes.

## Why the pair refuses what one card admits

VERIFIED in code: **one card does not price the overlap at all.** A card build's one-card base runs `PhaseBOverlap::Pinned` (`prover/src/block_whir.rs:884`, `PHASE_B_OVERLAP_DEFAULT`). Every transition overlaps, and the first real ledger refusal latches the rest of phase B serial (`latched` in `multilinear_block.rs`). The pair owners go through `BlockCommitted::open_replica_groups` (`crypto/stark/src/multilinear_block/replica.rs:314`), which runs overlap Off with `with_phase_b_overlap_planned(true)`. Nothing the owner holds on the card after Bind explains the difference: both regimes have the same 25.13 GiB budget, the same joint runs "committed to be retired" and no prepared revive (`revive=0` on every pair group), and an owner holds fewer groups.

**History.** The planned mode entered the replica path with "an owner's groups as one block" (8d842de8f / 4b3112eca, 11-30, a Codex lane, squashed into #1014). Its design row (`gap3/D-CLUSTER-HEAD.md` item 4) set the MECHANISM target as "overlapped transitions = groups - 1, refusals 0". No failure of the replica path is recorded in FAILED-LEVERS, the PLAN archive or the cluster notes. The planned mode is the one the W-LFM levels use when a PREPARED stack is retired. There a real refusal is recorded: `prover/src/lfm/wlfm.rs:3730`, "the argue and the opening held 23.9 of 25.09 GiB and the revive's encode was refused". The pair base has no retired prepared stack, so that condition does not arise on the owners. It is the same as the one-card base, which runs Pinned.

## B' arm

Commit 479a578a8. The measurement-only word `LAMBDA_VM_PAIR_OWNER_OVERLAP=onecard` (registered in `prover/src/env_words.rs`; **delete after the A/B**) makes `open_owner` pass `PhaseBOverlap::Pinned` to `open_replica_groups` in place of the planned overlap. The default is unchanged. Every guard stays: the ledger promises, the refusal latch, the loud unpromised `take_turn`, the argue's hand-back and host fallbacks. `open_owner` now prints `owner-guards` (deltas of argue device fallbacks, GKR tree refusals, hand-backs, trims, opening host fallbacks, room-turn refusals, and the groups run serial after a latch) and each argue's card window in the dump. Binary cli sha256 925dfe74175ecb2a (Oklahoma build, the same file on n20 and n24).

### Trio (trio1: A-B-B-A then B-A-A-B, n20 C + n24 W, c3, warm-up dropped)

Columns per arm and block: `wall` and `levels` are the file wall. `Cspan`/`Wspan` are each owner's base-openings span. `crit` is the post-Bind critical span: max over owners of leaf-prove-end minus that owner's base-openings-start (network-free; the MECHANISM metric, not the wall). `Covl`/`Wovl` are admitted transitions. `Cpeak`/`Wpeak` are the ledger peaks in GiB. `maxWread` is C's longest wait on a W frame. Guards were 0 on every row.

```
arm     blk       wall   levels  Cspan  Wspan  crit(postBind) Covl  Wovl  Cpeak Wpeak  maxWread
1-A1    26603912 4.059 4.034  1.140  0.956  1.637        6/7  4/5  18.22 17.52  1.08
1-A1    26605597 5.350 5.330  1.723  1.439  2.408        6/9  7/9  18.90 18.72  1.56
1-A1    25481021 6.861 6.838  2.476  2.249  3.341        9/14  6/13  19.43 21.19  2.41
2-B1    26603912 4.061 4.037  1.076  0.900  1.569        7/7  5/5  18.33 16.98  1.03
2-B1    26605597 7.870 7.851  1.613  1.349  2.311        9/9  9/9  19.30 20.99  1.51
2-B1    25481021 8.714 8.690  2.278  1.779  3.151        14/14  13/13  19.43 21.19  2.12
3-B2    26603912 5.114 5.091  1.078  0.888  1.589        7/7  5/5  18.33 19.57  1.01
3-B2    26605597 5.728 5.709  1.625  1.346  2.320        9/9  9/9  19.30 18.72  1.46
3-B2    25481021 7.515 7.491  2.276  1.970  3.152        14/14  13/13  19.43 21.19  2.11
4-A2    26603912 4.675 4.651  1.128  0.966  1.629        6/7  4/5  18.22 17.31  1.15
4-A2    26605597 5.629 5.610  1.821  1.451  2.506        3/9  7/9  18.90 20.99  1.58
4-A2    25481021 7.874 7.850  2.501  2.001  3.385        8/14  9/13  19.43 21.19  2.14
5-B3    26603912 4.958 4.935  1.057  0.913  1.551        7/7  5/5  18.33 17.52  1.03
5-B3    26605597 6.322 6.303  1.650  1.332  2.338        9/9  9/9  19.30 18.72  1.45
5-B3    25481021 7.438 7.413  2.254  1.895  3.133        14/14  13/13  19.43 21.19  2.08
6-A3    26603912 4.951 4.927  1.132  0.970  1.625        6/7  4/5  18.22 17.52  1.09
6-A3    26605597 5.651 5.627  1.763  1.449  2.470        6/9  7/9  19.10 21.25  1.57
6-A3    25481021 7.147 7.123  2.515  1.983  3.398        8/14  9/13  19.43 21.19  2.12
7-A4    26603912 4.704 4.680  1.139  0.960  1.643        5/7  4/5  14.77 17.52  1.08
7-A4    26605597 6.271 6.252  1.774  1.433  2.473        5/9  7/9  19.10 21.25  1.54
7-A4    25481021 7.673 7.650  2.499  1.984  3.371        9/14  9/13  19.43 21.19  2.12
8-B4    26603912 4.429 4.405  1.069  0.934  1.568        7/7  5/5  18.22 17.52  1.05
8-B4    26605597 5.283 5.264  1.636  1.329  2.332        9/9  9/9  19.30 21.25  1.44
8-B4    25481021 8.096 8.071  2.263  1.893  3.128        14/14  13/13  19.43 21.19  2.09
max peak C/W GiB vs budget: 19.43090945482254 21.253781035542488 25.133642576634884 25.081982418894768
wall  median B-A per block: 26603912:+0.004 26605597:+0.385 25481021:+0.396  slope +5.73 ms/M
lv    median B-A per block: 26603912:+0.005 26605597:+0.388 25481021:+0.394  slope +5.71 ms/M
crit  median B-A per block: 26603912:-0.064 26605597:-0.145 25481021:-0.236  slope -2.57 ms/M
cB    median B-A per block: 26603912:-0.063 26605597:-0.138 25481021:-0.230  slope -2.50 ms/M
wB    median B-A per block: 26603912:-0.057 26605597:-0.105 25481021:-0.098  slope -0.60 ms/M
order1 cL  : 26603912:-0.054 26605597:-0.141 25481021:-0.212 slope -2.36 ms/M
order2 cL  : 26603912:-0.074 26605597:-0.136 25481021:-0.254 slope -2.70 ms/M
order1 wL  : 26603912:-0.064 26605597:-0.103 25481021:-0.153 slope -1.33 ms/M
order2 wL  : 26603912:-0.039 26605597:-0.110 25481021:-0.042 slope -0.00 ms/M
order1 crit: 26603912:-0.054 26605597:-0.141 25481021:-0.212 slope -2.36 ms/M
order2 crit: 26603912:-0.074 26605597:-0.136 25481021:-0.254 slope -2.70 ms/M
order1 wall: 26603912:+0.221 26605597:+1.309 25481021:+0.747 slope +7.33 ms/M
order2 wall: 26603912:-0.134 26605597:-0.159 25481021:+0.357 slope +7.51 ms/M
```

The last W leaf piece's flight (W write-end to C read, unix_ms; the clocks are not synchronised but the offset is small) and C's leaf end minus W's:

```
1-A1 flight   563ms  Cleaf-Wleaf  +146ms | flight   652ms  Cleaf-Wleaf  +261ms | flight   680ms  Cleaf-Wleaf  +118ms
2-B1 flight   560ms  Cleaf-Wleaf  +129ms | flight  3407ms  Cleaf-Wleaf  +270ms | flight  2004ms  Cleaf-Wleaf  +214ms
3-B2 flight  1359ms  Cleaf-Wleaf  +169ms | flight   997ms  Cleaf-Wleaf  +270ms | flight  1482ms  Cleaf-Wleaf  +232ms
4-A2 flight   936ms  Cleaf-Wleaf  +133ms | flight   919ms  Cleaf-Wleaf  +356ms | flight  1757ms  Cleaf-Wleaf  +428ms
5-B3 flight  1334ms  Cleaf-Wleaf  +106ms | flight  1507ms  Cleaf-Wleaf  +301ms | flight  1387ms  Cleaf-Wleaf  +243ms
6-A3 flight  1046ms  Cleaf-Wleaf  +122ms | flight   887ms  Cleaf-Wleaf  +311ms | flight  1146ms  Cleaf-Wleaf  +473ms
7-A4 flight   999ms  Cleaf-Wleaf  +159ms | flight  1433ms  Cleaf-Wleaf  +344ms | flight  1472ms  Cleaf-Wleaf  +432ms
8-B4 flight   763ms  Cleaf-Wleaf  +102ms | flight   763ms  Cleaf-Wleaf  +302ms | flight  1976ms  Cleaf-Wleaf  +229ms
```

**Reading.** The post-Bind span gives -0.064 / -0.145 / -0.236 s, slope **-2.57 ms/M**, -2.36 in order 1 and -2.70 in order 2, every block negative in both. The raw wall is dominated by the n24->n20 link: the flights are 0.56-3.4 s here, against 0.39-0.43 s in the morning control and 0.11-0.20 s in the older pair-c3-a. The link checker read n24->n20 at 4 MB/s (4.86-5.53 s for 20 MB) against about 40 MB/s in the morning. Raw-wall B-A is +0.004 / +0.385 / +0.396 s, noise from the link.

**Byte identity (det1, LAMBDA_VM_DETERMINISTIC_GRIND=1 LAMBDA_VM_FIXED_TRACE_HASH=1).** For all 4 blocks (warm-up plus trio) the A and B proofs have identical sha256: b98a0868a949d1ff, 95e14b1c2902f8de, 9c957feaf4bb0e73, 5db6f1efa795cc49. Verification with stock `/root/zf/stage-v031/cli-cpu`: 32/32 (trio1), 8/8 (det1).

### Wide series (wide2: 48 recent blocks + 26603901 + 26427147, one arm each, n20 C + n24 W)

```
blocks 50 modes {'pair', 'alone'}
1-A1 wall: slope 34.37 ms/M intercept 4.207 s (n=50)
2-B1 wall: slope 46.08 ms/M intercept 3.360 s (n=50)
B-A wall: slope +11.70 ms/M, mean -0.110 s, slower>0.05: 26, >0.03: 27 of 50
1-A1 crit: slope 22.72 ms/M intercept 0.688 s (n=48)
2-B1 crit: slope 21.37 ms/M intercept 0.674 s (n=48)
B-A crit: slope -1.35 ms/M, mean -0.102 s, slower>0.05: 0, >0.03: 0 of 48
1-A1 guards C/W nonzero: 0 0 refusals: 0 peak C/W max GiB: 20.3 21.91 budget 25.13 25.08 overlaps C/W: 299 / 414 248 / 348 flight median 1.529
2-B1 guards C/W nonzero: 0 0 refusals: 0 peak C/W max GiB: 20.3 21.91 budget 25.13 25.08 overlaps C/W: 414 / 414 348 / 348 flight median 1.574
per block: blk cyc wallA wallB dWall critA critB dCrit flightA flightB
26605623    9.7 2.623 2.592 -0.031 0.000 0.000 +0.000 0.00 0.00
26605629   12.2 2.856 2.897 +0.041 0.000 0.000 +0.000 0.00 0.00
26605620   16.8 4.372 4.096 -0.276 1.077 1.012 -0.065 1.23 0.83
26605611   32.5 5.854 4.188 -1.666 1.459 1.445 -0.015 1.58 0.72
26605583   34.3 4.460 4.644 +0.184 1.417 1.375 -0.042 0.65 0.77
26605593   35.2 4.736 4.700 -0.036 1.402 1.319 -0.083 1.03 1.06
26605596   37.1 4.137 5.749 +1.612 1.334 1.316 -0.018 0.63 1.43
26605610   37.2 7.738 4.663 -3.075 1.405 1.333 -0.073 2.55 0.83
26605618   38.4 5.907 6.917 +1.010 1.496 1.444 -0.053 1.46 3.10
26605600   38.7 5.713 4.922 -0.791 1.445 1.366 -0.079 1.32 1.08
26605605   42.0 5.531 5.302 -0.229 1.592 1.499 -0.093 1.53 1.23
26605590   43.0 5.895 5.373 -0.522 1.602 1.504 -0.098 1.92 1.17
26605586   44.3 4.804 4.290 -0.514 1.351 1.345 -0.005 1.64 0.79
26605601   46.9 5.106 5.197 +0.091 1.657 1.578 -0.079 1.01 1.38
26605612   48.0 6.245 5.990 -0.255 1.757 1.691 -0.066 2.05 1.96
26605587   48.9 6.255 6.521 +0.266 1.963 1.825 -0.139 1.44 1.93
26605615   49.8 4.837 5.855 +1.018 1.689 1.605 -0.084 0.88 2.15
26605622   50.2 5.362 6.131 +0.769 1.670 1.626 -0.045 1.33 2.37
26605598   50.4 6.182 5.453 -0.729 1.733 1.635 -0.097 1.22 1.15
26605616   50.5 4.377 5.432 +1.055 1.646 1.582 -0.064 0.55 1.16
26605626   51.0 4.876 5.074 +0.198 1.848 1.736 -0.112 0.97 1.30
26605608   54.5 7.342 5.307 -2.035 1.985 1.892 -0.094 2.15 0.81
26605619   55.8 15.446 6.969 -8.477 1.966 1.890 -0.075 10.87 1.89
26605606   55.8 5.808 5.091 -0.717 2.121 2.044 -0.076 1.31 1.01
26605607   56.1 7.030 5.176 -1.854 2.017 1.917 -0.100 2.12 0.82
26605604   56.8 5.131 5.418 +0.287 2.119 2.045 -0.074 1.01 1.07
26605627   58.1 5.929 6.340 +0.411 2.068 1.975 -0.094 1.52 1.76
26605599   58.2 6.592 5.725 -0.867 2.022 1.952 -0.070 2.28 1.44
26605609   58.6 6.726 6.252 -0.474 2.199 2.107 -0.093 1.54 1.74
26605614   59.8 5.845 5.388 -0.457 2.133 2.044 -0.089 1.18 0.96
26605625   62.2 5.376 6.147 +0.771 2.221 2.122 -0.099 1.05 1.53
26605595   63.1 5.991 6.241 +0.250 2.177 2.095 -0.083 1.23 1.69
26605621   67.2 7.350 7.088 -0.262 2.323 2.176 -0.147 2.19 1.98
26605603   70.1 6.312 7.225 +0.913 2.270 2.171 -0.099 1.43 2.56
26605589   70.4 7.395 6.965 -0.430 2.182 2.113 -0.069 2.25 1.79
26605624   70.4 5.633 7.417 +1.784 2.561 2.396 -0.165 1.12 2.64
26605628   70.5 7.179 8.588 +1.409 2.316 2.192 -0.124 2.34 3.48
26605613   72.9 7.434 7.825 +0.391 2.387 2.321 -0.066 2.02 2.13
26605597   74.9 6.531 6.750 +0.219 2.419 2.268 -0.151 1.69 1.57
26605617   76.4 6.269 7.680 +1.411 2.454 2.286 -0.168 1.52 2.42
26605630   79.2 8.501 8.668 +0.167 2.571 2.421 -0.150 2.28 3.07
26605602   86.7 7.149 7.515 +0.366 2.775 2.656 -0.119 1.65 1.96
26605594   98.0 7.543 8.066 +0.523 3.025 2.872 -0.154 2.02 1.70
26605588  104.5 7.585 7.557 -0.028 3.262 3.100 -0.162 2.07 1.87
26427147  106.8 8.977 9.247 +0.270 3.208 3.048 -0.160 2.46 2.97
26605592  109.1 7.468 6.557 -0.911 3.159 3.020 -0.139 1.70 1.07
26605591  119.6 8.521 7.781 -0.740 3.462 3.293 -0.170 1.83 1.45
26603901  120.9 7.613 9.320 +1.707 3.718 3.532 -0.186 1.66 2.68
26605585  128.7 7.066 8.228 +1.162 3.656 3.445 -0.210 1.15 2.10
26605584  166.0 8.937 10.551 +1.614 3.762 3.555 -0.207 1.61 3.33
```

The `crit` columns are 0 for the 2 blocks that ran `alone`. Safety: every guard is 0 on every block, both owners and both arms, and refusals are 0. The max ledger peak is the same in both arms: C 20.30 / W 21.91 GiB against budgets of 25.13 / 25.08 GiB, at least 3.17 GiB under. 102/102 proofs verify. Mechanism: B admits every transition (C 414/414, W 348/348, against A's 299 and 248). The post-Bind span drops on 48 of 48 pair blocks (mean -0.102 s, fitted slope -1.35 ms/M). The raw wall is link-dominated (flight median 1.5 s, up to 10.9 s).

### Raw-wall trio with n21 as the worker (n21-trio2)

The n24 link stayed at 4 MB/s n24->n20 for more than 30 min. n21 (RTX 5090 at 400 W, the old pair worker, existing tunnel 127.0.0.1:45123) read 70 / 72 MB/s on the link checker. Topology: topology24 re-pointed to :45123 with the same token (`/root/zf/pocpair/topology21g` on n20 and n21). Harness: `thoughts/zf/box/gorder21.sh`. The order was A-B-B-A then B-A-A-B on 26603912 / 26605597 / 25481021 after the warm-up, the same binary as before. 32/32 proofs verify with stock cli-cpu.

```
arm     blk       wall   levels  Cspan  Wspan  crit(postBind) Covl  Wovl  Cpeak Wpeak  maxWread
1-A1    26603912 3.487 3.464  1.125  1.018  1.634        6/7  5/5  18.22 19.57  1.14
1-A1    26605597 5.097 5.078  1.809  1.444  2.496        3/9  7/9  18.90 20.99  1.55
1-A1    25481021 6.353 6.329  2.496  2.148  3.361        9/14  9/13  19.43 21.19  2.29
2-B1    26603912 3.489 3.465  1.068  0.902  1.596        7/7  5/5  18.33 16.98  1.02
2-B1    26605597 4.921 4.902  1.622  1.345  2.308        9/9  9/9  19.22 21.25  1.46
2-B1    25481021 6.435 6.310  2.271  1.961  3.134        14/14  13/13  19.43 21.19  2.11
3-B2    26603912 3.570 3.546  1.077  0.902  1.571        7/7  5/5  18.33 19.57  1.02
3-B2    26605597 4.880 4.861  1.590  1.340  2.282        9/9  9/9  19.22 21.25  1.45
3-B2    25481021 6.187 6.163  2.271  1.976  3.160        14/14  13/13  19.43 21.19  2.12
4-A2    26603912 3.569 3.545  1.137  0.948  1.647        6/7  5/5  18.22 19.57  1.06
4-A2    26605597 4.968 4.948  1.757  1.453  2.458        5/9  7/9  19.22 18.72  1.56
4-A2    25481021 6.440 6.415  2.489  2.105  3.367        9/14  9/13  19.43 21.19  2.25
5-B3    26603912 3.468 3.443  1.069  0.898  1.567        7/7  5/5  18.33 19.57  1.01
5-B3    26605597 4.866 4.846  1.643  1.336  2.344        9/9  9/9  19.30 18.72  1.44
5-B3    25481021 6.283 6.259  2.259  1.922  3.138        14/14  13/13  19.43 21.19  2.05
6-A3    26603912 3.750 3.726  1.146  0.957  1.658        6/7  4/5  18.22 19.57  1.08
6-A3    26605597 4.965 4.935  1.720  1.478  2.412        7/9  7/9  19.10 18.72  1.58
6-A3    25481021 6.441 6.418  2.491  2.182  3.374        9/14  9/13  19.43 21.19  2.34
7-A4    26603912 3.615 3.591  1.146  0.955  1.653        6/7  4/5  18.22 19.57  1.07
7-A4    26605597 5.000 4.980  1.745  1.476  2.435        5/9  6/9  18.90 20.99  1.59
7-A4    25481021 6.531 6.507  2.552  2.116  3.418        8/14  9/13  19.43 20.99  2.25
8-B4    26603912 3.503 3.485  1.078  0.917  1.572        7/7  5/5  18.22 19.57  1.03
8-B4    26605597 5.717 5.697  1.593  1.345  2.276        9/9  9/9  19.30 18.72  1.46
8-B4    25481021 6.228 6.204  2.266  1.966  3.134        14/14  13/13  19.43 21.19  2.12
max peak C/W GiB vs budget: 19.43090945482254 21.253781035542488 25.133642576634884 25.158056639134884
wall  median B-A per block: 26603912:-0.096 26605597:-0.083 25481021:-0.185  slope -1.37 ms/M
lv    median B-A per block: 26603912:-0.093 26605597:-0.083 25481021:-0.185  slope -1.41 ms/M
crit  median B-A per block: 26603912:-0.078 26605597:-0.152 25481021:-0.234  slope -2.33 ms/M
cB    median B-A per block: 26603912:-0.068 26605597:-0.144 25481021:-0.225  slope -2.34 ms/M
wB    median B-A per block: 26603912:-0.054 26605597:-0.122 25481021:-0.169  slope -1.70 ms/M
order1 cL  : 26603912:-0.057 26605597:-0.182 25481021:-0.217 slope -2.36 ms/M
order2 cL  : 26603912:-0.086 26605597:-0.114 25481021:-0.260 slope -2.63 ms/M
order1 wL  : 26603912:-0.094 26605597:-0.102 25481021:-0.170 slope -1.15 ms/M
order2 wL  : 26603912:-0.048 26605597:-0.133 25481021:-0.211 slope -2.44 ms/M
order1 crit: 26603912:-0.057 26605597:-0.182 25481021:-0.217 slope -2.36 ms/M
order2 crit: 26603912:-0.086 26605597:-0.114 25481021:-0.260 slope -2.63 ms/M
order1 wall: 26603912:+0.001 26605597:-0.132 25481021:-0.085 slope -1.24 ms/M
order2 wall: 26603912:-0.197 26605597:+0.309 25481021:-0.231 slope -0.84 ms/M
1-A1 flight    83ms  Cleaf-Wleaf   +70ms | flight    47ms  Cleaf-Wleaf  +361ms | flight    69ms  Cleaf-Wleaf  +254ms
2-B1 flight    48ms  Cleaf-Wleaf  +167ms | flight    45ms  Cleaf-Wleaf  +266ms | flight   462ms  Cleaf-Wleaf  +217ms
3-B2 flight    61ms  Cleaf-Wleaf  +140ms | flight    57ms  Cleaf-Wleaf  +247ms | flight    61ms  Cleaf-Wleaf  +223ms
4-A2 flight    79ms  Cleaf-Wleaf  +163ms | flight   117ms  Cleaf-Wleaf  +311ms | flight    69ms  Cleaf-Wleaf  +296ms
5-B3 flight    48ms  Cleaf-Wleaf  +140ms | flight    74ms  Cleaf-Wleaf  +314ms | flight    61ms  Cleaf-Wleaf  +272ms
6-A3 flight   218ms  Cleaf-Wleaf  +169ms | flight    74ms  Cleaf-Wleaf  +244ms | flight    98ms  Cleaf-Wleaf  +216ms
7-A4 flight    48ms  Cleaf-Wleaf  +169ms | flight    57ms  Cleaf-Wleaf  +261ms | flight    87ms  Cleaf-Wleaf  +357ms
8-B4 flight    75ms  Cleaf-Wleaf  +122ms | flight  1148ms  Cleaf-Wleaf  +229ms | flight    87ms  Cleaf-Wleaf  +197ms
```

## Verdict for B' (n21 worker; numbers READ from the logs above, fits INFERRED)

| Gate | Result |
|---|---|
| File-wall slope change, trio | **-1.37 ms/M** (levels -1.41) against the bar of <= -1.5: **NEAR MISS** |
| Negative in both orderings | yes: order 1 -1.24, order 2 -0.84 ms/M |
| No block's median slower by more than 0.03 s | yes: -0.096 / -0.083 / -0.185 s, every block faster |
| Mechanism | post-Bind span -0.078 / -0.152 / -0.234 s (-2.33 ms/M). Overlaps on B: every transition on both owners. Owner-B spans shorter on both |
| Zero new fallbacks/refusals/retries | yes: every guard 0 in every arm, trio1, trio2 and wide2 (50 blocks) |
| Ledger peak at least 1 GiB under budget | yes: worst C 20.30 / W 21.91 GiB against 25.13 / 25.08 (at least 3.17 GiB under) |
| Proofs verify | 32 + 32 + 8 + 102 = 174/174 |
| Deterministic-grind bytes identical between arms | yes, 4/4 blocks |

The win is a near-uniform -0.08 to -0.19 s per block (mean -0.12 s): mostly intercept at three heights, with a slope just short of the bar. The wide series' network-free span agrees: 48/48 pair blocks faster, mean -0.10 s, -1.35 ms/M. A raw-wall wide series on a healthy link was not run, because the time box ran out.

**Left for the lead:** (1) decide whether a uniform -0.1 s with zero guard events justifies making the one-card policy the owners' default. That would mean deleting the word and the planned mode in `open_replica_groups` and dropping the ordering lever entirely. (2) If yes, run the raw-wall wide series on a healthy link (n21, or n24 once it recovers) and get the review that the rules require for a memory-policy change. (3) Delete `LAMBDA_VM_PAIR_OWNER_OVERLAP` after the decision. The `owner-group-dump` / `owner-guards` lines can stay or go.
