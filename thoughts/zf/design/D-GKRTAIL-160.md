# Lever (d) of D-160-HEAVY-STRUCTURE: fuse the GKR small-grid tail. Closed by measurement

Lane gkrtail, 2026-12-15, base zf/sec160-rt @ bdc1c6a24. No prover code was changed.
Evidence: `thoughts/zf/box/gkrtail-out/` (logs), scripts beside it (`gkr*.py`, `gkr2_tailbench.cu`, `gkrtail-bench.sh`).

## Verdict

Not built. A fused tail can remove at most about 14 us of a small round's ~70 us. That is at most about 0.07-0.09 s of the GKR main
thread on B, and less on the wall clock. The ~25 us the card spends on a small round is the round's own serial latency, not launch
cost, and that latency stays the same inside a fused kernel.

## Measured

1. **Histogram (B 25481021, `/root/zf/kern/out/b3e5-B.sqlite`, b3e55f624, one card).** `gkr2_round_slot` has 24,086 launches and
   2.713 s of kernel time. The launches on grids of 16 blocks or fewer (2^12 lanes or fewer) number 14,654: 0.628 s of kernel time,
   plus 0.731 s of idle time on their own stream before the next launch. They average 39-45 us each, almost flat from grid 1 to
   grid 16. `gkr_round_gruen_slot` has 7,909 such launches (0.132 s, 14-18 us each). `zc_round_gruen` launches on small grids still
   do heavy work (250-470 us each), so they are not a tail target. There are about 2,596 two-layer layers, so a layer has about 5.6
   small launches.
2. **Who waits for what (main GKR thread, round bursts).** 93 % of the small launches come from one host thread, about 2.6 trees per
   round, each tree on its own stream. Rounds on grids 2-64: the period is 69-93 us. Of that, launch-to-card-done is 63-88 us and
   card-done to the next launch (the host's message, transcript and challenge) is 5.5-7.4 us. The grid-1 rounds (a layer's last
   card round) have a period of 264 us, of which 205 us is host time at the layer boundary.
3. **Idle card vs contended (profile).** A small `gkr2_round_slot` takes 25-26 us p50 when no other stream's kernel overlaps it and
   33-38 us when one does. So most of its time is the kernel's own work, not contention.
4. **Microbench (Oklahoma, idle 5090, the real `gkr2_round_body` from `sumcheck.cu`, ext4).** Per round:

| quarter | grid x block | own launch | one resident block, looped | looped + mapped-word poll | body only | slot reduction only |
|---|---|---|---|---|---|---|
| 16 | 1 x 32 | 24.0 | 25.5 | 26.0 | 17.7 | 7.0 |
| 64 | 1 x 128 | 22.7 | 24.9 | 25.5 | 19.6 | 5.2 |
| 128 | 1 x 256 | 25.3 | 25.0 | 25.7 | 19.7 | 5.1 |
| 512 | 4 x 256 | 25.7 | 74.0 | 74.7 | 67.9 | 5.1 |
| 2048 | 16 x 256 | 26.1 | 271.1 | 271.7 | 261.7 | 5.1 |

   The launch itself costs about nothing, because back-to-back launches cost the same as one more pass of a resident block. One
   lane-pass costs 18-20 us, a dependent chain of about 26 ext4 multiplications at low occupancy, and the slot reduction costs
   5-7 us. A one-block fused tail is 3-10x slower at grids 4-16, so a fused kernel would need multi-block grid sync to match today.

## Derived

- **What fusion can remove:** the host step (about 6 us), the launch calls (about 3 us for each of the ~2.6 trees), and the time from
  launch to kernel start (about 2.5 us). That is about 14 us a round. Over about 6,100 rounds at grid 64 or less (boundary rounds
  included), it comes to about 0.085 s on the main thread. A card transcript adds nothing beyond the 6 us host step. A persistent
  gate kernel with the transcript left on the host gets the same bound.
- **Why the challenge cannot move per layer:** a lockstep step draws one challenge from the SUM of every tree's message in the step
  (`crypto/multilinear/src/gkr_lockstep.rs`, the round loop after `let mut sent`). That sum mixes card trees, host-tail trees and
  degree-extended trees. A card transcript would therefore have to own the whole step's round algebra:
  `Chain::message_quartic` with the `1/(1-u_j)` lefts and kappa, the `w_p` scaling, `extend`, the host trees' 64-cell rounds, and the
  sponge with its per-coordinate rejection sampler. That is a week of work for at most about 0.09 s.
- **Fable's estimate** (0.55-0.8 s of card time) assumed the small launches "carry almost no work and cost a launch". In fact each
  one carries about 20 us of serial latency, and the launch costs nothing.

## Hypotheses for other lanes (not measured)

- **Layer boundaries:** 2,248 of them on the main thread, 0.360 s in all, about 160 us each. Only 0.094 s of that is CUDA API time
  (finish read-back 0.038 s, about 5 `cuMemAllocAsync` a boundary 0.021 s). The other ~0.27 s is host compute: the host-tail rounds
  over 64 cells, the eq tables and the next layer's setup. Whether that host compute is on the wall clock's critical path is
  unmeasured.
- **Latency of a small round's body:** a variant that spreads one lane's ~26 ext4 multiplications over 4-8 threads (the card is
  almost idle at these grids) could take a round from about 25 to about 8 us. Bound: about 17 us x about 6,100 rounds, so about
  0.1 s on the main thread and under 0.1 s on the wall. This lever is also under the bar.
