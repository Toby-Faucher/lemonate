## Summary
ProbCut no longer allocates, searches only captures whose SEE can reach the ProbCut beta, and
stores its cutoffs in the TT. Stockfish's quiescence pre-check and TT skip were tried and dropped:
neither helped STS at 1M nodes here.

## Tried
All numbers on bawn, base d74e0d8 (main). STS is the full suite (1500 positions), points out of
15 000; bench is `bench 12` node count.

| step | bench 12 nodes | STS 100k | STS 1M |
|---|---|---|---|
| main d74e0d8 | 2 188 384 | 7838 | 8871 |
| 1. index loop, no Vec | 2 188 384 | (same tree) | (same tree) |
| 2. + SEE filter | 2 125 678 | 7838 | 8926 |
| 3. + quiescence pre-check | 2 156 813 | 7933 | 8794 |
| 4a. 3 + TT store + skip (upper/exact only) | 2 178 291 | 7932 | 8688 |
| 4b. 3 + TT store + Stockfish's skip (any bound) | 2 566 523 | 8006 | 8828 |
| 5a. 2 + TT store + skip (upper/exact only) | 2 126 051 | 7825 | 8982 |
| 5b. 2 + TT store + Stockfish's skip | | | 8812 |
| **6. 2 + TT store (kept)** | 2 131 892 | 7825 | 8980 |

1. Index loop: same node count, so a pure speed change.
2. SEE filter, threshold `pc_beta - static_eval` as in Stockfish.
3. Quiescence pre-check: after the capture, a null-window quiescence at `pc_beta`, and the reduced
   search only if that holds (not repeated when the reduced depth is 0). Better at 100k, 132 points
   worse at 1M.
4. TT store as a lower bound at `pc_depth + 1`, plus Stockfish's skip ("TT depth >= depth - 3 and
   TT value < pc_beta"). Stockfish ignores the bound type; that cost 18% more nodes to depth 12. The
   version that only trusts upper-bound or exact entries barely fires (5a = 6 at 100k, 2 points
   apart at 1M), so it was dropped too.
5. Kept set (6), commit 8f389ec: `cargo test --release` all pass; `cargo clippy --all-targets
   --release -- -D warnings` clean; `bench/bench.py check` PASS, CPU time per node -0.06% (95% CI
   -0.28 .. +0.16), time to depth -5.3% (2 391 196 -> 2 266 758 nodes on the check suite).
   STS 591/1500, 7825 points at 100k (main 596, 7838); 711/1500, 8980 points at 1M (main 703, 8871).
6. Rebased on cad906d (main with #91, the en passant hash fix), commit dae59e3: tests and clippy
   pass; `bench.py check` PASS, CPU time per node -1.94% (95% CI -2.19 .. -1.69), time to depth
   -11.3%. STS 592/1500, 7820 at 100k (main 598, 7830); 707/1500, 8970 at 1M (main 704, 8843).
7. Rebased on d09c854 (main with #78, SEE pruning in the move loop); the only conflict was the
   `see` import, which main now exports. Tests and clippy pass; `bench.py check` PASS, CPU time per
   node +0.74% (95% CI +0.55 .. +0.92), nodes +2.5%, time to depth +3.4%. STS 592/1500, 7911 at
   100k (main 600, 7895); 693/1500, 8874 at 1M (main 699, 8923); the SEE filter alone 695/1500,
   8887 at 1M. With SEE pruning in main the 1M gain is gone: STS now reads neutral (within about
   50 points either way), so the SPRT decides.

## Dropped
- Quiescence pre-check: worse at 1M nodes, the budget closer to game depth. This engine's
  quiescence stores into the TT and has delta and SEE pruning, so a capture it rejects may still
  fail high in the reduced search; Stockfish's is tuned with a different quiescence.
- TT skip, both versions: Stockfish's costs nodes and points at 1M; the sound one does nothing.
- Stockfish's `value - (probCutBeta - beta)` return and its margin `187 - 53 * improving`: tuning,
  not a fix; a later experiment.

## Surprises
- STS at 100k and 1M disagree in sign on step 3: one budget is not enough to judge a pruning change.
- The SEE filter keeps STS points at 100k identical to main but changes 3 solved positions.

## Result
SPRT [0, 5], 10+0.1, fastchess pentanomial on bawn, d09c854 -> 88f3c74: stopped by hand at the
4000-game budget set for tonight's queue (as 0049), with no verdict. 4064 games, 1294-1253-1517,
ptnml [165, 459, 745, 496, 167], Elo +3.5 ± 8.0, LLR 0.30 (bounds ±2.94), 2h06m. No gain shown;
not merged. The speed change alone (step 1) is the same tree and could be merged on its own.
