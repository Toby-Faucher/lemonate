## Summary

`negamax` tracks Stockfish's cut-node flag and reduces late quiet moves at cut nodes `CUT_NODE_LMR` = 2 plies more.

## Tried

1. Gap analysis against Stockfish master (research/sf-gap-2026-12-14.md): the missing cut/all node distinction ranked first by Elo per effort.
2. `cut_node: bool` threaded through `negamax`, `null_move_prune` and `probcut` with Stockfish's child assignment (see hypothesis.md); a `debug_assert!` that a PV node is never flagged cut.
3. The reduction as a tunable (`CUT_NODE_LMR`, range 0-4) so SPSA can retune it; 2 plies is Stockfish 10-12's value.
4. Unit test `cut_node_reductions_keep_a_mate_in_two_and_never_flag_a_pv_node`: a rook-sacrifice mate in 2 is still found at depth 6, and a quiet middlegame searched to depth 7 in a debug build (`cargo test --lib`) never trips the assert.

## Dropped

- IIR only at PV and cut nodes (Stockfish's current rule): a second change to the same flag, kept for a follow-up.
- Stockfish's extra ply at cut nodes with no hash move, and its cut-node LMR for captures: same reason.

## Surprises

`bench 12` nodes go up (895,500 -> 939,913).

## Result

SPRT [0, 10] on bawn: H0 at 2576 games, -0.0 ± 8.0 Elo. The follow-ups stacked on this change (0129 cutoff-count LMR, 0130 IIR by node type) were not run.
