## Summary

A fail-low node (depth >= 3) gives the opponent's prior quiet move a cutoff-sized bonus in the main and continuation histories, as Stockfish does.

## Tried

1. Gap analysis against Stockfish master (research/sf-gap-2026-12-14.md): ranked second by Elo per effort.
2. `played` widened from `PieceTo` to `Move`; `continuation_context` maps it back to `PieceTo`, so the move ordering is unchanged.
3. `ContinuationHistory::reward` (bonus with no malus) and `SearchEngine::reward_fail_low_prior`.
4. Depth gate 3, as in Stockfish's 2015 version; the bonus is the existing cutoff bonus, so there is no new tunable.
5. Unit test `a_fail_low_node_rewards_the_prior_quiet_move`: a ply-2 node searched against a near-mate alpha rewards 1.e4 in both tables, and one searched against a near-mated alpha does not. With the gate set to 99 the test fails (main history 0).

## Dropped

- Stockfish's current bonus scaling (statScore, moveCount > 8, eval margins) and the pawn-history and capture-history parts: lemonate has no pawn or capture history.
- The extra bonus for the best move of PV/cut nodes: a separate idea.

## Surprises

`bench 12` nodes rise by 16.5% (895,500 -> 1,043,642).

## Result

SPRT [0, 10] on bawn: H0 at 1260 games, -5.5 ± 11.6 Elo. A first start of the match failed to build (the semantic conflict with #266 above) and was redone; no games were played by it.
