# Passer LMP exempt: pushes of passed pawns to the 6th/7th rank are not pruned by futility or late move pruning (exp 0122)

A review of the engine's lichess games found it underrates advanced passed pawns in races (2 losses). Futility pruning and late move pruning treat a quiet pawn push like any other quiet move and skip it late in the order, although a passer on the 6th or 7th rank is a threat the static eval does not see. `is_advanced_passer_push` (src/search/mod.rs): a pawn move (never a capture or promotion, those are tactical already) onto the 6th or 7th rank counted from the mover's side, by a pawn with no enemy pawn ahead of it on its own or the adjacent files. Such moves are exempt from `futility_prunable` and `lmp_prunable` in `negamax`; LMR is unchanged.

Hypothesis: searching the race pushes instead of pruning them finds the winning (and avoids the losing) pawn races, for a gain of at least 0 Elo; the cost is a few more nodes in pawn endgames.

Bounds: [0, 10] (gain experiment), logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 2500 games. Built on main 1f40a9b; the match used main 5eec48e against 8313481 (the change rebased on it).

bench 12 nodes: 1,032,266 -> 971,693. 370 lib tests pass.

Result: no verdict at the budget: +4.6 ± 8.1 Elo, LLR -0.24 of ±2.94, ptnml [36, 279, 587, 312, 36], 647-614-1239 W-L-D. The estimate is positive and small; the interval does not reach +10.
