## Summary

Eval-scaled null-move reduction (new SPSA row `NULL_MOVE_EVAL_DIV` = 200) plus a no-double-null guard.

## Tried

1. Guard alone: 358 835 -> 358 933 nodes. The `static_eval >= beta` condition already blocks almost
   every second null (the child sees `-eval < -beta + 1`), so 0017's ~0 Elo is expected.
2. Plus the eval term: 350 756 nodes (-2.3%). SPRT at 6000 games: -0.6 ± 5.7.

## Dropped

Verification search at depth >= 10 (issue #49 item 3): zugzwang protection, a gain only in rare
pawn endings that a 10+0.1 SPRT cannot see in a few thousand games.

## Surprises

With SPSA's `NULL_MOVE_REDUCTION` = 3 and `NULL_MOVE_DEPTH_DIV` = 5 the reduction is already
large; an extra eval term buys nothing measurable.
