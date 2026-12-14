## Summary

Quiet pushes of passed pawns onto the 6th/7th rank (relative) are no longer skipped by futility pruning or late move pruning, so pawn races are searched.

## Tried

1. "6th/7th rank" read as the destination rank of the push (relative ranks 6 and 7, from a pawn on its 5th or 6th), not the pawn's starting rank.
2. Unit test `advanced_passer_pushes_are_passed_pawns_reaching_the_6th_or_7th_rank`.

## Dropped

Exempting these moves from LMR too (not asked for; kept for a later experiment). A protected-passer or distance-to-promotion refinement.

## Surprises

`bench 12` nodes go down, not up.

## Result

SPRT [0, 10] on bawn: no verdict at 2500 games, +4.6 ± 8.1 Elo, LLR -0.24. The 33 lichess problem positions were not re-run here.
