## Summary

One ply of reduction for late (move 4+), losing (SEE < 0), non-checking captures in non-PV nodes at depth >= 3.

## Tried

1. Lib tests: 312 pass; the rebase onto main with 0088 had one conflict, resolved by hand.
2. SPRT at 4000 games: -1.9 ± 6.8 Elo, LLR -1.81.

## Surprises

The estimate was +13 at 316 games and ended slightly negative; the 17% bench-node rise did not pay. SEE pruning already removes the worst late captures at depth <= 5, so the reduction only touches captures that survive it. Untried: the reduction only below SEE -100, or at depth >= 5.
