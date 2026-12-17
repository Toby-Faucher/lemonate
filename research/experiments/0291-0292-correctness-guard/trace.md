## Summary

Two correctness fixes combined: no stand pat in a king-and-pawns stalemate (F27, #291) and draws by rule (repetition, insufficient material, 50-move) checked before the horizon hand-off (F3, #292): +4.5 +/- 5.4 Elo, H1 after 5040 games.

## Tried

1. One SPRT, bounds [-3, 1], base 5c6bca4 against candidate c066c0b.

## Surprises

Capped guard, correctness fixes: H1 inside the guard bounds before the 6000-game cap; the mean depth is -0.09 +/- 0.02 (the draw checks cost a little depth).
