## Summary

Continuation history reaches 4 plies back instead of 2; all four distances share one table.

## Tried

1. Lib tests: 314 pass (2 new).
2. SPRT at 4000 games: -3.0 ± 6.7 Elo, LLR -2.38.

## Surprises

The running estimate was about -4 at 1200 games and drifted to level around 2200, then back to -3. Plies 3 and 4 share the table with plies 1 and 2; separate tables per distance (as in Stockfish) were not tried and may behave differently.
