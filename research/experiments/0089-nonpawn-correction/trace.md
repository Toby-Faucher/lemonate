## Summary

Minor and major correction tables added to the pawn one; correction = (2*pawn + minor + major) / 4.

## Tried

1. Lib tests: 315 pass (3 new).
2. SPRT at 4000 games: +1.0 ± 6.8 Elo, LLR -0.61.

## Surprises

The running estimate was about -7 at 750 games and drifted to level. Halving the pawn weight (2/4) may have cost what the other tables added; a variant keeping the pawn weight at full strength (for example (4*pawn + minor + major) / 6) was not tried.
