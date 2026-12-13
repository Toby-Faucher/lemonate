## Summary

Quiescence searches losing captures that give check and prunes the rest on stand_pat + SEE + margin <= alpha.

## Tried

1. Lib tests: 314 pass (2 new: a losing checking capture is searched; an even trade that cannot reach alpha is skipped).
2. SPRT at 4000 games: -0.3 ± 6.6 Elo, LLR -1.20.

## Surprises

Bench nodes rose 17% (the checking captures cost more than the futility test saves), and the match is level. The two halves were not tested apart: the checking-capture exemption alone, or the SEE futility alone, are untried variants.
