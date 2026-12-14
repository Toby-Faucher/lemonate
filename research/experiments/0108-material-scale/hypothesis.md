# Material scaling of the net's score (#217, exp 0108)

The net's score is scaled by the remaining material in `static_eval`, as Stockfish does with one number:
`(base + non-pawn material / div + pawns * w) / 1024`, applied before the correction history; mate-range scores are
untouched and the scaling is monotone and colour-symmetric. The constants are SPSA tunables (`MAT_SCALE_*`). Idea
from measured endgame draw rates (thin endings are drawn more often than the net's score says). Built by a Sonnet
worker in a VM room.

Speed gate (E-core, vs main 81773fd): bench nodes 1,121,686 -> 979,246 (-12.7%), CPU per node +5.75% (the
scaling is computed at each evaluation), time to depth -8.6%. 349 lib tests pass.

Bounds: [0, 10] (gain experiment), logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 3000 games,
base main 6254263 against 8762f61 (the same change, rebased onto main afterwards as df4b090).

Result: H1 at 712 games: +22.5 ± 14.8 Elo, LLR 2.99 (bound 2.94), ptnml [7, 69, 159, 113, 8], 219-173-320 W-L-D.
