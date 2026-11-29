# Pawn-structure correction history for the static eval

A running average of (search result - raw static eval), per side to move and pawn structure (both
sides' pawns, multiply-hashed into 16384 entries), is added to the eval used for pruning and stand
pat. Updated from quiet cutoffs above the eval and from exact results or upper bounds below it,
weighted by min(depth + 1, 16)/256, clamped to +-32 cp; the TT keeps the raw eval. After
Stockfish's and Ethereal's pawn correction history.

Speed gate: CPU per node +0.94% (95% CI +0.72 .. +1.15), bench nodes +18%.

Bounds: [0, 5], logistic Elo, pentanomial, budget 4000 games. Branch search/correction-history
(ffac587), not merged. The match was killed from outside at 200 games and resumed.
