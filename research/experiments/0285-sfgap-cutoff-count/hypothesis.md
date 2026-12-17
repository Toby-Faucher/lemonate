# Cutoff-count LMR: reduce one ply less when more than two children of the node cut off (floor depth 1) (exp 0285 (#285), Stockfish-gap rank 1)

Cutoff-count LMR: reduce one ply less when more than two children of the node cut off (floor depth 1). Rebased by the night lead onto the main it was tested on: base 6eda82f, candidate d2e85b1 (the worker's commit
cherry-picked onto it).

Bounds [0, 10], alpha 0.05, beta 0.2, logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 3000 games.

Result: H0 at 502 games: -7.6 +/- 17.6 Elo, LLR -1.56, ptnml [6, 69, 109, 64, 3], 117-128-257 W-L-D; mean search depth delta +0.550 +/- 0.053 (cand 16.708, base 16.158).
