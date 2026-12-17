# Pawn history in quiet-move ordering and in the history-based LMR (exp 0289 (#289), Stockfish-gap rank 5, merged)

Pawn history in quiet-move ordering and in the history-based LMR. Rebased by the night lead onto the main it was tested on: base 6eda82f, candidate 4df7397 (the worker's commit
cherry-picked onto it).

Bounds [0, 10], alpha 0.05, beta 0.2, logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 3000 games.

Result: H1 at 2006 games: +10.2 +/- 8.4 Elo, LLR 2.86, ptnml [11, 225, 479, 270, 18], 483-424-1099 W-L-D.
