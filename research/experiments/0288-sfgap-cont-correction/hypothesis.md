# Continuation correction history (last two moves) on the static eval (exp 0288 (#288), Stockfish-gap rank 4)

Continuation correction history (last two moves) on the static eval. Rebased by the night lead onto the main it was tested on: base 6eda82f, candidate 3bda01d (the worker's commit
cherry-picked onto it).

Bounds [0, 10], alpha 0.05, beta 0.2, logistic Elo, pentanomial, 10+0.1, fastchess on the Proxmox batch slot (8 threads, one match at a time), budget 3000 games.

Result: H0 at 2346 games: +2.7 +/- 7.5 Elo, LLR -1.60, ptnml [10, 271, 603, 269, 20], 555-537-1254 W-L-D; mean search depth delta +0.008 +/- 0.022 (cand 16.45, base 16.442).
