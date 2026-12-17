# The transposition-table score as the eval for reverse futility, null move and futility (consistent TT eval) (exp 0098 (#282))

The transposition-table score as the eval for reverse futility, null move and futility (consistent TT eval). Rebased by the night lead onto the main it was tested on: base 7e80dc7, candidate 3387365 (the worker's commit
cherry-picked onto it).

Bounds [0, 10], alpha 0.05, beta 0.2, logistic Elo, pentanomial, 10+0.1, fastchess on the Proxmox batch slot (8 threads, one match at a time), budget 3000 games.

Result: H0 at 478 games: -6.5 +/- 16.7 Elo, LLR -1.60, ptnml [4, 59, 120, 54, 2], 112-121-245 W-L-D; mean search depth delta -0.004 +/- 0.040 (cand 16.27, base 16.275).
