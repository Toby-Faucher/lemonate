# Quiet-move SEE pruning at shallow reduced depth (exp 0097 (#281))

Quiet-move SEE pruning at shallow reduced depth. Rebased by the night lead onto the main it was tested on: base 7e80dc7, candidate ea64f44 (the worker's commit
cherry-picked onto it).

Bounds [0, 10], alpha 0.05, beta 0.2, logistic Elo, pentanomial, 10+0.1, fastchess on the Proxmox batch slot (8 threads, one match at a time), budget 3000 games.

Result: H0 at 1284 games: +0.5 +/- 10.3 Elo, LLR -1.63, ptnml [13, 138, 334, 148, 9], 294-292-698 W-L-D; mean search depth delta +0.015 +/- 0.028 (cand 16.468, base 16.453).
