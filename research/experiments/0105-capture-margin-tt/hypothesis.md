# Quiescence fail-high stores and returns how far the eval beat beta (the cutoff margin) in the TT, instead of beta (exp 0105 (#209), merged)

Quiescence fail-high stores and returns how far the eval beat beta (the cutoff margin) in the TT, instead of beta. Rebased by the night lead onto the main it was tested on: base 7e80dc7, candidate faab4e5 (the worker's commit
cherry-picked onto it).

Bounds [0, 10], alpha 0.05, beta 0.2, logistic Elo, pentanomial, 10+0.1, fastchess on the Proxmox batch slot (8 threads, one match at a time), budget 3000 games.

Result: H1 at 2820 games: +8.4 +/- 6.7 Elo, LLR 2.86, ptnml [20, 280, 736, 360, 14], 690-622-1508 W-L-D.
