# Reverse-futility and futility margins scaled by game phase (opening 0.62x, middlegame unchanged, bare endgame 1.75x) (exp 0295 (#295))

Reverse-futility and futility margins scaled by game phase (opening 0.62x, middlegame unchanged, bare endgame 1.75x). Rebased by the night lead onto the main it was tested on: base 462015c, candidate ce1ade7 (the worker's commit
cherry-picked onto it).

Bounds [0, 10], alpha 0.05, beta 0.2, logistic Elo, pentanomial, 10+0.1, fastchess on the Proxmox batch slot (8 threads, one match at a time), budget 3000 games.

Result: H0 at 464 games: -7.5 +/- 17.1 Elo, LLR -1.63, ptnml [6, 51, 126, 45, 4], 101-111-252 W-L-D; mean search depth delta -0.035 +/- 0.047 (cand 16.331, base 16.367).
