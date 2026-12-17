# Two correctness fixes combined: no stand pat in a king-and-pawns stalemate (F27, #291) and draws by rule (repetition, insufficient material, 50-move) checked before the horizon hand-off (F3, #292) (exp 0291-0292 (#305), merged; supersedes #291, #292, #226)

Two correctness fixes combined: no stand pat in a king-and-pawns stalemate (F27, #291) and draws by rule (repetition, insufficient material, 50-move) checked before the horizon hand-off (F3, #292). Rebased by the night lead onto the main it was tested on: base 5c6bca4, candidate c066c0b (the worker's commit
cherry-picked onto it).

Bounds [-3, 1], alpha 0.05, beta 0.05, logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 6000 games.

Result: H1 at 5040 games: +4.5 +/- 5.4 Elo, LLR 2.96, ptnml [41, 586, 1204, 644, 45], 1213-1147-2680 W-L-D; mean search depth delta -0.087 +/- 0.016 (cand 16.158, base 16.245).
