# Null move: no null after a null, and a reduction that grows with eval - beta (#49)

`R = NULL_MOVE_REDUCTION + depth / NULL_MOVE_DEPTH_DIV + min((static_eval - beta) / 200, 3)`
(3 + depth/5 + up to 3 plies), and no null move straight after a null move. A node far above beta
needs a shallower verification; the guard stops the opponent answering a null with a null.
Re-test of 0017 and 0018 (each stopped near 1000 games, ~0 Elo) on the NNUE, SPSA-tuned main.

Bench: 358 835 -> 350 756 nodes (the guard alone: 358 933, it almost never fires because the
null move already requires `static_eval >= beta`).

Bounds: [0, 5], logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 6000 games.

Result: no verdict at the budget, -0.6 ± 5.7 Elo, LLR -1.85, ptnml [118, 754, 1282, 712, 134].
No gain; not merged. Branch `exp/0079-null-eval-r` (494bd01).
