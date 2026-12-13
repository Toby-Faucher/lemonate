# Continuation history 3 and 4 plies back

The continuation history gave quiet moves a score from the moves 1 and 2 plies back. Plies 3 and 4 are added
(`CONTINUATION_PLIES = 4`), sharing the one existing table: used in move ordering, in `quiet_history_score`
(LMR and pruning) and in the cutoff and failed-quiet updates, with the same gravity. Idea from a free-model
research pass over open engines (Pi, muse-ember-1.1:free); built by a Sonnet worker in the lemonate VM room.

Bench 12 nodes: 1083620 -> 1229065 (+13%).

Bounds: [0, 5], logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 4000 games, on main 341fa90
(0088 merged).

Result: no verdict at the budget, -3.0 ± 6.7 Elo, LLR -2.38 (H0 bound -2.94), ptnml [87, 462, 918, 465, 68].
No gain, leaning negative; not merged. Branch `exp/0093-conthist-4ply` (49f74b1).
