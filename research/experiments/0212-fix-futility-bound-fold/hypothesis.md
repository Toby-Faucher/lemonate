# Fix #212: fold the futility bound of pruned quiets into the node score

A futility-pruned quiet move now contributes its bound (static eval + margin) to the node's best score, which
the proof from the Lean search model shows is required for a sound fail-soft result; before, the score ignored
the pruned moves. Bench nodes +0.4% on main. A correctness fix, tested as a non-regression guard.

Bounds: [-3, 1], logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 3000 games, base main 6254263
against the fix rebased on it (0c28576).

Result: no verdict at the budget: -4.0 ± 7.6 Elo (95% interval -11.6 .. +3.6), LLR -0.81 of ±2.94 towards H0
(a regression of 3 Elo or more), ptnml [55, 375, 662, 366, 42], 799-834-1367 W-L-D. The point estimate is below
the -3 bound but not significantly; neither "no regression" nor "regression" is shown.
