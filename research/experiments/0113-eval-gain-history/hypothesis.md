# Eval-gain history: train the main history with the static-eval gain of quiet moves (#237, exp 0113)

For a quiet, non-check, non-promotion move with valid parent and child static evals, the mover's gain is
`-child_eval - parent_eval`; the main history gets `clamp(gain/EVAL_GAIN_DIV, -EVAL_GAIN_MAX, EVAL_GAIN_MAX)`
(16 / 8, both tunables) once per edge, after all LMR/PVS re-searches of that move. Candidate from the master's list
of ideas (idea i-e07), built by a Sonnet worker. Bench 12 nodes 936,463 -> 925,087 on the builder's base.

Bounds: [0, 10] (gain experiment), logistic Elo, pentanomial, 10+0.1, fastchess on the Proxmox batch slot (static
musl builds), budget 2500 games, base main b644957 against 3060c9e (the change rebased on it).

Result: no verdict at the budget: +4.5 ± 7.5 Elo, LLR -0.38 of ±2.94, ptnml [23, 265, 647, 287, 28], 647-615-1238
W-L-D. The estimate is positive and small; at [0, 10] the match would need roughly +10 to reach H1, and the interval
does not reach that far. The reading was +10.7 ± 10.8 at 1200 games and drifted down with more games.
