# SEE pruning on today's main: skip losing captures in non-PV nodes at shallow depth

Re-test of #78 (experiment 0032, first tried as 0023) on main cad906d with the fastchess runner. In
a non-PV node not in check, at depth <= 5, a capture after the first move whose static exchange
score is below -75 * depth is skipped. Earlier: 0023 +11.6 ± 8.9 at the 4000-game cap
(inconclusive), 0032 +21.3 ± 11.0 H1 on main 9e89100. Main has gained singular extensions, ProbCut,
the eval cache and the en passant hash fix since, so the gain may have changed.

Bounds: [0, 5], logistic Elo, pentanomial.
