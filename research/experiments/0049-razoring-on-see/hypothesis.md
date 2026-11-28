# Razoring on top of SEE pruning: drop to quiescence when the static eval is far below alpha

Re-test of #79 (experiment 0031, first tried as 0025) stacked on SEE pruning (#78, 0048), the way
0041/0042 stacked their parts: the base is main cad906d + #78 (5cc156b), the candidate adds the
razoring commit (merge d8d7585). In a non-PV node not in check at depth <= 3, when the static eval
plus 250 * depth is at or below alpha, a null-window quiescence search decides: if even the
captures cannot reach alpha, the node returns. Earlier: 0025 +13.6 ± 9.0 at the 4000-game cap
(inconclusive), 0031 +19.3 ± 10.5 H1 on main 9e89100, neither with SEE pruning in.

Bounds: [0, 5], logistic Elo, pentanomial.
