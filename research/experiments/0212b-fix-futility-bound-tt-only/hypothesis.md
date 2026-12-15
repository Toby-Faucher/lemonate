# Fix variant of #212: fold the futility bound into the stored upper bound only (#236, exp 0212b)

Futility pruning skips a quiet move on the assumption that it scores at most `static_eval + margin`. #212 folded
that bound into `best_score`, which also raised the fail-soft score returned to the parent; its non-regression match
was inconclusive and leaned negative (0212, -4.0 ± 7.6 over 3000 games). This variant keeps the returned score
exactly as main does. The pruned moves' bound is tracked separately (`pruned_bound`); on a fail-low node,
`max(best_score, pruned_bound)` is used only for the stored TT upper bound and for the correction-history
consistency check and update. A correctness fix, tested as a non-regression guard.

Bounds: [-3, 1], logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 3000 games, base main 5eec48e against
9783fc3 (the fix rebased on it).

Result: no verdict at the budget: +1.9 ± 7.2 Elo (95% interval -5.4 .. +9.1), LLR +0.84 of ±2.94 towards H1 (no
regression of 3 Elo or more), ptnml [32, 362, 704, 362, 40], 769-753-1478 W-L-D. The estimate is level and leans
towards "no regression", but the match did not reach H1.
