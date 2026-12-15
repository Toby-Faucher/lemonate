# Fix #195: ProbCut stores the raw eval in the TT (review F17)

The TT stores the net's raw static eval, and every reader runs it through the correction history (`corrected_eval`).
ProbCut stored `static_eval`, which `negamax` had already corrected, so the next visit to that position corrected it a
second time. `probcut` now also takes `raw_eval` and stores that; the corrected `static_eval` is still what its SEE
filter uses. Test `search::tests::probcut_stores_the_raw_eval` fails on main (TT holds -1507) and passes on the branch
(-1476). Bench 12 nodes 927,946 -> 927,853 (-0.01%) on the builder's base. A correctness fix, tested as a
non-regression guard. The branch was ported by hand onto the then-current main by the lead.

Bounds: [-3, 1], logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 3000 games, base main fb60ab4 against
2a86da8 (the fix rebased on it).

Result: no verdict at the budget: +2.3 ± 7.3 Elo (95% interval -5.0 .. +9.6), LLR +0.96 of ±2.94 towards H1 (no
regression of 3 Elo or more), ptnml [36, 356, 704, 360, 44], 782-762-1456 W-L-D. Level with main, like 0212b; it did
not reach H1.
