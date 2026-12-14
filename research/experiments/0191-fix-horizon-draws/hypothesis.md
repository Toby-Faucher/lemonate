# Fix #191: horizon draws and the 50-move rule (F3 + F27)

Review-confirmed bug fix (PR #191): positions at the search horizon were scored without the repetition and
50-move draw checks, so draws could be missed or invented at depth 0. The fix adds the checks; bench 12 nodes
+4.7% on main (CPU per node +4.38% and time to depth +9.0% on the E-core gate), so it can cost strength even
though it is a correctness fix. Tested as a non-regression guard.

Bounds: [-3, 1], logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 3000 games, base main fe695ce
(net 8) against main plus the fix (817837b).

Result: no formal verdict at the budget: +2.3 ± 7.8 Elo (95% interval -5.5 .. +10.1), LLR +0.84 of ±2.94 towards
H1 (not worse), ptnml [49, 373, 644, 377, 57], 862-842-1296 W-L-D. No regression is shown, but the interval does
not exclude the -3 bound.
