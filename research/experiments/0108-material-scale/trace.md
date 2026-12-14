## Summary

Material scaling of the net's score in `static_eval`; H1 at [0, 10] in 712 games.

## Tried

1. Lib tests: 349 pass (includes the new `eval_scale` tests: monotone in the raw score, mate and draw scores unchanged).
2. E-core speed gate: nodes -12.7%, CPU/node +5.75%, time to depth -8.6% (a tree change, so the SPRT decides).
3. SPRT [0, 10]: +22.5 ± 14.8 Elo, H1 at 712 games.

## Surprises

A large and fast gain, at bounds [0, 10] (elo1 = 10): H1 here means the test judged +10 more likely than 0, so the true gain may be below 22, as the ± 14.8 says. A confirmation at [0, 5] on the merged main, and an SPSA of the MAT_SCALE constants (they are tunables), are the obvious follow-ups. It conflicts with #218 (0109, endgame class map), which scales the same score; they cannot both be merged.
