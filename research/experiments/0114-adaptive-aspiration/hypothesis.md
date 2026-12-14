# Adaptive aspiration window from the recent score swings (#238, exp 0114)

For the primary line the first aspiration half-width is
`clamp(ASPIRATION_WINDOW/2 + max(last two absolute score changes), ASPIRATION_MIN=23, ASPIRATION_MAX=92)`, falling
back to `ASPIRATION_WINDOW` (46) until two completed iterations give a change. Changes are tracked over completed
non-mate iterations (`ScoreTrend` in search/aspiration.rs); a mate score resets the trend and an interrupted
iteration is dropped. Window centre, start depth, retry widening and the secondary MultiPV lines are unchanged.
Candidate from the master's list of ideas (idea i-e12), built by a Sonnet worker. Bench 12 nodes 936,463 -> 999,599
on the builder's base.

Bounds: [0, 10] (gain experiment), logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 2500 games, base
main b644957 against 06b9ed2 (the change rebased on it).

Result: no verdict at the budget: +1.0 ± 8.2 Elo, LLR -2.31 of ±2.94, ptnml [44, 290, 559, 329, 28], 633-626-1241
W-L-D. Level with main; the interval excludes neither 0 nor +10 firmly, but the LLR sat close to the H0 bound.
