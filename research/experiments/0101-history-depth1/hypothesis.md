# History update floor of one at depth 1 (#203, exp 0101)

History bonuses and maluses are `mul * depth^2 / 32`, which rounds to 0 at depth 1 (29 * 1 / 32 = 0), so depth-1
cutoffs and failed quiets taught the history nothing. The change gives every update a magnitude of at least one.
A small ordering change at the leaves; bench nodes differ slightly.

Bounds: [0, 10] (gain experiment, elo1 10 as advised by the testing research), logistic Elo, pentanomial,
10+0.1, fastchess on bawn, budget 3000 games, base main 3dd0471 (net 8) against head 70d7ecd.

Result: H0 at 1490 games: -4.4 ± 10.9 Elo, LLR -3.01 (bound -2.94), ptnml [24, 196, 327, 171, 27],
409-428-653 W-L-D. No gain; not merged. At [0, 10] H0 only says the gain is unlikely to be +10; the point
estimate (-4.4) is within its error of zero.
