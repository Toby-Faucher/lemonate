# Three node-identical search fixes stacked: #187, #192, #198

Review-confirmed bugs fixed in three PRs whose bench node counts equal main's (927946 at depth 12):
#187 no TT store of scores from an interrupted quiescence (matters in timed play), #192 `searchmoves` kept
when the search is stopped early and restricted roots store lower bounds only, #198 no repetition across a
null move. They were merged into one branch (stack-nodeid, clean merges) and tested against main as a
non-regression guard, since fixes with identical nodes cannot show a gain at 10+0.1 in a few thousand games.

Bounds: [-3, 1] (non-regression), logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 3000 games,
base main 3cd773f (net 7) against main plus the three fixes. The match was resumed once at 222 games after a
server restart killed it (its games were kept).

Result: no formal verdict at the budget: +5.0 ± 7.8 Elo (95% interval -2.8 .. +12.8, above the -3 regression
bound), LLR +1.52 of ±2.94 towards H1 (not worse), ptnml [61, 328, 671, 387, 53], 875-832-1293 W-L-D.
Taken as passed (non-regression); the fixes are node-identical, so the point estimate is noise.
