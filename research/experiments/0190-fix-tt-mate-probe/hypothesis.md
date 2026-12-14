# Fix #190: TT mate bounds compared at the probing ply (F2)

A stored lower bound "mate in 3 from here" is converted to the root distance at the probing ply before it may cut
a null window; before, a bound from a deeper ply could cut on the wrong (nearer) mate score. A correctness fix,
bench nodes -0.14% on main; tested as a non-regression guard.

Bounds: [-3, 1], logistic Elo, pentanomial, 10+0.1, fastchess played on the Proxmox batch slot (machine proxmox,
static musl builds), budget 2000 games, base main 3dd0471 against the fix rebased on it (ac240dc).

Result: no verdict at the budget: -1.9 ± 9.1 Elo (95% interval -11.0 .. +7.2), LLR -0.17 of ±2.94, ptnml
[28, 245, 467, 230, 30], 543-554-903 W-L-D. The estimate is level and the interval does not exclude the -3
bound; as the fix changes nodes by only -0.14% (a very rare mate-bound case), the match is mainly a sanity
check that nothing broke.
