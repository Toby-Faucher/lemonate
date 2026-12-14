# PV TT extension: one more ply for the cached first move at remaining depth 1 (#242, exp 0116)

At remaining depth 1 on a non-root full-window (PV) line, the first legal TT move is searched to child depth 1
instead of 0 when the entry has positive depth, is Exact or LowerBound, is not a mate score, and there is no excluded
move. `pv_tt_extended` is set while the extended child is searched, so a line gets at most one extension. Candidate
from the master's list of ideas (idea i-e14), built by a Sonnet worker. Bench 12 nodes on the builder's base: main
349,222 -> branch 326,405 (the builder's bench depth); after the rebase on main 5eec48e the lead measured +5.6%
nodes on bench 12.

Bounds: [0, 10] (gain experiment), logistic Elo, pentanomial, 10+0.1, fastchess on the Proxmox batch slot (static
musl builds), budget 2500 games, base main 5eec48e against c40f2fb (the change rebased on it).

Result: H0 at 1428 games: -2.2 ± 9.6 Elo, LLR -2.96 (bound -2.94), ptnml [10, 167, 370, 156, 11], 341-350-737 W-L-D.
