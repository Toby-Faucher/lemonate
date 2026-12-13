# LMR one ply less in PV nodes, one ply more when the hash move is a capture

In negamax's late-move reduction, a PV node reduces one ply less (its scouts decide the principal line)
and a node whose hash move is a capture reduces one ply more (the quiet moves are then unlikely to
matter). The reduction is kept at 0 or above. No other change. Neither the PV nor the capture-hash
adjustment had been tried before (catalog: only 0005, 0024, 0036/0080 and 0078 touch the LMR).

Bench 12 nodes: 1083620 -> 1380930 (+27%), so the tree changes a lot.

Bounds: [0, 5], logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 3000 games.

Result: no verdict at the budget, -0.2 ± 7.8 Elo, LLR -0.86, ptnml [66, 334, 700, 336, 64].
No gain; not merged. Branch `exp/0085-lmr-pv-ttcap` (a08369e), base main cbe435b.
