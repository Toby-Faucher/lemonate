# History-based LMR in 1/1024 ply (#80)

The LMR table is kept in 1/1024 ply (its whole plies are the old table). A quiet move's combined
history (main history plus the 1- and 2-ply continuation history, the score the quiet orderer sorts
by) moves the reduction by one ply per `HIST_LMR_DIV` = 16384 (new SPSA row) before it is rounded
down, clamped to `[0, depth - 1]`. A quiet with good history is searched deeper, one with bad
history shallower; with no history the reduction is exactly the old table.

0074 did the same in whole plies (`stat / HIST_LMR_DIV` truncated) and left the tree unchanged:
late quiets rarely have a whole ply's worth of history. Folding the score in before rounding lets
small history differences tip a reduction across a ply boundary.

Bench: 358 835 -> 345 891 nodes (-3.6%).

Bounds: [0, 5], logistic Elo, pentanomial, 10+0.1, fastchess on bawn.

Result: accepted, H1 after 2640 games: +13.0 ± 8.3 Elo, LLR 2.96, ptnml [37, 294, 583, 345, 61].
