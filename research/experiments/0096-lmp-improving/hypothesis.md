# Late move pruning allows half as many quiets when the eval is not rising (exp 0096)

In `search`, the late-move-pruning threshold `LMP_BASE + depth^2` quiet moves becomes half of that when `improving` is
false (the static eval has not risen since two plies ago). The idea (common in strong engines): when the position is
not improving, late quiets are even less likely to matter. Bench 12 on net 12's main (7e80dc7): 843,520 nodes ->
772,553 (-8.4%).

Bounds [0, 10], alpha 0.05, beta 0.2 (the #286 defaults), logistic Elo, pentanomial, 10+0.1, fastchess on the Proxmox batch
slot (8 threads, one match at a time), budget 3000 games; base 7e80dc7 (main with net 12), candidate b7d860c (the
worker's commit 28c8102 cherry-picked onto it).

Result: H0 at 592 games: -5.3 ± 15.7 Elo, LLR -1.59 (lower bound -1.56), ptnml [5, 76, 144, 65, 6], 137-146-309 W-L-D.
