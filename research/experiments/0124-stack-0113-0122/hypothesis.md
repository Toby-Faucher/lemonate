# Stack of 0113 (eval-gain history, #237) and 0122 (passer LMP exemption, #249) (exp 0124)

Both ended their own [0, 10] matches without a verdict at the 2500-game budget, with small positive estimates (0113:
+4.5 ± 7.5, 0122: +4.6 ± 8.1). They touch different code (the main history update versus futility and late move
pruning), so the master asked for a stack of the two on main, run as one match. The two commits were cherry-picked
onto main 5eec48e (the only conflict was two new tests at the end of search/mod.rs; both kept) and rebased onto
main d5e70a1 before the run. Bench 12 nodes: main 1,032,266 -> stack 949,919 (-8.0%), measured on 5eec48e.

Bounds: [0, 10] (gain experiment), logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 3000 games, base main
d5e70a1 against 3ed8dc4.

Result: H0 at 496 games: -14.0 ± 15.5 Elo, LLR -2.97 (bound -2.94), ptnml [3, 63, 135, 45, 2], 119-139-238 W-L-D.
