# Cut-node LMR: track Stockfish's cut nodes and reduce their late quiet moves 2 plies more (exp 0126)

Lemonate's search does not know which non-PV nodes are expected to fail high (cut nodes) and which are expected to fail low (all nodes); every scout is reduced alike. Stockfish has carried a `cutNode` flag since 2013 and reduces late moves at cut nodes more: at a cut node the first good move usually refutes the parent's move, so the late moves are unlikely to matter. `negamax` gets a `cut_node` argument with Stockfish's assignment: the root and every full-window child are PV (never cut); a reduced LMR scout is a cut node; any other null-window child flips the parent's type (`!cut_node`; the first child of a PV node is PV, later full-depth scouts of a PV node are cut nodes); the null-move child is `!cut_node`; the singular verification keeps the node's own type; ProbCut children are cut nodes. A late quiet move at a cut node gets `CUT_NODE_LMR` (2, a new tunable) more plies of reduction, on top of the table, history, `!improving` and discrepancy terms. Nothing else reads the flag.

Hypothesis: the deeper search freed from cut nodes' late moves outweighs the few refutations they miss, for a gain of at least 0 Elo. Stockfish's own history: "Reduce more CUT nodes" (4bebb15e, 2013) passed STC +3.8 Elo (13097 games) and LTC +6.8 Elo (7281 games) at +1 ply; later Stockfish versions used +2 plies, and today's master adds about 4 plies (`r += 4267 + 1031 * !ttMove`, in 1/1024 ply). Lemonate never had the distinction, so the gain could be larger here.

Bounds: [0, 10] (gain experiment), logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 3000 games. Built on main 1f94c7f; the match used main 869d9af against 5ac221b (the change rebased on it).

bench 12 nodes: 895,500 -> 939,913.

Result: H0 at 2576 games: -0.0 ± 8.0 Elo, LLR -2.99 (bound -2.94), ptnml [42, 295, 610, 303, 38], 645-645-1286 W-L-D. The reading was +14.2 ± 20.8 at 368 games and +1.8 ± 15.3 at 778.
