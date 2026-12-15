# IIR by node type: no IIR at all nodes, two plies at deep cut nodes (exp 0130)

Lemonate reduces every node with no hash move by one ply at depth >= 4 (internal iterative reduction, 0012). Stockfish ties IIR to the node type that 0126 introduced. An all node (non-PV, not cut) is expected to fail low whatever it tries first, so a missing hash move costs it no ordering and it keeps its depth; master's rule is `!allNode && depth >= 6 && !ttMove`. A cut node needs one good move first; without a hash move Stockfish 15-16 reduced it two plies at depth >= 8 (`cutNode && depth >= 8 && !ttMove`), on top of the PV rule. Lemonate's new `iir_reduction`: all nodes 0; PV and cut nodes 1 ply at depth >= `IIR_MIN_DEPTH` (4); cut nodes 2 plies at depth >= `IIR_CUT_DEEP_DEPTH` (8, new tunable).

Hypothesis: searching all nodes at full depth costs less than the scores it fixes there, and the deeper cut-node reduction pays for it, for a gain of at least 0 Elo. Stockfish's history: 8dea0705 (IIR tied to node type) +0.7 STC / +1.1 LTC, with several later tweaks of the same size; the cut-node two-ply rule was part of Stockfish 15-16. Lemonate's own 0012 IIR (every node) was +8.9 +/- 7.4 inconclusive, so IIR clearly matters here.

Bounds: [0, 10] (gain experiment), logistic Elo, pentanomial, 10+0.1, fastchess on bawn. Built on exp/0126-cut-node-lmr (6ece83f), which is built on main 1f94c7f; base for the SPRT: 0126's head.

bench 12 nodes: 939,913 (0126) -> 1,054,551.
