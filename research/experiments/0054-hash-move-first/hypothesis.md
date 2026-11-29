# Hash move first: search it before generating the other moves

A legal hash move (checked by `Board::is_legal_generated`, which generates only the moving
piece's moves) is searched before the node generates, legality-tests and scores its move list.
When it cuts, which is most of the time in cut nodes, that work is skipped. The orderer is built
after the hash move's subtree, so quiet history scores are fresher and the tree changes: this is a
non-regression test of a speed change.

Speed gate (bench.py check, c282a69 -> 681f12a): CPU per node -1.44% (95% CI -1.93 .. -0.95),
nodes to depth 12 -8.1%, time to depth -9.4%.

Bounds: [-4, 1] (non-regression), logistic Elo, pentanomial, budget 4000 games.
