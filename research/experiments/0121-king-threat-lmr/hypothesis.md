# King-threat LMR: reduce one ply less for quiet queen moves and pawn storms against a castled king (exp 0121)

A review of the engine's lichess games found it reacts late to quiet queen moves and pawn storms against its castled king (3 of 5 losses): the moves that build the attack sit late in the move order and the LMR table reduces them like any other quiet move. In `negamax`, a late quiet move that threatens the enemy king zone is reduced one ply less (never below no reduction). The test, `threatens_king_zone`: the enemy king stands on its back two ranks on the f-h files (kingside castling) or the a-c files (queenside); the move is a queen move whose new square attacks a square of the king zone, or a pawn push on that wing whose new square attacks one. The zone is the one the king safety eval uses (`king_zone`: the king, its neighbours and one more rank towards the attacker), so no new tables.

Hypothesis: the extra depth lets the search see the attack through earlier, so it defends sooner (and finds its own attacks), for a gain of at least 0 Elo; the cost is a few more nodes on lines with such moves.

Bounds: [0, 10] (gain experiment), logistic Elo, pentanomial, 10+0.1. Base main 1f40a9b.

bench 12 nodes: 1,032,266 -> 969,875 (fewer, not more: the deeper searches of those moves change what the searches find and prune). 370 lib tests pass.
