# Continuation history (1- and 2-ply) in quiet move ordering

A [piece, to] x [piece, to] table scores a quiet move as the reply to the move one ply back and as
the follow-up to our own move two plies back; both rows are added to its butterfly history score.
Cutoffs update them with the same gravity bonus and penalty as the history table. A null move
leaves no context. 0027 tried a continuation history on the hand-crafted eval (+1.0 Elo); this is
a new implementation on NNUE.

Speed gate on daf0bb5: bench nodes +7.9%, time to depth +6.9% (per node -1.0%).

Bounds: [0, 5], logistic Elo, pentanomial. Budget 4000 games (stopped at +8.4 +- 7.4, LLR 2.10),
then extended to 8000 with `sprt.py resume`: H1 at 5018 games.
