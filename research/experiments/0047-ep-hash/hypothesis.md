# En passant square hashed only when a capture is possible

After every double pawn push the engine recorded and hashed the en passant square, even when no
enemy pawn could capture. The same position reached without the double push then had a different
hash: transpositions missed the TT, and a threefold whose first occurrence came right after a
double push went unseen. Setting the square only when a pawn of the side to move stands beside
the pushed pawn (as Stockfish does) is a correctness fix. The match only has to show it does not
lose strength.

Bounds: non-regression, elo0 = -4, elo1 = 1.
