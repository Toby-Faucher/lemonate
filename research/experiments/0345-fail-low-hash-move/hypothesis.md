# A fail-low node stores no best move (exp 0345)

When every move fails low, the "best" one is only the one with the loosest upper bound. Main stores it as the hash move, where it is searched first next time and switches internal iterative reduction off. Store none (the table keeps an older move of the same position), as Stockfish does.

Base `c56b823`. SPRT [0, 10], alpha 0.05, beta 0.2, bawn, 10+0.1.
