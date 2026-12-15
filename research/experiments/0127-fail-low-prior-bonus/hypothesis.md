# Fail-low prior bonus: a node that fails low rewards the opponent's quiet move that led to it (exp 0127)

Lemonate trains its quiet histories only on beta cutoffs. When a node fails low (no move reaches alpha), the parent's move was refuted by the opponent's previous quiet move, but that move gets nothing unless the parent itself cuts. Stockfish has rewarded this "prior move that caused a fail low" since 2015. At the end of `negamax`, a node of depth >= 3 (`FAIL_LOW_BONUS_MIN_DEPTH`) that is not a singular verification and whose score stayed at or below the original alpha gives the quiet move played one ply earlier (not a capture or promotion, not a null move) the cutoff bonus `HISTORY_BONUS_MUL * depth^2 / 32`. The bonus goes to that side's main history and to its continuation history after the moves one and two plies before it. `played` now keeps the whole `Move` instead of only its `PieceTo`, so the main history (from/to) can be updated.

Hypothesis: better-trained histories order and reduce the refutations better, for a gain of at least 0 Elo. Stockfish's own history:
- Introduction, combined with a history-formula fix (8fd34d77, 2015): +3.5 Elo STC (21,802 games), +2.2 LTC (46,036 games).
- The bonus given more often (a3d425cf, 2021): +1.6 STC.
- Double bonus for bad fail lows (64656f85, 2022): +1.1 STC.
- Extended to the main history (d97a02ea, 2023): +0.7 STC.

Lemonate has none of these, so the gain should be at least the introduction's.

Bounds: [0, 10] (gain experiment), logistic Elo, pentanomial, 10+0.1, fastchess on bawn. Built on main 1f94c7f.

bench 12 nodes: 895,500 -> 1,043,642.
