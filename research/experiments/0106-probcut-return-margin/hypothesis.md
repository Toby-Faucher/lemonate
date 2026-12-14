# ProbCut returns its score less the margin (#213, exp 0106)

When the reduced ProbCut search clears beta + margin, the node returned that score; it now returns the score less the
ProbCut margin (the idea is that the reduced search only supports that smaller value for the full-depth node). Bench nodes -5.9%. Idea from the Lean search model's soundness analysis.

Bounds: [0, 10] (gain experiment), logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 3000 games,
base main 6254263 against the change (0f4fefe).

Result: no verdict at the budget: +2.0 ± 7.4 Elo, LLR -2.10 (towards H0 of a +10 gain), ptnml
[40, 365, 677, 374, 44], 829-812-1359 W-L-D. Level; the estimate is within its error of zero. Not merged.
