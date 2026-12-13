# Non-pawn (minor and major piece) correction history

Two more correction tables next to the pawn-structure one: a MINOR table keyed by both colours' knights and
bishops, a MAJOR table keyed by both colours' rooks and queens, same shape and update rule as the pawn table.
The correction applied to the static eval is (2 * pawn + minor + major) / 4, so pawn weight halves. Idea from a
free-model research pass over open engines (Stockfish and Ethereal index corrections by more than pawns);
0082 (pawn table alone) gained +12.1.

Bench 12 nodes: 1083620 -> 1186693 (+9.5%); nps about -12% in one noisy single run (not a gate result).

Bounds: [0, 5], logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 4000 games.

Result: no verdict at the budget, +1.0 ± 6.8 Elo, LLR -0.61, ptnml [83, 467, 879, 497, 74].
No gain; not merged. Branch `exp/0089-nonpawn-correction` (1a880be), base main 9a0f45e.
