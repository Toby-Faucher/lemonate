# Wire in a Counter-Move Table: store on quiet beta cutoffs, rank in move ordering

## Change
Track the move played at each ply (`self.played[ply]` as a `PieceTo`). On a quiet beta cutoff, store the cutting move as the counter to the opponent's previous move. In move ordering, a quiet move equal to the counter move scores `COUNTER_MOVE` (below killers, above history). Each SMP helper gets its own table like killers.

## Mechanism
A quiet refutation of a given opponent move (piece type, to-square) tends to repeat across siblings. Ranking it right after the killers gets cutoffs earlier at nodes where the killers miss, so fewer moves are searched before the cutoff. The `PieceTo` key (piece type × to-square, 12×64 = 768 entries) is small and cache-friendly.

## Expected Elo
+5 to +15; counter moves are a common small gain on top of killers and history (Ethereal uses them; Stockfish dropped its counter-move table in 2023 once its continuation history covered it, so the gain here may be small). The 0037 attempt on the hand-crafted eval gave +5.9 Elo (inconclusive); with NNUE and continuation history the baseline is stronger but the heuristic is orthogonal.

Result: stopped at a 3000-game budget (night time limit): -2.1 ± 8.2 Elo, LLR -1.32, ptnml [67, 377, 639, 341, 76]. No gain shown on top of continuation history; not merged (draft PR #154 closed).
