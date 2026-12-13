# Late losing captures reduced by one ply

Captures were never LMR-reduced, only hard-pruned by SEE pruning at shallow depth. A capture (not a promotion)
in a non-PV node, not in check, with move_count > 3, depth >= 3, that does not give check and whose SEE is
negative is now searched one ply shallower with the usual null-window scout and full-depth re-search when the
reduced scout beats alpha. The SEE already computed for the pruning test is reused. Idea from a free-model
research pass over open engines (Pi, muse-ember-1.1:free); built by Codex (gpt-6.2-sol, medium) in a Room.

Bench 12 nodes: 1083620 -> 1267903 (+17%).

Bounds: [0, 5], logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 4000 games, on main 341fa90
(0088 merged).

Result: no verdict at the budget, -1.9 ± 6.8 Elo, LLR -1.81 (H0 bound -2.94), ptnml [91, 463, 906, 457, 83].
No gain; not merged. Branch `exp/0092-late-capture-reduction` (8656452).
