# SEE pruning margin 75 -> 60 per ply (margin retune for the NNUE eval)

Third margin of the retune (after reverse futility 0064/0065 and futility 0066/0067): the tighter
direction. SEE pruning skips captures in non-PV nodes at depth <= 5 whose exchange value is below
-margin * depth. Base main 99648e8 (net 6).

Bounds: [0, 5], logistic Elo, pentanomial, budget 4000 games. Branch tune/see-60, not merged.
