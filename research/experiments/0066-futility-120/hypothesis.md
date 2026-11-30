# Futility margin 150 -> 120 per ply (margin retune for the NNUE eval)

Second margin of the retune (after reverse futility, 0064/0065): the tighter direction. 0067 is
the looser one. Futility prunes quiet moves at depth <= 3 when static eval + margin * depth is
below alpha.

Bounds: [0, 5], logistic Elo, pentanomial, budget 4000 games. Branch tune/futility-120, not merged.
