# Reverse futility margin 100 -> 80 per ply (margin retune for the NNUE eval)

The pruning margins were tuned for the hand-crafted eval. On the 1498 STS positions the NNUE and
hand-crafted evals have nearly the same spread (median |eval| 125 vs 141, sd 206 vs 220), so
instead of one rescale each margin is tested both ways. This is the tighter direction for reverse
futility; 0065 is the looser one.

Bounds: [0, 5], logistic Elo, pentanomial, budget 4000 games. Branch tune/rfp-80, not merged.
