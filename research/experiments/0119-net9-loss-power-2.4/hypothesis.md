# NNUE net 9 recipe with --loss-power 2.4 (trainer flag, #228)

Net 9's recipe trained with the loss |sigmoid(out) - target|^2.4 instead of the squared error (weighs large misses more).

Bounds: [0, 10], logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 2500 games, base main b644957 against cdcf673.

Result: H0 at 1238 games: -7.3 ± 12.6 Elo, LLR -2.95 (bound -2.94), ptnml [28, 163, 263, 137, 28], 336-362-540 W-L-D. Not merged.
