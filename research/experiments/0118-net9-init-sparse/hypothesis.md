# NNUE net 9 recipe with --init-sparse (trainer flag, #228)

Net 9's recipe with the first layer initialised for sparse inputs (a = 1/sqrt(32) instead of 1/sqrt(768)).

Bounds: [0, 10], logistic Elo, pentanomial, 10+0.1, fastchess played on the Proxmox batch slot (machine proxmox), budget 2500 games, base main b644957 against 22b4a45.

Result: H0 at 720 games: -10.6 ± 14.0 Elo, LLR -2.95 (bound -2.94), ptnml [6, 94, 185, 66, 9], 178-200-342 W-L-D. Not merged.
