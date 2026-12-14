# NNUE net 9 recipe trained on deduplicated boards (--dedupe)

Net 9's recipe trained with `--dedupe` on net 8's 120.94M positions: 110,239,455 positions kept, the 10,704,612 that repeat an earlier board removed. The 2-5 piece bucket loses 57% (12.78M to 5.49M). Trainer = main b644957 (whole-file validation split, since net 8's data has no game ids), 16 threads, 1159 s.

Bounds: [0, 10], logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 2500 games, base main b644957 against a4b33b3.

Result: H0 at 1046 games: -8.0 ± 12.8 Elo, LLR -2.96 (bound -2.94), ptnml [15, 143, 235, 111, 19], 281-305-460 W-L-D. Not merged.
