# SPSA-tuned search constants (t1)

The 20 search constants in `src/search/params.rs` were hand-set before the NNUE eval; several
single-constant retunes since (0064-0067 RFP/futility, 0069-0070 SEE, 0071 ProbCut) were flat or
worse one at a time. SPSA moves all of them together.

Tuning: `bench/spsa.py` t1 on bawn from 9b9a012, 30000 games at 5+0.05, 16 workers x 4 pairs,
OpenBench schedule, research book. 0 forfeits, 0 failed batches, 7.1 h. Biggest moves, in c_end
units: NULL_MOVE_REDUCTION 2 -> 3 (+2.5), LMR_DIVISOR 200 -> 163 (-2.5), QS_DELTA_MARGIN
200 -> 230 (+2.5), LMR_MIN_DEPTH 3 -> 2 (-1.7), REVERSE_FUTILITY_MARGIN 100 -> 87 (-1.6),
ASPIRATION_WINDOW 50 -> 46 (-1.1); the rest moved under one c_end.

Bounds: [0, 5], logistic Elo, pentanomial, cap 16000 games, 10+0.1.
