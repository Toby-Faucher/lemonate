# Opening ramp only on the time budget (#224, exp 0102e)

The smaller change of the opening-time idea (0102 lost -74.5): only main's budget times an opening ramp, without the 2.4x cut of the middlegame budget.

Bounds: [0, 10], logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 3000 games, base main 6254263 against 556196f.

Result: H0 at 2660 games but level: -0.0 ± 8.0 Elo, LLR -2.99 (bound -2.94), ptnml [39, 330, 595, 324, 42], 717-717-1226 W-L-D. No gain and no loss at 10+0.1; a non-regression check at 60+0.6 [-3, 1] (budget 1000) is queued (0102e-longtc).
