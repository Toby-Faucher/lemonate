# Correction history for the pieces other than pawns, one table per colour (exp 0355)

Written on 2026-12-29, before the first game.

The static eval is corrected by a running average of how far search results have landed from it, keyed by the pawn structure (0057,
0082). Add two tables per side to move: where White's pieces other than pawns stand (king included), and where Black's do. The
correction is the sum of the three, all weighted 1, still capped at 32 cp.

A sum of tables that each learned the whole error would correct it up to three times over. So each table now learns from what the sum
still misses. With the pawn table alone that update is exactly the running average there was; with three, the total also moves about
three times as fast.

Other engines measured a gain for non-pawn correction: icarus +18.1 ± 8.7 (commit e5733430), PZChessBot +16.6 ± 7.3 (21b11052),
tcheran +12.7 ± 6.3 (8ed3aa8a), Renegade +5.3 ± 3.0 (3c360496). 0089 tried minor and major piece tables, averaged with the pawn one so
that its weight halved, on an older net and the old history scale: +1.0 ± 6.8.

H1: the two tables are a gain. H0: they are not, or too small to pay for two more hashes per eval.

- **Test**: SPRT [0, 10], alpha 0.05, beta 0.2 (`bench/sprt.py`), bawn, 10+0.1, cap 16,000 games. Base: main when the match starts.
- **Run once.** H0 or the cap ends this form. No tuning of the weights or the cap on a failed result.
- **Odds** (`bench/sprt.py power`): it passes 5% of the time if the true gain is 0, 36% at +5 and 80% at +10. About 1 to 1.5 hours.
