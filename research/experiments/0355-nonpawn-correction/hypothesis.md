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
that its weight halved: +1.0 ± 6.8.

**Tried before here.** 0310 (commit 476db78, never recorded in the catalog) added one non-pawn table per colour: each learned the whole
error on its own, weights 1, 3/8, 3/8, kings not in the key. Its matches on 2026-12-17 and later, on an older main: +6.4 ± 6.5 in
3,000 games, +2.1 ± 5.4 in 4,500 (a [-3, 1] guard), +17.6 ± 17.9 in 416, -17.6 ± 24.2 in 198 (H0 at [0, 10]); about +4 over 8,000
games. This experiment differs in the learning rule, the weights and the key, on a newer net.

H1: the two tables are a gain. H0: they are not, or too small to pay for two more hashes per eval.

- **Test**: SPRT [0, 5], alpha 0.05, beta 0.2 (`bench/sprt.py`), bawn, 10+0.1, cap 16,000 games. Base: main when the match starts.
  [0, 5] because 0310 puts the likely gain at a few Elo, which [0, 10] usually rejects.
- **Run once.** H0 or the cap ends this form. No tuning of the weights or the cap on a failed result.
- **Odds** (`bench/sprt.py power`): it passes 5% of the time if the true gain is 0, 36% at +2.5 and 80% at +5. About 7,400 to 8,300
  games, 4 to 4.5 hours; the cap is about 9 hours.

## Checks before the first game

Base `8b6d8d8`, candidate `d96ed5d`. `cargo test --release`, clippy, fmt and caltrop pass. A test shows each table carries its share; with the piece weight set to 0 `bench 12` is the base's 802,750.
`bench 12`: 802,750 -> 881,220 (+9.8%) nodes. `bench/bench.py compare --no-wait` (its own positions to depth 12, 8 interleaved runs each):
824,902 -> 879,508 nodes, medians 399 ms and 423 ms (0.484 and 0.481 us per node).
Outside load during the timing was 2 to 4 CPUs (another VM's builds), so read time differences under a few percent as noise.
