## Summary

Tripling the Lichess share from 9.7% to 29.1% at a fixed total: +11.3 ± 7.5 Elo over net 11c, the same as the 19.4% arm
(+12.6 ± 8.1, experiment 0146) within the noise.

## Tried

1. A 29.11% mix (24 Lichess shards), 12 epochs, one run.
2. Scored it on the fixed 1M val file: 4.7% worse on val, 1.5% on val_result than net 11c.
3. SPRT [0, 5] vs net 11c on bawn: H1 after 2902 games. A head-to-head SPRT of m29 against m19 (0148) was started and
   cancelled on the master's call at 42 games (no result): the two arms differ by about 1 Elo, which a [0, 5] test cannot
   resolve in a reasonable run.

## Surprises

The curve is flat from 19% to 29%: the 10 further points of share bought nothing measurable on top of 19% in
self-play (+11.3 and +12.6, each over net 11c). The optimum in self-play is at or above 19%. Against Stockfish the
19% arm shows no gain at all over net 11c (experiment 0149, -0.9 ± 17.9), so the external evidence does not support a
share above net 11d's 16.5%; the 29% arm was not run externally.
