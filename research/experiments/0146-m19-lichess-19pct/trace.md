## Summary

Doubling the Lichess share from 9.7% to 19.4% at a fixed total of 330.6M positions: +12.6 ± 8.1 Elo over net 11c.

## Tried

1. A 19.40% mix (16 Lichess shards, 88.9M older positions, all v2), 12 epochs, one run. No other seed.
2. Scored it on the fixed 1M val file: 1.7% worse on val, 0.6% on val_result than net 11c (as expected for data with no
   game result).
3. SPRT [0, 5] vs net 11c on bawn: H1 after 2460 games.

## Surprises

The gain from doubling the share (+12.6) is smaller than the gain from adding the first 9.7% (+29.0, exp 0141), but
the older positions that made room were also replaced (88.9M vs 120.9M), so the arm trades older data for Lichess data
and is not a pure addition. See experiment 0147 for the 29.1% arm and the share study in research/nnue/README.md.

Against Stockfish 2700 (experiment 0149, 2000 games each) the arm is -0.9 ± 17.9 Elo against net 11c: no external gain.
