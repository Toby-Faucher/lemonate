## Summary

Net 11d's recipe on 17% more data (471.7M against 413.1M positions): +4.4 ± 7.6 Elo over net 11d, inconclusive at the
3000-game budget.

## Tried

1. All the data banked at 11:56 plus 18 Lichess shards, 10 epochs, one run.
2. 1M val file: 0.6% better on val, 0.2% on val_result than net 11d.
3. SPRT [0, 5] vs main (net 11d) on bawn: 3000 games, LLR 0.64.

## Surprises

The extra data is small (one more night of datagen) and the gain is small: about +4, below the [0, 5] test's reach in 3000
games (H1 would need about +5 for long). Net 11e is not shipped. It stays the "all data" arm for the Stockfish
relabelling experiment (net 12 = the same data with a relabelled share), which is compared with both net 11d and net 11e.
