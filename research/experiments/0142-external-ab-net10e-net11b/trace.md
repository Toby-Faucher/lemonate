## Summary

Against Stockfish 2700, net 11b is +43.2 ± 26.0 Elo above net 10e: a real gain, about half of the +88 that the two
self-play SPRTs sum to.

## Tried

1. Both engines built from their commits (a548901, e511b62), run as two concurrent fastchess matches of 1000 games
   against the same anchor, same book and opening seed.
2. Scored from the logs (`bench/ext_ab.py` has the same scorer); the exact commands are in `commands.json`.

## Surprises

The gap between the two measures is -45 ± 40 (about 1.1 sigma): suggestive of a partial echo of self-play gains, not
established. The gauntlets (+17 ± 59 over the same nets) and STS (+1.4 percentage points) point the same way. Decision
taken on this: a net's acceptance is its self-play SPRT H1 plus a positive external A/B; the Lichess/Stockfish-scored
data share stays in the plan unless its own SPRT is negative.
