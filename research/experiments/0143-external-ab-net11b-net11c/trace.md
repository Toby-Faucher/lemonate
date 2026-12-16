## Summary

Against Stockfish 2700, net 11c is +13.7 ± 25.5 Elo above net 11b: positive, but the interval includes zero.

## Tried

1. `bench/ext_ab.py e511b62 54007d6 --anchor 2700 --games 1000 --concurrency 8` on bawn, 20:39-21:48 (the datagen was
   paused by its gate); the raw result is `ab.json`.

## Surprises

The self-play gain (+29.0) shows up externally at about half its size again (+13.7), as in experiment 0142, where
net 10e to net 11b was +43.2 externally against about +88 in self-play; here the difference is also inside its
error, so the criterion "the difference is positive" is met by the point estimate only. The Lichess data adding the
external gain it was expected to add is neither shown nor excluded by 1000 games each.
