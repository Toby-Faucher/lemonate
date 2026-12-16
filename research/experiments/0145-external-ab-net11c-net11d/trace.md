## Summary

Against Stockfish 2700, net 11d is +12.1 ± 17.9 Elo above net 11c (2000 games each): positive, the interval includes zero.

## Tried

1. Run 1 and run 2 of `bench/ext_ab.py 43a04b7 733966a` (seeds 20261216 and 20261217); the raw results are
   `ab-run1-seed20261216.json`, `ab-run2-seed20261217.json` and `pooled.json` (per-game counts added, opening
   blocks computed over the 1000 distinct openings of both runs).

## Surprises

The pooled external gain (+12.1) is close to the self-play one (+13.9), unlike the earlier steps of the night
(0142: +43 against about +88; 0143: +13.7 against +29.0). It is also
the least significant of the three comparisons (the interval is -3 .. +27 by blocks).
