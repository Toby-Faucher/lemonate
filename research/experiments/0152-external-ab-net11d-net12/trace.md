## Summary

Against Stockfish 2700, net 12 is +30.4 ± 17.9 Elo above net 11d (2000 games each): positive, the interval excludes zero.

## Tried

1. `bench/ext_ab.py 4977c6a net12-net --anchor 2700 --games 1000 --concurrency 8 --srand SEED`, seeds 20261218 and
   20261219 one after the other on bawn (20:17-21:26 and 21:26-22:35), the E-core relabel running at nice 19 beside it;
   raw results in `ab-run1-seed20261218.json` and `ab-run2-seed20261219.json`, the pool in `pooled.json`.

## Surprises

The whole self-play gain (+25.0) shows up externally (+30.4). Earlier steps showed about half (0142: +43 external for
+88 self-play; 0143: +13.7 for +29.0) or nearly all (0145: +12.1 for +13.9); the intervals are wide in every case. Each of the two runs is positive (+18.8,
+42.1) though neither excludes zero alone. This is the result one would expect if the echo of lemonate's own labels is
what the Stockfish rows remove.
