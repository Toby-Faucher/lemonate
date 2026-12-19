## Summary

Against Stockfish 2700, net 14v768sf is **+21.5 ± 12.6** Elo above net 14v768 per game (+21.5 ± 10.9 by 2000 distinct
opening blocks), 4000 games each. Net 14v768: 1471-1261-1268, +18.3 ± 8.9. Net 14v768sf: 1599-1143-1258, +39.8 ± 8.9.

## Tried

1. `bench/ext_ab.py 962d289 1a85c41` with seeds 20270105-08; raw results `ab-run*-seed*.json`, `pooled.json` has the
   per-game counts and the block difference over the four runs. The candidate is main plus the net file only.
2. Per seed: +26.1 ± 24.9, +13.3 ± 25.5, +27.0 ± 25.6, +19.6 ± 24.9.

## Surprises

All four seeds are positive and do not fall off (net 14h's and net 14v768's seeds did); seeds 3-4 alone pool to about
+23 ± 18. The gain is larger than any net step after net 12 (+15.1, +5.0, +11.7). The unmapped mixes lost, so the data was never the
problem: its labels were on a scale 3x ours (0332). Data left: 146.7M of the 586.9M converted positions of the 5000-node
file were used (16 of 64 shards, 146.7M); the other 48 shards, and the other binpack files, are untried.

## Cost

None: the architecture is net 14v768's, so speed is identical. ODbL: the net is a Produced Work of the Stockfish binpack
data; the notice is in `nets/NOTICE.md`.
