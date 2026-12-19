## Summary

Against Stockfish 2700, net 14v768sf2 is **+9.1 ± 12.5** Elo above net 14v768sf per game (+9.1 ± 10.6 by 2000 distinct opening
blocks), 4000 games each. Net 14v768sf: 1548-1142-1310, +35.4 ± 8.9. Net 14v768sf2: 1591-1082-1327, +44.5 ± 8.8. Positive,
and the interval reaches zero (blocks: about -1.5 to +19.7).

## Tried

1. `bench/ext_ab.py c4e7f05 7871083` with seeds 20270201-04; raw results `ab-run*-seed*.json`, `pooled.json` has the
   per-game counts and the block difference over the four runs. The candidate is main plus the net file only.
2. Per seed: -1.4 ± 25.1, +25.1 ± 25.3, +9.1 ± 24.8, +3.5 ± 24.9.

## Surprises

Seed 1 alone read flat (-1.4) and the 2-seed pool was +11.8; the 4-seed pool settles at +9.1. The base (net 14v768sf) rates
+35 against the 2700 anchor in these 4000 games (+40 in its own A/B), so both nets are well above the anchor. Doubling the
binpack data gives less than half of what the first 16 shards did (+21.5, exp 0333): diminishing returns, with 32 of the 64
converted shards (and the other binpack files) still unused.

## Cost

None in speed (same architecture). Training took 15,226 s on 16 threads, 762M positions.
