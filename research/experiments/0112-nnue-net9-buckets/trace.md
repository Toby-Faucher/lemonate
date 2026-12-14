## Summary

Net 9: net 8's data and recipe with 8 output buckets by piece count.

## Tried

1. `--stats` on the training set: all 8 buckets fed (10.57% to 17.17%).
2. Lib and integration tests: 359 pass, including the legacy-net test (net 8's headerless file loads as before).
3. SPRT [0, 10]: +19.3 ± 13.4 Elo, H1 at 1100 games.

## Surprises

A larger gain than the +14 of net 8 from the same data, so the output buckets, not more data, carried it. As with 0108, H1 at elo1 = 10 only says +10 is likelier than 0; the interval is +6 .. +33. Not tried: a retrain on more data than net 8's 121M, king-input buckets, a wider hidden layer (the net 9 plan's later steps).
