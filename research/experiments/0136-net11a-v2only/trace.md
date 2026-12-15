## Summary

49.7M v2 positions alone are far worse than the 120.9M older positions in the shipped net: -65.5 Elo (H0 at 204 games).

## Tried

1. Snapshot of `v2-e` (49.7M positions) as a symlink directory; trained net 11a at v3, 512 wide, 25 epochs.
2. Scored it on the fixed 1M val file: 1.4% worse than net 10e on val, 0.5% worse on val_result.
3. SPRT [0, 10] against main with net 10e: H0 after 204 games.

## Surprises

The amount of data still dominates: 40M v2 beats 40M older (0135, +54.4), but 50M v2 loses by 65 to 121M older. The
two results together say the older data is worth something and that the gain per position of v2 data does not make up
a 2.4x gap in quantity. Whether v2 plus the older data beats either alone is the next test (net 11b).
