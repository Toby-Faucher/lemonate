## Summary

NNUE net 9 recipe trained on deduplicated boards (--dedupe).

## Tried

1. Result: H0 at 1046 games: -8.0 ± 12.8 Elo, LLR -2.96 (bound -2.94), ptnml [15, 143, 235, 111, 19], 281-305-460 W-L-D. Not merged.

## Surprises

On the fixed 1M val file it is worse than net 9 (val 0.008385 vs 0.008220; val_result 0.074271 vs 0.074301). Removing repeated boards did not help.
