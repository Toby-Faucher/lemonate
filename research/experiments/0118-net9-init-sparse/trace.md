## Summary

NNUE net 9 recipe with --init-sparse (trainer flag, #228).

## Tried

1. Result: H0 at 720 games: -10.6 ± 14.0 Elo, LLR -2.95 (bound -2.94), ptnml [6, 94, 185, 66, 9], 178-200-342 W-L-D. Not merged.

## Surprises

On the fixed 1M val file it is worse than net 9 (val 0.008328 vs 0.008220), though its val_result is the best (0.074207).
