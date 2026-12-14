## Summary

NNUE net 9 recipe with --avg-last 5 (trainer flag, #228).

## Tried

1. Result: H0 at 528 games: -16.5 ± 16.7 Elo, LLR -2.95 (bound -2.94), ptnml [9, 67, 131, 54, 3], 123-148-257 W-L-D. Not merged.

## Surprises

On the fixed 1M-position val file the net equals net 9 (val 0.008220 vs 0.008220), so the match result is within noise of "equal" plus a possible negative; it gives no gain.
