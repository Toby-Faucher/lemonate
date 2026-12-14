## Summary

Opening ramp only on the time budget (#224, exp 0102e).

## Tried

1. Result: H0 at 2660 games but level: -0.0 ± 8.0 Elo, LLR -2.99 (bound -2.94), ptnml [39, 330, 595, 324, 42], 717-717-1226 W-L-D. No gain and no loss at 10+0.1; a non-regression check at 60+0.6 [-3, 1] (budget 1000) is queued (0102e-longtc).

## Surprises

The test at [0, 10] stops when a +10 gain is unlikely, which says nothing about a smaller effect; the point of this variant is the longer time controls, where the opening ramp saves time.
