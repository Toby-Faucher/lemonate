## Summary

History updates at depth 1 get a magnitude of at least one instead of rounding to zero.

## Tried

1. SPRT [0, 10] at 10+0.1: H0 at 1490 games, -4.4 ± 10.9 Elo.

## Surprises

None: the effect is small by construction. With bounds [0, 10] the test stops early when the true gain is below about +5, so a small positive effect would not be seen; a +1 to +3 Elo change needs an SPRT at [0, 5] and thousands of games, which was not worth the slot tonight.
