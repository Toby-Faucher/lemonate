## Summary

Soft per-move budget cut about 2.4x at a full clock, with an opening ramp.

## Tried

1. SPRT [0, 10] at 10+0.1: H0 in 270 games, -74.5 ± 29.1 Elo.

## Surprises

The loss is big and decided fast: at 10+0.1 the engine uses 0.23 s where it used 0.55 s, and plays about 2.4x less deep search per move for no benefit the match can see. Not tried: a middle variant (rem/25) or a longer TC (60+0.6), where the lost depth matters less.
