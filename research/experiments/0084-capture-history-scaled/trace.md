## Summary

Capture history scaled /256 (±64) instead of /64 (±256), plus a failed-capture buffer filled only over its live prefix.

## Tried

1. Speed gate: CPU/node -1.40% (CI -2.17..-0.62); 403 tests pass.
2. SPRT at 6000 games: -1.3 ± 5.7 Elo, LLR -2.27 (lower bound -2.94 not reached).

## Surprises

The match was paused and resumed to cap it at 6000 games, and a T3 server restart killed it once at 5666 games; it was resumed from those games, so the wall time includes the gaps.
