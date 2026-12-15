## Summary

Non-regression guard for #236 (the TT-only variant of the #212 futility-bound fix) on bawn; inconclusive at the
3000-game budget, level with main.

## Tried

1. Rebased on main 5eec48e by the lead before the run.
2. SPRT [-3, 1] on bawn: +1.9 ± 7.2 Elo at 3000 games, LLR +0.84.

## Surprises

The variant that leaves the returned score alone reads level (+1.9) where #212, which also changed the returned
score, read -4.0 in its own 3000 games. Both intervals overlap, so this does not show the difference is real.
