## Summary

Non-regression guard for #195 on bawn; inconclusive at the 3000-game budget, level with main.

## Tried

1. The builder's test and lib tests; rebased on main fb60ab4 by the lead before the run.
2. SPRT [-3, 1] on bawn: +2.3 ± 7.3 Elo at 3000 games, LLR +0.96.

## Surprises

None; nodes were equal to within 0.01%, so the match is a sanity check that nothing broke.
