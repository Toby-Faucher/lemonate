## Summary

Non-regression guard for the stack of #187 + #192 + #198 (node-identical fixes).

## Tried

1. Stack merge clean; 320 lib tests pass; bench 12 nodes 927946 = main.
2. SPRT [-3, 1] at 3000 games: +5.0 ± 7.8 Elo, LLR +1.52.

## Surprises

The three PRs were rebased onto a newer main afterwards (conflicts with #199/#202's `should_stop_now`, resolved by keeping both functions and using the fresh clock read at the iteration boundary); the tested code is the pre-rebase stack.
