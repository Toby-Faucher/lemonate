## Summary

Non-regression guard for #190 on the Proxmox batch slot (the second match line).

## Tried

1. Lib tests: 341 pass (a test-only rebase conflict with #187 resolved by keeping both tests).
2. SPRT [-3, 1] on Proxmox: -1.9 ± 9.1 Elo at 2000 games, LLR -0.17.
3. A first attempt of this match was started during a conflicted rebase (it would have tested the old base); cancelled after one minute with 0 games, its remote directory removed, and the correct branch re-run.

## Surprises

The early readings (-20 at 218 games, -18 at 338) were noise that settled to -2 by the end.
