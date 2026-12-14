## Summary

Non-regression guard for #226, the cheap horizon-draw check, on the Proxmox batch slot.

## Tried

1. E-core speed gate vs main: nodes -10.5%, CPU/node +1.41%, time to depth -9.1%.
2. SPRT [-3, 1] on Proxmox: -5.7 ± 8.8 Elo at 2000 games, LLR -0.94.

## Surprises

The tree is 10% smaller to the same depth yet the match leans negative; the cause was not investigated. The first run of this experiment's gate used a stale branch pointer (it measured the old #226), redone from the PR head before the match.
