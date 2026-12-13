## Summary

Futility margin and depth limit use `depth - lmr_reduction` per move instead of the node depth.

## Tried

1. Lib tests: 312 pass. Diff reviewed by hand.
2. Speed gate on the E-cores (`bench.py check --cores efficiency`): nodes -17.2%, CPU per node +7.13%, time to depth -11.2%.
3. SPRT on the Proxmox batch slot: +11.9 ± 7.8 Elo, LLR 2.96, H1 at 2884 games.

## Surprises

CPU per node rises 7% because the pruned nodes are the cheap ones, so the CPU-per-node gate reads REGRESS even though time to depth falls 11%: for a tree change the SPRT decides, not the per-node gate. The match ran on a different machine from bawn (Ryzen 7 3700X, idle priority); a confirmation on bawn was not run.
